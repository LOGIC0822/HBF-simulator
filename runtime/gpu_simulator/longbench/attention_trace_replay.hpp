#pragma once

#include "attention_trace.hpp"
#include "gpu_l2.hpp"
#include "gpu_local_l1.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <unordered_map>

namespace hbf_hybrid::attention_trace {

struct LocalL1 {
    Address bytes = 0;
    double hit_ns = 0;
};

struct PanelTiming {
    double k_issue_ns = 0;
    double k_to_v_ns = 0;
    double v_to_pv_ns = 0;
    double pv_to_next_ns = 0;
    double first_k_issue_ns = 0;
    double value_prepare_ns = 0;

    double v_issue(double start, double key_ready) const {
        return std::max(key_ready, start + k_issue_ns) + k_to_v_ns;
    }

    double pv_issue(double value_issue, double phase_ready, std::optional<double> value_ready) const {
        const auto operands_ready = value_ready ? *value_ready + value_prepare_ns : phase_ready;
        return std::max({phase_ready, value_issue + v_to_pv_ns, operands_ready});
    }
};

struct Timing {
    unsigned resident;
    double entry_ns, issue_ns;
    PanelTiming causal{}, prefix{};
    std::vector<std::vector<unsigned>> dispatch{};
    LocalL1 local_l1{};
    double causal_prologue_ns = 0, prefix_prologue_ns = 0, prefix_to_causal_ns = 0;
    double before_store_ns = 0, after_store_ns = 0;

    double prologue_ns(bool has_prefix) const {
        return has_prefix ? prefix_prologue_ns : causal_prologue_ns;
    }
};

inline Timing a100_timing(unsigned resident, double entry_ns, double sm_mhz, double warp_issue) {
    if (!std::isfinite(sm_mhz) || sm_mhz <= 0 || !std::isfinite(warp_issue) || warp_issue <= 0)
        throw std::invalid_argument("Invalid Attention SM rate");
    const auto ns_per_cycle = 1000.0 / sm_mhz;
    const auto panel = [ns_per_cycle](double k, double v, double pv, double next, double first_k, double prep) {
        return PanelTiming{k * ns_per_cycle, v * ns_per_cycle, pv * ns_per_cycle, next * ns_per_cycle,
                           first_k * ns_per_cycle, prep * ns_per_cycle};
    };
    // 稳态周期由归档 SM80 内核的 SASS 和独立指令微基准得到。
    // 全局和局部栈访存指令的发射与完成由事件回放计时。
    return {resident, entry_ns, ns_per_cycle / warp_issue,
            panel(982.1, 2345.2, 6293.2, 1731.2, 100.0, 331.6),
            panel(1240.5, 357.0, 5699.2, 2799.8, 452.3, 253.5), {}, {},
            1108.0 * ns_per_cycle, 718.0 * ns_per_cycle, 475.0 * ns_per_cycle,
            2208.1 * ns_per_cycle, 256.1 * ns_per_cycle};
}

struct Result {
    Address reads = 0, writes = 0;
    Address local_l1_requests = 0, local_l1_hits = 0, local_l1_bypass = 0;
    std::array<Address, objects> read_sectors{};
    // Across all resident CTAs. These can overlap and are not kernel wall time.
    double key_phase_wait_ns = 0, value_phase_wait_ns = 0, value_prepare_wait_ns = 0;
    double post_pv_wait_ns = 0;
};

using Map = std::function<GpuAccess(Object, ReadSpan, unsigned)>;
using L2Requester = std::function<int(unsigned cta, unsigned slot)>;

// A packet is one coalesced warp instruction. Only spans within that packet
// can be packed together. Separate warp instructions always look up L2 again.
inline void visit_packet(const Packet& packet, const Map& map, unsigned slot,
                         const std::function<void(GpuAccess)>& visit) {
    GpuAccess group{};
    for (const auto span : packet.spans) {
        const auto item = map(packet.object, span, slot);
        if (!item.valid() || item.spans != 1 || item.span_bytes != span.bytes)
            throw std::runtime_error("Attention packet cannot be mapped to its tensor");
        if (group.span_bytes == item.span_bytes && group.cache == item.cache &&
            group.route == item.route && item.address > group.address) {
            const auto interval = item.address - group.address;
            if (group.spans == 1 && interval >= group.span_bytes) {
                group.stride = interval;
                ++group.spans;
                continue;
            }
            if (interval == group.stride * group.spans) {
                ++group.spans;
                continue;
            }
        }
        if (group.span_bytes) visit(group);
        group = item;
    }
    if (group.span_bytes) visit(group);
}

class Replay {
public:
    Replay(GpuReplaySupply& supply, GpuL2& cache, GpuCacheStats& stats, const Program& program,
           Timing timing, Map map, L2Requester requester = {},
           std::array<GpuCacheStats, objects>* by_object = nullptr)
        : supply_(supply), cache_(cache), stats_(stats), program_(program), timing_(std::move(timing)),
          map_(std::move(map)), requester_(std::move(requester)), by_object_(by_object),
          slots_(std::min(timing_.resident, program.cta_count())) {
        if (slots_.empty() || !std::isfinite(timing.issue_ns) || timing.issue_ns <= 0 ||
            !map_) throw std::invalid_argument("Invalid resident Attention trace configuration");
        if (timing_.local_l1.bytes) {
            if (!std::isfinite(timing_.local_l1.hit_ns) || timing_.local_l1.hit_ns < 0)
                throw std::invalid_argument("Invalid local L1 hit time");
            local_l1_.reserve(slots_.size());
            for (std::size_t slot = 0; slot < slots_.size(); ++slot)
                local_l1_.emplace_back(timing_.local_l1.bytes);
        }
        if (!timing_.dispatch.empty()) {
            if (timing_.dispatch.size() != slots_.size())
                throw std::invalid_argument("Attention dispatch and resident slots differ");
            std::vector<bool> seen(program_.cta_count());
            for (const auto& stream : timing_.dispatch) {
                for (auto cta : stream) {
                    if (cta >= seen.size() || seen[cta]) throw std::invalid_argument("Invalid CTA in Attention dispatch");
                    seen[cta] = true;
                }
            }
            if (std::find(seen.begin(), seen.end(), false) != seen.end())
                throw std::invalid_argument("Incomplete Attention dispatch");
            dispatch_cursors_.resize(slots_.size());
        }
    }

    Result run() {
        supply_.advance_by(GpuReplaySupply::ticks(timing_.entry_ns));
        for (unsigned slot = 0; slot < slots_.size(); ++slot) start(slot);
        supply_.run_until([this] { return retired_ == program_.cta_count(); });
        return result_;
    }

private:
    struct StackWrite {
        GpuAccess access;
        unsigned remaining;
        std::vector<std::function<void()>> readers;
        bool bypass_l1;
    };

    struct Slot {
        unsigned cta = 0, phase = 0, next_warp = 0, pending = 0;
        double phase_start = 0;
        std::optional<double> value_ready;
        std::array<std::size_t, warps> cursor{};
        std::unordered_map<Address, std::shared_ptr<StackWrite>> stack_writes;
        bool issued = false, after_pv = false;
    };

    void start(unsigned slot) {
        unsigned cta;
        if (timing_.dispatch.empty()) {
            if (next_ == program_.cta_count()) return;
            cta = next_++;
        } else {
            auto& cursor = dispatch_cursors_[slot];
            const auto& stream = timing_.dispatch[slot];
            if (cursor == stream.size()) return;
            cta = stream[cursor++];
        }
        slots_[slot] = Slot{};
        slots_[slot].cta = cta;
        if (!local_l1_.empty()) local_l1_[slot].clear();
        begin_phase(slot);
    }

    const PanelTiming& panel_timing(unsigned phase) const {
        return (phase - 1) / 2 < program_.prefix_panels() ? timing_.prefix : timing_.causal;
    }

    static bool value_phase(unsigned phase, unsigned phases) {
        return phase && !(phase % 2) && phase < phases - 1;
    }

    static bool value_operand(const Packet& packet) {
        return packet.object == v || packet.object == prefix_v;
    }

    void begin_phase(unsigned slot) {
        auto& active = slots_[slot];
        active.phase_start = supply_.now();
        active.value_ready.reset();
        active.after_pv = false;
        if (active.phase % 2 && active.phase + 1 < program_.phase_count(active.cta)) {
            const auto offset = panel_timing(active.phase).first_k_issue_ns;
            if (offset > 0) {
                supply_.schedule(active.phase_start + offset, [this, slot](double) { issue(slot); });
                return;
            }
        }
        issue(slot);
    }

    void issue(unsigned slot) {
        auto& active = slots_[slot];
        const bool split = value_phase(active.phase, program_.phase_count(active.cta));
        for (unsigned n = 0; n < warps; ++n) {
            const auto warp = (active.next_warp + n) % warps;
            const auto packet = program_.peek_packet(active.cta, warp, active.phase, active.cursor[warp]);
            if (!packet) continue;
            if (split && !active.after_pv && !value_operand(*packet)) continue;
            if (split && active.after_pv && value_operand(*packet))
                throw std::runtime_error("An Attention V operand follows the post-PV accesses");
            ++active.cursor[warp];
            active.next_warp = (warp + 1) % warps;
            issue_packet(slot, *packet);
            supply_.schedule(supply_.now() + timing_.issue_ns, [this, slot](double) { issue(slot); });
            return;
        }
        active.issued = true;
        ready(slot);
    }

    void issue_packet(unsigned slot, const Packet& packet) {
        auto& active = slots_[slot];
        visit_packet(packet, map_, slot, [&](GpuAccess access) {
            if (packet.flags & store) {
                ++result_.writes;
                if (access.route != Route::hbm) throw std::runtime_error("Attention writes must target HBM");
                std::shared_ptr<StackWrite> write;
                if (packet.object == stack) {
                    write = std::make_shared<StackWrite>(StackWrite{access, access.spans, {}, bool(packet.flags & skip_l1)});
                    visit_stack_sectors(access, [&](Address sector) { active.stack_writes[sector] = write; });
                }
                ++active.pending;
                supply_.schedule(cache_.service(supply_.now(), access.bytes()), [this, slot, access, write](double) {
                    auto& active = slots_[slot];
                    active.pending += access.spans;
                    for (unsigned row = 0; row < access.spans; ++row) {
                        supply_.write_local(access.address + access.stride * row, access.span_bytes,
                                           [this, slot, write](double, bool ok) {
                            if (!ok) throw std::runtime_error("Attention trace write failed");
                            if (write && --write->remaining == 0) complete_stack_write(slot, *write);
                            done(slot);
                        });
                    }
                    done(slot);
                });
            } else {
                ++result_.reads;
                result_.read_sectors[packet.object] += access.bytes() / sector_bytes;
                ++active.pending;
                const auto partition = requester_ ? requester_(active.cta, slot) : -1;
                const auto replicate = !(packet.flags & skip_l1);
                auto& stats = by_object_ ? (*by_object_)[packet.object] : stats_;
                const auto from_stack = packet.object == stack;
                const auto value = packet.object == v || packet.object == prefix_v;
                const auto prefer_evict = bool(packet.flags & last_use);
                const auto read = [this, slot, access, partition, replicate, from_stack, prefer_evict, value, &stats] {
                    const bool use_l1 = !local_l1_.empty() && replicate && access.cache == CachePolicy::cached;
                    if (from_stack && use_l1) {
                        read_local_l1(slot, access, stats, partition, prefer_evict);
                        return;
                    }
                    if (from_stack && !local_l1_.empty()) result_.local_l1_bypass += access.bytes() / sector_bytes;
                    read_l2(slot, access, stats, partition, replicate, use_l1 && access.route == Route::hbm,
                            prefer_evict, value);
                };
                if (packet.object == stack && !active.stack_writes.empty()) read_stack(slot, access, read);
                else read();
            }
        });
    }

    void read_l2(unsigned slot, GpuAccess access, GpuCacheStats& stats, int partition,
                 bool replicate, bool fill_local_l1, bool prefer_evict, bool value = false) {
        cache_.read(access, false, stats, [this, slot, access, fill_local_l1, prefer_evict, value](double at) {
            if (fill_local_l1) local_l1_[slot].fill(access, prefer_evict);
            if (value) slots_[slot].value_ready = at;
            done(slot);
        }, 1, partition, replicate);
    }

    void read_local_l1(unsigned slot, GpuAccess access, GpuCacheStats& stats, int partition, bool prefer_evict) {
        result_.local_l1_requests += access.bytes() / sector_bytes;
        std::vector<ReadSpan> misses;
        Address hits = 0;
        visit_stack_sectors(access, [&](Address address) {
            if (local_l1_[slot].hit(address, prefer_evict)) ++hits;
            else if (!misses.empty() && misses.back().address + misses.back().bytes == address)
                misses.back().bytes += sector_bytes;
            else misses.push_back({address, sector_bytes});
        });
        result_.local_l1_hits += hits;
        if (!hits) {
            read_l2(slot, access, stats, partition, true, true, prefer_evict);
            return;
        }
        // The existing L2 lookup already represents the miss path from the SM.
        // A mixed packet completes once both the local hit and its misses return.
        slots_[slot].pending += misses.size();
        supply_.schedule(supply_.now() + timing_.local_l1.hit_ns, [this, slot](double) { done(slot); });
        for (const auto& span : misses)
            read_l2(slot, {access.route, span.address, span.bytes}, stats, partition, true, true, prefer_evict);
    }

    template<typename Visit>
    static void visit_stack_sectors(GpuAccess access, Visit visit) {
        if (access.address % sector_bytes || access.span_bytes % sector_bytes || access.stride % sector_bytes)
            throw std::invalid_argument("Attention stack access must be sector-aligned");
        for (unsigned row = 0; row < access.spans; ++row) {
            const Address base = access.address + access.stride * row;
            for (Address offset = 0; offset < access.span_bytes; offset += sector_bytes)
                visit(base + offset);
        }
    }

    void complete_stack_write(unsigned slot, StackWrite& write) {
        auto& writes = slots_[slot].stack_writes;
        visit_stack_sectors(write.access, [&](Address sector) {
            const auto found = writes.find(sector);
            if (found == writes.end() || found->second.get() != &write) return;
            writes.erase(found);
            if (local_l1_.empty()) return;
            const GpuAccess range{Route::hbm, sector, sector_bytes};
            if (write.bypass_l1) local_l1_[slot].discard(range);
            else local_l1_[slot].fill(range);
        });
        for (const auto& read : write.readers) read();
    }

    void read_stack(unsigned slot, GpuAccess access, std::function<void()> read) {
        const auto& writes = slots_[slot].stack_writes;
        std::vector<StackWrite*> dependencies;
        visit_stack_sectors(access, [&](Address sector) {
            const auto found = writes.find(sector);
            if (found == writes.end()) return;
            auto* write = found->second.get();
            if (std::find(dependencies.begin(), dependencies.end(), write) == dependencies.end())
                dependencies.push_back(write);
        });
        if (dependencies.empty()) {
            read();
            return;
        }
        // A reload of a private stack sector sees the preceding store. The
        // supply callback fires after that store has been published to L2.
        auto remaining = std::make_shared<std::size_t>(dependencies.size());
        for (auto* write : dependencies)
            write->readers.push_back([remaining, read] { if (--*remaining == 0) read(); });
    }

    void done(unsigned slot) {
        --slots_[slot].pending;
        ready(slot);
    }

    void ready(unsigned slot) {
        auto& active = slots_[slot];
        if (!active.issued || active.pending) return;
        active.issued = false;
        const auto phases = program_.phase_count(active.cta);
        if (value_phase(active.phase, phases) && !active.after_pv) {
            const auto& panel = panel_timing(active.phase);
            const auto now = supply_.now();
            const auto compute_ready = active.phase_start + panel.v_to_pv_ns;
            const auto pv_issue = panel.pv_issue(active.phase_start, now, active.value_ready);
            result_.value_phase_wait_ns += std::max(0.0, now - compute_ready);
            result_.value_prepare_wait_ns += pv_issue - std::max(now, compute_ready);
            // 已归档 SM80 内核在 PV 后才访问下一块的索引/局部栈，或读取收尾所需的局部栈。
            supply_.schedule(pv_issue + panel.pv_to_next_ns, [this, slot](double at) {
                auto& cta = slots_[slot];
                cta.after_pv = true;
                cta.phase_start = at;
                issue(slot);
            });
            return;
        }
        const auto phase = active.phase++;
        if (program_.compact()) active.cursor.fill(0);
        if (active.phase == phases) {
            const auto retire = [this, slot](double) {
                ++retired_;
                start(slot);
            };
            const auto epilogue = active.phase_start + timing_.after_store_ns;
            if (epilogue > supply_.now()) supply_.schedule(epilogue, retire);
            else retire(supply_.now());
            return;
        }
        auto next = supply_.now();
        if (phase == 0) {
            next = std::max(next, active.phase_start + timing_.prologue_ns(program_.past != 0));
        } else {
            const auto& panel = panel_timing(phase);
            if (phase % 2) {
                result_.key_phase_wait_ns += std::max(0.0, next - (active.phase_start + panel.k_issue_ns));
                next = panel.v_issue(active.phase_start, next);
            } else {
                auto earliest = active.phase_start;
                if (active.phase == phases - 1) earliest += timing_.before_store_ns;
                else if (phase / 2 == program_.prefix_panels()) earliest += timing_.prefix_to_causal_ns;
                result_.post_pv_wait_ns += std::max(0.0, next - earliest);
                next = std::max(next, earliest);
            }
        }
        supply_.schedule(next, [this, slot](double) { begin_phase(slot); });
    }

    GpuReplaySupply& supply_;
    GpuL2& cache_;
    GpuCacheStats& stats_;
    const Program& program_;
    Timing timing_;
    Map map_;
    L2Requester requester_;
    std::array<GpuCacheStats, objects>* by_object_;
    std::vector<Slot> slots_;
    std::vector<GpuLocalL1> local_l1_;
    std::vector<std::size_t> dispatch_cursors_;
    unsigned next_ = 0, retired_ = 0;
    Result result_;
};

}  // namespace hbf_hybrid::attention_trace
