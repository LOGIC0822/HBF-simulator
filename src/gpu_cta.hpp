#pragma once

#include "gpu_l2.hpp"
#include "gpu_sm.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace hbf_hybrid {

struct GemmInstructionWork {
    Address global_issue, other_issue, shared_read_bytes, scalar_lanes;
};

// Counts from the matching active-warp SASS samples.
// The second Gate/Up K partition executes the longer accumulation path.
constexpr GemmInstructionWork gate_up_first_work{1123, 12676, 1585152, 186496};
constexpr GemmInstructionWork gate_up_second_work{1123, 18872, 1585152, 265344};
constexpr GemmInstructionWork down_work{3339, 35133, 4730880, 529280};

struct DecodeCtaGeometry {
    unsigned columns, inner, tile_n, tile_k, splits;
    unsigned sms, resident, panel_slots, tensor_issue_cycles;
    unsigned hmmas_per_panel;
    std::uint64_t clock_hz;
    unsigned flops_per_hmma = 4096;  // Warp-wide HMMA.16816 with two FLOPs per fused multiply-add.
    unsigned tensor_flops_per_sm_cycle = 2048;  // Dense BF16 A100 reference budget, shared by resident CTAs.
    unsigned warp_issue = 0;  // Zero uses the archived Tensor-only candidate.
    unsigned shared_bytes_per_cycle = 128;
    unsigned scalar_lanes_per_cycle = 64;
    std::array<GemmInstructionWork, 2> instruction_work{};
};

// Reference path for the captured single-row Decode GEMMs. Each CTA owns its
// operand ring and accumulator. The SM owns the compute service, shared by
// resident CTAs even when one of them is waiting for data.
class DecodeCtaReplay {
public:
    using OperandRead = std::function<void(GpuAccess, bool, gpu_replay::Supply::Event)>;

    DecodeCtaReplay(GpuReplaySupply& supply, GpuL2& cache, GpuCacheStats& counters,
                    GpuAccess input, GpuAccess weight, GpuAccess output, DecodeCtaGeometry shape,
                    OperandRead operand_read = {})
        : supply_(supply), cache_(cache), counters_(counters), input_(input), weight_(weight), output_(output),
          shape_(shape), operand_read_(std::move(operand_read)) {
        if (!shape.splits || !shape.sms || !shape.resident || !shape.panel_slots || !shape.tile_k ||
            !shape.tile_n || !shape.clock_hz || !shape.tensor_issue_cycles || !shape.hmmas_per_panel ||
            !shape.flops_per_hmma || !shape.tensor_flops_per_sm_cycle || !shape.columns || !shape.inner || shape.columns % shape.tile_n ||
            shape.inner % shape.splits || shape.inner / shape.splits % shape.tile_k)
            throw std::invalid_argument("Invalid Decode CTA geometry");
        const auto work = std::uint64_t(shape.hmmas_per_panel) * shape.flops_per_hmma;
        const auto execution = work / shape.tensor_flops_per_sm_cycle +
                               (work % shape.tensor_flops_per_sm_cycle != 0);
        panel_cycles_ = std::max(execution, std::uint64_t(shape.tensor_issue_cycles) * shape.hmmas_per_panel);
        tiles_ = shape.columns / shape.tile_n;
        steps_ = shape.inner / shape.splits / shape.tile_k;
        ctas_.resize(std::size_t(tiles_) * shape.splits);
        sms_.resize(shape.sms);
        published_.resize(tiles_);
        weight_.cache = CachePolicy::bypass;
    }

    unsigned run() {
        wake();
        supply_.run_until([this] { return retired_ == ctas_.size(); });
        return ctas_.size() * steps_;
    }

private:
    enum class PanelState { empty, reading, preparing, ready, computing };
    struct Panel {
        PanelState state = PanelState::empty;
        unsigned reads_left = 0;
    };
    struct Cta {
        unsigned sm = 0, issued = 0, computed = 0;
        std::vector<Panel> ring;
        bool writing = false;
    };
    struct Sm {
        std::vector<unsigned> ctas;
        unsigned cursor = 0;
        bool computing = false;
        Time compute_origin = 0;
        std::uint64_t cycles = 0;
        SmService resources;
    };

    void trace(const char* event, unsigned id, Address value = 0) const {
        supply_.emit({supply_.now_fs(), event, Route::hbm, ctas_[id].sm, value, id});
    }

    void wake() {
        if (armed_ || retired_ == ctas_.size()) return;
        armed_ = true;
        supply_.schedule_fs(supply_.now_fs(), EventPhase::arbitrate, [this] {
            armed_ = false;
            progress();
        });
    }

    bool dispatch() {
        for (unsigned n = 0; n < sms_.size(); ++n) {
            const auto index = (dispatch_sm_ + n) % shape_.sms;
            auto& sm = sms_[index];
            if (sm.ctas.size() == shape_.resident) continue;
            const auto id = next_++;
            auto& cta = ctas_[id];
            cta.sm = index;
            cta.ring.resize(shape_.panel_slots);
            sm.ctas.push_back(id);
            dispatch_sm_ = (index + 1) % shape_.sms;
            trace("cta_dispatch", id);
            return true;
        }
        return false;
    }

    void progress() {
        while (next_ < ctas_.size() && dispatch()) {}
        for (auto& sm : sms_) {
            for (const auto id : sm.ctas) {
                auto& cta = ctas_[id];
                while (cta.issued < steps_ && cta.ring[cta.issued % shape_.panel_slots].state == PanelState::empty)
                    issue_panel(id);
                if (cta.computed == steps_ && !cta.writing && published_[id % tiles_] == id / tiles_)
                    issue_store(id);
            }
            if (sm.computing || sm.ctas.empty()) continue;
            for (unsigned offset = 0; offset < sm.ctas.size(); ++offset) {
                const auto index = (sm.cursor + offset) % sm.ctas.size();
                const auto id = sm.ctas[index];
                const auto& cta = ctas_[id];
                if (cta.computed == steps_ || cta.ring[cta.computed % shape_.panel_slots].state != PanelState::ready)
                    continue;
                sm.cursor = (index + 1) % sm.ctas.size();
                compute(id, sm);
                break;
            }
        }
    }

    const GemmInstructionWork& work_for(unsigned id) const {
        return shape_.instruction_work[std::min(1U, id / tiles_)];
    }

    void prepare_panel(unsigned id, unsigned panel) {
        auto& cta = ctas_[id];
        cta.ring[panel % shape_.panel_slots].state = PanelState::preparing;
        const auto& work = work_for(id);
        auto& sm = sms_[cta.sm].resources;
        const auto hz = shape_.clock_hz;
        const auto amount = [&](Address total) { return panel_work(total, panel, steps_); };
        const auto issue = sm.reserve(SmEngine::issue, supply_.now_fs(),
                                      resource_cycles(amount(work.other_issue), shape_.warp_issue), hz);
        const auto shared = sm.reserve(SmEngine::shared, issue.begin,
                                      resource_cycles(amount(work.shared_read_bytes), shape_.shared_bytes_per_cycle), hz);
        const auto scalar = sm.reserve(SmEngine::scalar, issue.begin,
                                      resource_cycles(amount(work.scalar_lanes), shape_.scalar_lanes_per_cycle), hz);
        trace("cta_operands_ready", id, panel);
        supply_.schedule_fs(std::max({issue.end, shared.end, scalar.end}), EventPhase::publish, [this, id, panel] {
            ctas_[id].ring[panel % shape_.panel_slots].state = PanelState::ready;
            trace("cta_panel_ready", id, panel);
            wake();
        });
    }

    void issue_panel(unsigned id) {
        auto& cta = ctas_[id];
        const auto panel = cta.issued++;
        auto& slot = cta.ring[panel % shape_.panel_slots];
        const unsigned k = id / tiles_ * (shape_.inner / shape_.splits) + panel * shape_.tile_k;
        const unsigned n = id % tiles_ * shape_.tile_n;
        constexpr Address bf16 = 2;
        slot = {PanelState::reading, 2};
        auto a = input_;
        a.address += k * bf16;
        a.span_bytes = shape_.tile_k * bf16;
        auto b = weight_;
        b.address += (Address(n) * shape_.inner + k) * bf16;
        b.span_bytes = shape_.tile_k * bf16;
        b.spans = shape_.tile_n;
        b.stride = shape_.inner * bf16;
        auto issue_reads = [this, id, panel, a, b, sm = cta.sm]() mutable {
            trace("cta_panel_issue", id, panel);
            const auto ready = [this, id, panel](bool weight) {
                return [this, id, panel, weight](double) {
                    trace(weight ? "cta_b_ready" : "cta_a_ready", id, panel);
                    auto& target = ctas_[id].ring[panel % shape_.panel_slots];
                    if (--target.reads_left) return;
                    if (shape_.warp_issue) prepare_panel(id, panel);
                    else {
                        target.state = PanelState::ready;
                        trace("cta_panel_ready", id, panel);
                        wake();
                    }
                };
            };
            if (shape_.warp_issue) {
                a.identity = {id + 1, 2ULL * panel};
                b.identity = {id + 1, 2ULL * panel + 1};
            }
            if (cache_.memory_issue()) {
                a.issue_source = GpuIssueSource{sm, id + 1, shape_.warp_issue != 0};
                b.issue_source = a.issue_source;
            }
            if (operand_read_) {
                operand_read_(a, false, ready(false));
                operand_read_(b, true, ready(true));
            } else {
                cache_.read(a, false, counters_, ready(false), 1, cache_.requester_partition(sm));
                cache_.read(b, true, counters_, ready(true), 1, cache_.requester_partition(sm));
            }
        };
        if (!shape_.warp_issue) {
            issue_reads();
            return;
        }
        const auto global = panel_work(work_for(id).global_issue, panel, steps_);
        const auto issue = sms_[cta.sm].resources.reserve(SmEngine::issue, supply_.now_fs(),
                                                           resource_cycles(global, shape_.warp_issue), shape_.clock_hz);
        trace("cta_issue_ready", id, panel);
        supply_.schedule_fs(issue.end, EventPhase::notify, std::move(issue_reads));
    }

    void compute(unsigned id, Sm& sm) {
        auto& cta = ctas_[id];
        const auto panel = cta.computed;
        cta.ring[panel % shape_.panel_slots].state = PanelState::computing;
        const auto now = supply_.now_fs();
        sm.computing = true;
        Time finish;
        if (shape_.warp_issue) {
            const auto issue = sm.resources.reserve(SmEngine::issue, now,
                resource_cycles(shape_.hmmas_per_panel, shape_.warp_issue), shape_.clock_hz);
            const auto tensor = sm.resources.reserve(SmEngine::tensor, issue.begin, panel_cycles_, shape_.clock_hz);
            finish = std::max(issue.end, tensor.end);
            supply_.schedule_fs(tensor.begin, EventPhase::notify, [this, id] {
                trace("cta_tensor_start", id, shape_.hmmas_per_panel);
                trace("cta_tensor_cycles", id, panel_cycles_);
            });
        } else {
            if (!sm.cycles || add_time(sm.compute_origin, cycle_time(sm.cycles, shape_.clock_hz)) != now) {
                sm.compute_origin = now;
                sm.cycles = 0;
            }
            if (panel_cycles_ > std::numeric_limits<std::uint64_t>::max() - sm.cycles)
                throw std::overflow_error("Decode CTA Tensor cycle budget overflow");
            sm.cycles += panel_cycles_;
            trace("cta_tensor_start", id, shape_.hmmas_per_panel);
            trace("cta_tensor_cycles", id, panel_cycles_);
            finish = add_time(sm.compute_origin, cycle_time(sm.cycles, shape_.clock_hz));
        }
        supply_.schedule_fs(finish, EventPhase::publish, [this, id, panel] {
            auto& cta = ctas_[id];
            sms_[cta.sm].computing = false;
            cta.ring[panel % shape_.panel_slots] = {};
            ++cta.computed;
            trace("cta_tensor_end", id, panel);
            wake();
        });
    }

    void issue_store(unsigned id) {
        auto& cta = ctas_[id];
        cta.writing = true;
        const auto tile = id % tiles_;
        auto output = output_;
        output.address += Address(tile) * shape_.tile_n * 2;
        output.span_bytes = shape_.tile_n * 2;

        if (cache_.memory_issue()) output.issue_source = GpuIssueSource{cta.sm, id + 1};
        const auto write = [this, output, id, tile](double) {
            cache_.gpu_write(output, [this, id, tile](double, bool ok) {
                if (!ok) throw std::runtime_error("Decode CTA store failed");
                ++published_[tile];
                auto& cta = ctas_[id];
                auto& sm = sms_[cta.sm];
                const auto member = std::find(sm.ctas.begin(), sm.ctas.end(), id);
                if (std::size_t(member - sm.ctas.begin()) < sm.cursor) --sm.cursor;
                sm.ctas.erase(member);
                ++retired_;
                trace("cta_retire", id);
                wake();
            });
        };
        if (id / tiles_) {
            cache_.read(output, false, counters_, [this, write](double) {
                supply_.schedule_fs(add_time(supply_.now_fs(), cycle_time(1, shape_.clock_hz)), EventPhase::publish,
                                    [write] { write(0); });
            });
        } else {
            write(0);
        }
    }

    GpuReplaySupply& supply_;
    GpuL2& cache_;
    GpuCacheStats& counters_;
    GpuAccess input_, weight_, output_;
    DecodeCtaGeometry shape_;
    OperandRead operand_read_;
    unsigned tiles_ = 0, steps_ = 0, next_ = 0, retired_ = 0, dispatch_sm_ = 0;
    std::uint64_t panel_cycles_ = 0;
    bool armed_ = false;
    std::vector<Cta> ctas_;
    std::vector<Sm> sms_;
    std::vector<unsigned> published_;
};

}  // namespace hbf_hybrid
