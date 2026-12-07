#pragma once

#include "gpu_replay_supply.hpp"
#include "gpu_l2_tags.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <limits>
#include <list>
#include <map>
#include <memory_resource>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace hbf_hybrid {

struct GpuCacheStats {
    Address hit = 0, weight_hit = 0, merged = 0, misses = 0;
    Address request_sectors = 0, lookup_miss_sectors = 0, new_hbm_sectors = 0, bypass_bytes = 0;
    Address remote_hit_sectors = 0;
    Address hbm_refill_extra_bytes = 0;
};

struct GpuL2SliceTiming {
    std::optional<double> cross_slice_merge_ns{};
    bool independent_return = false;
};

class GpuL2 {
public:
    GpuL2(Address capacity, double lookup_ns, double bytes_per_ns, GpuReplaySupply& supply,
          bool write_allocate = false, bool compact_local = false, bool count_sectors = false,
          std::optional<GpuL2Geometry> geometry = {}, double remote_hit_ns = 0, bool write_back = false,
          bool hbm_sector_fill = false, GpuL2SliceTiming slice_timing = {})
        : capacity_(capacity), lookup_ns_(lookup_ns), bytes_per_ns_(bytes_per_ns), remote_hit_ns_(remote_hit_ns),
          supply(supply),
          compact_local_(!geometry && compact_local && capacity >= page_bytes), count_sectors_(count_sectors),
          hbm_sector_fill_(hbm_sector_fill), slice_timing_(slice_timing) {
        if (!capacity || !std::isfinite(lookup_ns) || lookup_ns < 0 ||
            !std::isfinite(bytes_per_ns) || bytes_per_ns <= 0 || !std::isfinite(remote_hit_ns) ||
            remote_hit_ns < 0 || (remote_hit_ns && (!geometry || geometry->partitions != 2))) {
            throw std::invalid_argument("Invalid GPU L2 resources");
        }
        if (geometry) tags_.emplace(capacity, *geometry);
        if ((slice_timing_.independent_return || slice_timing_.cross_slice_merge_ns) &&
            (!geometry || !geometry->a100_slices))
            throw std::invalid_argument("Slice timing requires explicit A100 slice mapping");
        if (slice_timing_.cross_slice_merge_ns &&
            (!std::isfinite(*slice_timing_.cross_slice_merge_ns) || *slice_timing_.cross_slice_merge_ns < 0))
            throw std::invalid_argument("Invalid L2 cross-slice merge window");
        if (write_back && (!write_allocate || compact_local_ || capacity < sector_bytes))
            throw std::invalid_argument("GPU L2 writeback requires sector storage and write allocation");
        supply.set_replica_evicted([this](ReplicaLocation location) { invalidate(location.generation); });
        supply.set_local_write([this, write_allocate](Address address, Address bytes) {
            discard(address, address + bytes);
            if (write_allocate) prime({Route::hbm, address, bytes});
        });
        if (write_back) {
            supply.set_gpu_store([this](Address address, Address bytes, gpu_replay::Supply::Done done) {
                store(address, bytes);
                this->supply.schedule(this->supply.now(), [done = std::move(done)](double at) { done(at, true); });
            });
        }
    }

    ~GpuL2() {
        supply.set_gpu_store({});
        supply.set_replica_evicted({});
        supply.set_local_write({});
    }
    GpuL2(const GpuL2&) = delete;
    GpuL2& operator=(const GpuL2&) = delete;

    Address resident_bytes() const { return occupancy; }
    Address capacity_bytes() const { return capacity_; }
    Address evicted_sectors() const { return evicted_sectors_; }
    Address late_cross_slice_refills() const { return late_cross_slice_refills_; }
    Address peak_slice_return_bytes() const {
        return std::max_element(slice_returns_.begin(), slice_returns_.end(),
                                [](const auto& a, const auto& b) { return a.bytes < b.bytes; })->bytes;
    }
    double slice_return_wait_ns() const { return slice_return_wait_ns_; }
    Address stored_bytes() const { return stored_bytes_; }
    Address dirty_sectors() const { return dirty_sectors_; }
    void set_replication(GpuL2Replication replication) {
        if (!tags_) throw std::logic_error("Cross-partition replication requires GPU L2 tags");
        tags_->set_replication(replication);
    }
    int requester_partition(unsigned slot) const {
        return tags_ ? int(slot % tags_->partitions()) : -1;
    }

    void set_capacity_bytes(Address capacity) {
        if (tags_) throw std::logic_error("Partitioned L2 geometry has a fixed capacity");
        if (capacity < (compact_local_ ? page_bytes : sector_bytes))
            throw std::invalid_argument("L2 capacity cannot hold a cache allocation");
        trim_to(capacity);
        capacity_ = capacity;
    }

    void discard_packet(GpuAccess access) {
        if (!access.valid()) throw std::invalid_argument("Invalid GPU L2 address range");
        visit_access(access, [this](Key key, Mask mask) {
            if (auto* sector = find_sector(key)) discard_bits(key, *sector, mask);
        }, [this](Address base) {
            if (auto it = blocks.find(base); it != blocks.end()) erase_block(it);
            return local_pages.find(base) == local_pages.end();
        });
    }

    void discard(Address begin, Address end) {
        if (begin >= end || local_pages.empty()) return;
        const auto first_page = begin - begin % page_bytes;
        if ((end - 1) / page_bytes == begin / page_bytes) {
            discard_packet({Route::hbm, begin, end - begin});
            return;
        }
        for (auto it = local_pages.lower_bound(first_page); it != local_pages.end() && it->first < end;) {
            const auto base = (it++)->first;
            const auto first = std::max(begin, base);
            const auto limit = base + std::min(end - base, page_bytes);
            discard_packet({Route::hbm, first, limit - first});
        }
    }

    double service(double now, Address bytes) {
        free = std::max(now, free) + bytes / bytes_per_ns_;
        return free;
    }

    void prime(GpuAccess access) {
        if (!access.valid() || access.cache != CachePolicy::cached)
            throw std::invalid_argument("Invalid L2 warm-up address");
        if (capacity_ < sector_bytes) return;
        visit_access(access, [this](Key key, Mask mask) {
            std::optional<ReplicaLocation> replica;
            if (key.route == Route::staged) {
                replica = supply.ready_replica(Route::staged, page(key));
                if (!replica) return;
            }
            fill(key, entry(key), mask, replica);
        }, [this](Address base) {
            if (auto found = blocks.find(base); found != blocks.end()) {
                if (found->second.pending || found->second.first) return false;
                lru.splice(lru.begin(), lru, found->second.position);
            } else {
                if (local_pages.find(base) != local_pages.end()) return false;
                publish_block(base, new_block(base, nullptr));
            }
            return true;
        });
    }

    void read(GpuAccess access, bool weight, GpuCacheStats& total, gpu_replay::Supply::Event ready,
              unsigned copies = 1, int requester = -1, bool replicate = true) {
        if (!access.valid() || !ready || !copies || access.bytes() > no_deadline / copies)
            throw std::invalid_argument("Invalid GPU L2 read");
        if (tags_ && !tags_->accepts_requester(requester))
            throw std::invalid_argument("Invalid requesting GPU L2 partition");
        if (access.cache == CachePolicy::bypass || capacity_ < sector_bytes) {
            if (copies != 1) throw std::invalid_argument("Cannot share uncached GPU reads");
            total.misses += access.bytes();
            if (count_sectors_) total.bypass_bytes += access.bytes();
            supply.read_access(access, [ready = std::move(ready)](double at, bool ok, auto) {
                if (!ok) throw std::runtime_error("Uncached GPU read failed");
                ready(at);
            });
            return;
        }
        supply.schedule(supply.now() + lookup_ns_,
            [this, access, weight, &total, ready = std::move(ready), copies, requester, replicate](double now) mutable {
                lookup(access, weight, total, std::move(ready), now, copies, requester, replicate);
            });
    }

private:
    using Mask = std::uint32_t;
    static constexpr Address sector_bytes = l2_sector_bytes;
    static_assert(page_bytes % sector_bytes == 0);
    struct Key {
        Route route;
        Address base;
        bool block = false;
        bool operator==(const Key& other) const {
            return route == other.route && base == other.base && block == other.block;
        }
    };
    struct KeyHash {
        std::size_t operator()(Key key) const {
            return std::hash<Address>{}((key.base / sector_bytes) * 3 + static_cast<Address>(key.route));
        }
    };
    struct Fill {
        ReadSpan span;
        std::vector<Key> sectors;
        std::vector<gpu_replay::Supply::Event> consumers;
        int replica_partition = -1;
        int ingress_partition = -1;
        double lookup_ns = 0;
    };
    struct Pending {
        Fill* operation;
        Mask mask;
    };
    static constexpr unsigned slice_count = 2 * GpuL2Tags::slices_per_partition;
    static_assert(slice_count <= std::numeric_limits<std::uint8_t>::max());
    struct SlicePort { double free_ns = 0; Address bytes = 0; };
    using ReturnBytes = std::vector<std::pair<unsigned, Address>>;
    using Recency = std::pmr::list<Key>;

    struct Sector {
        explicit Sector(std::pmr::memory_resource* resource) : pending(resource) {}

        Mask valid = 0;
        Mask dirty = 0;
        std::uint64_t generation = 0;
        Recency::iterator position;
        std::pmr::vector<Pending> pending;
    };
    // A local block represents consecutive LRU positions within a page, or
    // an entire page waiting on one fill. Partial accesses expand it to sectors.
    struct Block {
        Fill* pending;
        Address first = 0;
        Recency::iterator position{};
    };
    static constexpr Address sectors_per_line = GpuL2Tags::line_bytes / sector_bytes;
    // The host index groups neighboring sectors. Each sector retains its own fill and validity.
    struct SectorLine {
        std::array<std::optional<Sector>, sectors_per_line> sectors;
        unsigned occupied = 0;
    };
    using Entries = std::pmr::unordered_map<Key, SectorLine, KeyHash>;
    using Blocks = std::pmr::unordered_map<Address, Block>;
    using LocalPages = std::pmr::map<Address, unsigned>;

    LocalPages::iterator lookup_local_page(Address base, bool insert) {
        // Consecutive sectors often belong to the same page. This remembers
        // a map entry only, without merging requests or changing L2 state.
        if (use_page_hint_ && last_page_ != local_pages.end() && last_page_->first == base)
            return last_page_;
        auto it = insert ? local_pages.try_emplace(base, 0).first : local_pages.find(base);
        if (use_page_hint_) last_page_ = it;
        return it;
    }

    void erase_local_page(LocalPages::iterator it) {
        if (it == last_page_) last_page_ = local_pages.end();
        local_pages.erase(it);
    }

    static Key line_key(Key key) {
        return {key.route, key.base - key.base % GpuL2Tags::line_bytes};
    }

    static auto& slot(SectorLine& line, Key key) {
        return line.sectors[(key.base / sector_bytes) % sectors_per_line];
    }

    SectorLine* find_line(Key key) {
        const auto line = line_key(key);
        if (recent_line_ && recent_key_ == line) return recent_line_;
        const auto it = entries.find(line);
        if (it == entries.end()) return nullptr;
        recent_key_ = line;
        return recent_line_ = &it->second;
    }

    Sector* find_sector(Key key) {
        auto* line = find_line(key);
        if (!line) return nullptr;
        auto& sector = slot(*line, key);
        return sector ? &*sector : nullptr;
    }

    Sector& entry(Key key) {
        const auto line = line_key(key);
        if (!recent_line_ || !(recent_key_ == line)) {
            recent_line_ = &entries.try_emplace(line).first->second;
            recent_key_ = line;
        }
        auto& sector = slot(*recent_line_, key);
        if (!sector) {
            sector.emplace(&storage_);
            ++recent_line_->occupied;
            if (key.route == Route::hbm) ++lookup_local_page(page(key), true)->second;
        }
        return *sector;
    }

    void erase(Key key) {
        if (key.route == Route::hbm) {
            auto local = lookup_local_page(page(key), false);
            if (--local->second == 0) erase_local_page(local);
        }
        auto* line = find_line(key);
        slot(*line, key).reset();
        if (--line->occupied == 0) {
            recent_line_ = nullptr;
            entries.erase(line_key(key));
        }
    }

    static Mask bits(Address offset, Address length) {
        return static_cast<Mask>(((std::uint64_t{1} << length) - 1) << offset);
    }

    static Address page(Key key) { return key.base - key.base % page_bytes; }

    template <typename Visit, typename WholePage>
    void visit_access(GpuAccess access, Visit visit, WholePage whole_page) {
        for (unsigned row = 0; row < access.spans; ++row) {
            auto cursor = access.address + row * access.stride;
            const auto end = cursor + access.span_bytes;
            while (cursor < end) {
                auto limit = end;
                if (compact_local_ && access.route == Route::hbm) {
                    const auto base = cursor - cursor % page_bytes;
                    limit = base + std::min(end - base, page_bytes);
                    if (cursor == base && limit - base == page_bytes && whole_page(base)) {
                        cursor = limit;
                        continue;
                    }
                    if (auto found = blocks.find(base); found != blocks.end()) expand_block(found);
                }
                while (cursor < limit) {
                    const auto offset = cursor % sector_bytes;
                    const auto length = std::min(limit - cursor, sector_bytes - offset);
                    visit(Key{access.route, cursor - offset}, bits(offset, length));
                    cursor += length;
                }
            }
        }
    }

    void store(Address address, Address bytes) {
        GpuAccess access{Route::hbm, address, bytes};
        if (!access.valid()) throw std::invalid_argument("Invalid GPU L2 store span");
        stored_bytes_ += bytes;
        visit_access(access, [this](Key key, Mask mask) {
            auto& sector = entry(key);
            if (tags_) tags_->discard(key.route, key.base, mask);
            for (auto& pending : sector.pending) pending.mask &= ~mask;
            fill(key, sector, mask, {});
            if (!sector.dirty) ++dirty_sectors_;
            sector.dirty |= mask;
        }, [](Address) { return false; });
    }

    void write_dirty(Key key, Sector& sector, Mask lost) {
        if (!(sector.dirty & lost)) return;
        supply.write_l2_sector(key.base);
        sector.dirty = 0;
        --dirty_sectors_;
    }

    Block& new_block(Address base, Fill* pending) {
        local_pages.emplace(base, 1);
        return blocks.emplace(base, Block{pending}).first->second;
    }

    void erase_block(Blocks::iterator it) {
        if (!it->second.pending) {
            lru.erase(it->second.position);
            occupancy -= page_bytes - it->second.first;
        }
        erase_local_page(local_pages.find(it->first));
        blocks.erase(it);
    }

    void expand_block(Blocks::iterator it) {
        const auto base = it->first;
        const auto block = it->second;
        blocks.erase(it);
        erase_local_page(local_pages.find(base));
        // An ascending read touches the highest address last. Preserve the
        // individual recency positions when expanding back into the LRU.
        for (Address offset = page_bytes; offset > block.first; offset -= sector_bytes) {
            const Key key{Route::hbm, base + offset - sector_bytes};
            auto& sector = entry(key);
            if (block.pending) {
                sector.pending.push_back({block.pending, ~Mask{0}});
            } else {
                sector.valid = ~Mask{0};
                sector.position = lru.insert(block.position, key);
            }
        }
        if (!block.pending) lru.erase(block.position);
    }

    static Fill& append_fragment(std::deque<Fill>& fragments, Route route, Address address, Address bytes) {
        if (!fragments.empty() && fragments.back().span.address + fragments.back().span.bytes == address &&
            (route == Route::hbm || address % page_bytes)) {
            fragments.back().span.bytes += bytes;
        } else {
            fragments.push_back({{address, bytes}, {}, {}});
        }
        return fragments.back();
    }

    static void add_fragments(std::deque<Fill>& fragments, Key key, Sector& sector, Mask missing,
                              int requester, double now) {
        while (missing) {
            const unsigned begin = __builtin_ctz(missing);
            const Mask remaining = missing >> begin;
            const auto length = remaining == ~Mask{0} ? sector_bytes : __builtin_ctz(~remaining);
            const auto address = key.base + begin;
            auto& fill = append_fragment(fragments, key.route, address, length);
            fill.ingress_partition = requester;
            fill.lookup_ns = now;
            const Mask mask = bits(begin, length);
            if (!sector.pending.empty() && sector.pending.back().operation == &fill) {
                sector.pending.back().mask |= mask;
            } else {
                sector.pending.push_back({&fill, mask});
                fill.sectors.push_back(key);
            }
            missing &= ~mask;
        }
    }

    auto tag_eviction() {
        return [this](Route route, Address base, Mask mask) {
            const Key key{route, base};
            auto* found = find_sector(key);
            if (!found) throw std::logic_error("Evicted GPU L2 tag has no data");
            auto& sector = *found;
            write_dirty(key, sector, mask);
            if (sector.valid & ~mask) sector.valid &= ~mask;
            else {
                evict(key, sector);
                ++evicted_sectors_;
                if (sector.pending.empty()) erase(key);
            }
        };
    }

    void return_after(double now, double remote_ready, Address bytes, const ReturnBytes& by_slice,
                      const gpu_replay::Supply::Event& ready) {
        if (!by_slice.empty()) {
            if (remote_ready > now) {
                supply.schedule(remote_ready, [this, bytes, by_slice, ready](double at) {
                    return_after(at, at, bytes, by_slice, ready);
                });
                return;
            }
            double finish = now;
            for (const auto& [slice, count] : by_slice) {
                auto& port = slice_returns_[slice];
                const auto start = std::max(port.free_ns, now);
                slice_return_wait_ns_ += start - now;
                port.bytes += count;
                port.free_ns = start + count * (slice_count / bytes_per_ns_);
                finish = std::max(finish, port.free_ns);
            }
            supply.schedule(finish, ready);
            return;
        }
        if (remote_ready <= now) {
            supply.schedule(service(now, bytes), ready);
            return;
        }
        // 数据到达本分区时才占用 L2 返回端口，避免抢占更早就绪的读取。
        supply.schedule(remote_ready, [this, bytes, ready](double at) {
            supply.schedule(service(at, bytes), ready);
        });
    }

    void lookup(GpuAccess access, bool weight, GpuCacheStats& total,
                gpu_replay::Supply::Event ready, double now, unsigned copies, int requester, bool replicate) {
        std::shared_ptr<std::deque<Fill>> fragments;
        std::unordered_set<Fill*> dependencies;
        bool needs_remote = false;
        ReturnBytes by_slice;
        std::array<std::uint8_t, slice_count> return_entries{};
        const auto account_return = [&](Address address, int provider, Mask mask) {
            if (!slice_timing_.independent_return || !mask) return;
            const auto slice = tags_->slice(address, provider);
            const auto bytes = static_cast<Address>(__builtin_popcount(mask)) * copies;
            auto& entry = return_entries[slice];
            if (entry) {
                by_slice[entry - 1].second += bytes;
            } else {
                by_slice.emplace_back(slice, bytes);
                entry = static_cast<std::uint8_t>(by_slice.size());
            }
        };
        visit_access(access, [&](Key key, Mask wanted) {
            auto& sector = entry(key);
            const Mask hit = wanted & sector.valid;
            if (count_sectors_) {
                total.request_sectors += copies;
                if (wanted & ~hit) total.lookup_miss_sectors += copies;
            }
            if (hit) {
                const auto bytes = static_cast<Address>(__builtin_popcount(hit)) * copies;
                total.hit += bytes;
                if (weight) total.weight_hit += bytes;
                if (tags_) {
                    const bool remote = tags_->hit(key.route, key.base, hit, requester, replicate, tag_eviction());
                    if (remote) {
                        needs_remote = true;
                        if (count_sectors_) total.remote_hit_sectors += copies;
                    }
                    if (slice_timing_.independent_return) {
                        const auto local = tags_->slice(key.base, requester) / GpuL2Tags::slices_per_partition;
                        account_return(key.base, remote ? int(1 - local) : int(local), hit);
                    }
                } else lru.splice(lru.begin(), lru, sector.position);
                wanted &= ~hit;
            }
            // Both ingress partitions can still use an early in-flight
            // fill. A late join is an optional sensitivity, for HBM reads.
            bool late_join = false;
            account_return(key.base, -1, wanted);
            for (const auto& pending : sector.pending) {
                const Mask joined = wanted & pending.mask;
                if (!joined) continue;
                if (slice_timing_.cross_slice_merge_ns && key.route == Route::hbm &&
                    now - pending.operation->lookup_ns > *slice_timing_.cross_slice_merge_ns &&
                    tags_->slice(key.base, requester) != tags_->slice(key.base, pending.operation->ingress_partition)) {
                    late_join = true;
                    continue;
                }
                total.merged += static_cast<Address>(__builtin_popcount(joined)) * copies;
                dependencies.insert(pending.operation);
                wanted &= ~joined;
            }
            if (!wanted) return;
            if (late_join) ++late_cross_slice_refills_;
            if (!fragments) fragments = std::make_shared<std::deque<Fill>>();
            const auto bytes = static_cast<Address>(__builtin_popcount(wanted));
            total.misses += bytes;
            total.merged += bytes * (copies - 1);
            if (count_sectors_ && key.route == Route::hbm) ++total.new_hbm_sectors;
            if (hbm_sector_fill_ && key.route == Route::hbm && bytes < sector_bytes) {
                // DRAM serves a sector even when a load asks for only part of it.
                // Do not publish the bytes that are already valid or in flight.
                Mask new_bytes = ~sector.valid;
                for (const auto& pending : sector.pending) new_bytes &= ~pending.mask;
                total.hbm_refill_extra_bytes += sector_bytes - bytes;
                auto& fill = append_fragment(*fragments, key.route, key.base, sector_bytes);
                fill.ingress_partition = requester;
                fill.lookup_ns = now;
                sector.pending.push_back({&fill, new_bytes});
                fill.sectors.push_back(key);
            } else {
                add_fragments(*fragments, key, sector, wanted, requester, now);
            }
        }, [&](Address base) {
            constexpr auto sectors = page_bytes / sector_bytes;
            if (auto found = blocks.find(base); found != blocks.end()) {
                auto& block = found->second;
                if (block.first) return false;
                if (block.pending) {
                    total.merged += page_bytes * copies;
                    if (count_sectors_) total.lookup_miss_sectors += sectors * copies;
                    dependencies.insert(block.pending);
                } else {
                    total.hit += page_bytes * copies;
                    if (weight) total.weight_hit += page_bytes * copies;
                    lru.splice(lru.begin(), lru, block.position);
                }
            } else {
                if (local_pages.find(base) != local_pages.end()) return false;
                if (!fragments) fragments = std::make_shared<std::deque<Fill>>();
                auto& fragment = append_fragment(*fragments, Route::hbm, base, page_bytes);
                fragment.sectors.push_back({Route::hbm, base, true});
                new_block(base, &fragment);
                total.misses += page_bytes;
                total.merged += page_bytes * (copies - 1);
                if (count_sectors_) {
                    total.lookup_miss_sectors += sectors * copies;
                    total.new_hbm_sectors += sectors;
                }
            }
            if (count_sectors_) total.request_sectors += sectors * copies;
            return true;
        });

        const auto bytes = access.bytes() * copies;
        const auto remote_ready = now + (needs_remote ? remote_hit_ns_ : 0);
        if (dependencies.empty() && !fragments) {
            return_after(now, remote_ready, bytes, by_slice, ready);
            return;
        }
        // All fragments and joined fills contribute to the same GPU request.
        // Keep a single copy of its return plan across their callbacks.
        struct PendingReturn {
            std::size_t remaining;
            Address bytes;
            double remote_ready;
            ReturnBytes by_slice;
            gpu_replay::Supply::Event ready;
        };
        auto pending_return = std::make_shared<PendingReturn>(PendingReturn{
            dependencies.size() + (fragments ? fragments->size() : 0), bytes, remote_ready,
            std::move(by_slice), std::move(ready)});
        const auto consume = [this, pending_return](double at) {
            if (--pending_return->remaining == 0)
                return_after(at, pending_return->remote_ready, pending_return->bytes,
                             pending_return->by_slice, pending_return->ready);
        };
        for (auto* dependency : dependencies) dependency->consumers.push_back(consume);
        if (!fragments) return;
        std::vector<ReadSpan> ranges;
        ranges.reserve(fragments->size());
        for (auto& fragment : *fragments) {
            fragment.replica_partition = replicate ? requester : -1;
            ranges.push_back(fragment.span);
            fragment.consumers.push_back(consume);
        }
        // 每个物理片段独立就绪。后来合并的读取只等待自身需要的片段。
        supply.read_fragments(access.route, std::move(ranges),
            [this, fragments](ReadSpan span, Time at, bool ok, auto replica) {
                if (!ok) throw std::runtime_error("Supply request failed");
                auto fragment = std::lower_bound(fragments->begin(), fragments->end(), span.address,
                    [](const Fill& fill, Address address) { return fill.span.address < address; });
                if (fragment == fragments->end() || fragment->span.address != span.address ||
                    fragment->span.bytes != span.bytes)
                    throw std::logic_error("Supply completion does not match the requested L2 fragment");
                complete(*fragment, replica);
                for (const auto& consumer : fragment->consumers) consumer(static_cast<double>(at) / fs_per_ns);
            });
    }

    void complete(Fill& operation, std::optional<ReplicaLocation> replica) {
        const auto route = operation.sectors.front().route;
        if (route == Route::staged && replica) {
            const auto visible = supply.ready_replica(Route::staged, replica->source_page);
            if (!visible || visible->target_page != replica->target_page || visible->generation != replica->generation)
                replica.reset();
        }
        for (const auto key : operation.sectors) {
            if (!key.block) {
                complete_sector(key, operation, replica);
            } else if (auto found = blocks.find(key.base); found != blocks.end()) {
                if (found->second.pending == &operation) publish_block(key.base, found->second);
            } else if (local_pages.find(key.base) != local_pages.end()) {
                for (Address offset = 0; offset < page_bytes; offset += sector_bytes)
                    complete_sector({Route::hbm, key.base + offset}, operation, {});
            }
        }
    }

    void complete_sector(Key key, Fill& operation, std::optional<ReplicaLocation> replica) {
        auto* found = find_sector(key);
        if (!found) return;
        auto& sector = *found;
        auto pending = std::find_if(sector.pending.begin(), sector.pending.end(),
                                    [&](const Pending& p) { return p.operation == &operation; });
        if (pending == sector.pending.end()) return;
        const auto mask = pending->mask;
        sector.pending.erase(pending);
        if (key.route != Route::staged) fill(key, sector, mask, {}, operation.replica_partition);
        else if (replica) fill(key, sector, mask, replica, operation.replica_partition);
        if (!sector.valid && sector.pending.empty()) erase(key);
    }

    void invalidate(std::uint64_t generation) {
        auto found = by_replica.find(generation);
        while (found != by_replica.end()) {
            const auto key = *found->second.begin();
            auto& sector = *find_sector(key);
            if (tags_) tags_->discard(key.route, key.base, sector.valid);
            evict(key, sector);
            if (sector.pending.empty()) erase(key);
            found = by_replica.find(generation);
        }
    }

    void evict(Key key, Sector& sector) {
        write_dirty(key, sector, sector.valid);
        if (sector.generation) {
            auto refs = by_replica.find(sector.generation);
            refs->second.erase(key);
            if (refs->second.empty()) by_replica.erase(refs);
            sector.generation = 0;
        }
        occupancy -= sector_bytes;
        if (!tags_) lru.erase(sector.position);
        sector.valid = 0;
    }

    void discard_bits(Key key, Sector& sector, Mask mask) {
        write_dirty(key, sector, mask);
        if (tags_ && (sector.valid & mask)) tags_->discard(key.route, key.base, mask);
        if ((sector.valid & mask) && !(sector.valid & ~mask)) evict(key, sector);
        else sector.valid &= ~mask;
        // 旧请求仍可完成。写完成后发起的读取不会加入写前的在途填充。
        for (auto& pending : sector.pending) pending.mask &= ~mask;
        if (!sector.valid && sector.pending.empty()) erase(key);
    }

    void make_room(Address bytes) {
        trim_to(capacity_ - bytes);
    }

    void trim_to(Address limit) {
        while (occupancy > limit) {
            const auto victim = lru.back();
            if (victim.block) {
                const auto it = blocks.find(victim.base);
                const auto need = std::min(occupancy - limit, page_bytes);
                const auto remove = (need + sector_bytes - 1) / sector_bytes * sector_bytes;
                if (remove >= page_bytes - it->second.first) {
                    erase_block(it);
                } else {
                    // The oldest sectors are first in address order. Stream a
                    // partial eviction without materializing the rest of the page.
                    it->second.first += remove;
                    occupancy -= remove;
                }
            } else {
                auto& sector = *find_sector(victim);
                evict(victim, sector);
                if (sector.pending.empty()) erase(victim);
            }
        }
    }

    void publish_block(Address base, Block& block) {
        make_room(page_bytes);
        lru.push_front({Route::hbm, base, true});
        block.position = lru.begin();
        block.pending = nullptr;
        occupancy += page_bytes;
    }

    void fill(Key key, Sector& sector, Mask mask, std::optional<ReplicaLocation> replica, int requester = -1) {
        if (!mask) return;
        if (tags_) tags_->fill(key.route, key.base, mask, requester, tag_eviction());
        if (!sector.valid) {
            if (!tags_) {
                make_room(sector_bytes);
                lru.push_front(key);
                sector.position = lru.begin();
            }
            occupancy += sector_bytes;
            if (replica) {
                sector.generation = replica->generation;
                by_replica[replica->generation].insert(key);
            }
        } else if (!tags_) lru.splice(lru.begin(), lru, sector.position);
        sector.valid |= mask;
    }

    Address capacity_;
    double lookup_ns_, bytes_per_ns_, remote_hit_ns_;
    GpuReplaySupply& supply;
    bool compact_local_;
    bool count_sectors_;
    bool hbm_sector_fill_;
    GpuL2SliceTiming slice_timing_;
    std::optional<GpuL2Tags> tags_;
    std::array<SlicePort, slice_count> slice_returns_{};
    Address late_cross_slice_refills_ = 0;
    double slice_return_wait_ns_ = 0;
    Address evicted_sectors_ = 0;
    Address stored_bytes_ = 0, dirty_sectors_ = 0;
    // Cache nodes and pending masks are recycled within the single-threaded replay.
    std::pmr::unsynchronized_pool_resource storage_;
    Entries entries{&storage_};
    // References survive rehash. erase() clears this hint before destroying the line.
    Key recent_key_{};
    SectorLine* recent_line_ = nullptr;
    Blocks blocks{&storage_};
    LocalPages local_pages{&storage_};
    LocalPages::iterator last_page_ = local_pages.end();
    const bool use_page_hint_ = std::getenv("V3_L2_PAGE_LOOKUP_HINT") != nullptr;
    std::unordered_map<std::uint64_t, std::unordered_set<Key, KeyHash>> by_replica;
    Recency lru{&storage_};
    Address occupancy = 0;
    double free = 0;
};

}  // namespace hbf_hybrid
