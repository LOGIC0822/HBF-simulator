#pragma once

#include "gpu_replay_supply.hpp"
#include "gpu_l2_tags.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <deque>
#include <iterator>
#include <list>
#include <map>
#include <memory_resource>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

namespace hbf_hybrid {

struct GpuCacheStats {
    Address hit = 0, weight_hit = 0, merged = 0, misses = 0;
    Address ready_hit_sectors = 0, unique_lookup_miss_sectors = 0;
    Address in_flight_join_sectors = 0, batch_duplicate_miss_sectors = 0;
    Address request_sectors = 0, lookup_miss_sectors = 0, new_hbm_sectors = 0, bypass_bytes = 0;
    Address remote_hit_sectors = 0;
};

struct GpuL2SliceTiming {
    std::optional<double> cross_slice_merge_ns{};
    bool independent_return = false;
    unsigned fills_per_slice = 32;
    unsigned readers_per_fill = 16;  // Includes the initiating lookup.
    unsigned descriptors_per_slice = 64;  // Waiting and submitted fills share this budget.
    // One slot holds all dirty sectors displaced by one cache mutation.
    unsigned writeback_slots = 0;
};

class GpuL2 {
public:
    GpuL2(Address capacity, double lookup_ns, double bytes_per_ns, GpuReplaySupply& supply,
          bool write_allocate = false, bool compact_local = false, bool count_sectors = false,
          std::optional<GpuL2Geometry> geometry = {}, double remote_hit_ns = 0, bool write_back = false,
          GpuL2SliceTiming slice_timing = {})
        : capacity_(capacity), lookup_ns_(lookup_ns), bytes_per_ns_(bytes_per_ns), remote_hit_ns_(remote_hit_ns),
          supply(supply),
          compact_local_(!geometry && compact_local && capacity >= page_bytes), count_sectors_(count_sectors),
          slice_timing_(slice_timing) {
        if (!capacity || !std::isfinite(lookup_ns) || lookup_ns < 0 ||
            !std::isfinite(bytes_per_ns) || bytes_per_ns <= 0 || !std::isfinite(remote_hit_ns) ||
            remote_hit_ns < 0 || (remote_hit_ns && (!geometry || geometry->partitions != 2))) {
            throw std::invalid_argument("Invalid GPU L2 resources");
        }
        if (geometry) tags_.emplace(capacity, *geometry);
        if (!slice_timing_.fills_per_slice || !slice_timing_.readers_per_fill || !slice_timing_.descriptors_per_slice)
            throw std::invalid_argument("An L2 Slice needs fill and reader slots");
        if ((slice_timing_.independent_return || slice_timing_.cross_slice_merge_ns) &&
            (!geometry || !geometry->a100_slices))
            throw std::invalid_argument("Slice timing requires explicit A100 slice mapping");
        if (slice_timing_.cross_slice_merge_ns &&
            (!std::isfinite(*slice_timing_.cross_slice_merge_ns) || *slice_timing_.cross_slice_merge_ns < 0))
            throw std::invalid_argument("Invalid L2 cross-slice merge window");
        if (write_back && (!write_allocate || compact_local_ || capacity < sector_bytes))
            throw std::invalid_argument("GPU L2 writeback requires sector storage and write allocation");
        if (slice_timing_.writeback_slots && (!write_back || !geometry || !supply.phased_core()))
            throw std::invalid_argument("Finite writeback requires tagged phased writeback");
        supply.set_replica_evicted([this](ReplicaLocation location) { invalidate(location.generation); });
        supply.set_local_write([this, write_allocate](Address address, Address bytes) {
            discard(address, address + bytes);
            if (write_allocate) prime({Route::hbm, address, bytes});
        });
        if (write_back) {
            supply.set_gpu_store([this](Address address, Address bytes, gpu_replay::Supply::Done done) {
                if (slice_timing_.writeback_slots) {
                    submit_store({Route::hbm, address, bytes}, std::move(done));
                    return;
                }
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

    void configure_memory_issue(GpuMemoryIssueConfig config) {
        if (memory_issue_ || !supply.phased_core() || (config.packet_bytes % 32))
            throw std::invalid_argument("GPU memory issue requires the phased core and sector-aligned packets");
        memory_issue_ = std::make_unique<GpuMemoryIssue>(config, [this] { return supply.now_fs(); },
            [this](Time at, GpuMemoryIssue::Completion wake) {
                supply.schedule_fs(at, EventPhase::arbitrate, std::move(wake));
            });
    }
    const GpuMemoryIssue* memory_issue() const { return issue_enabled_ ? memory_issue_.get() : nullptr; }
    const GpuMemoryIssue* memory_issue_totals() const { return memory_issue_.get(); }
    void observe_residency(GpuL2Tags::Observer cb) {
        if (!tags_) throw std::logic_error("Residency observer requires tag storage");
        residency_observer_ = std::move(cb);
        tags_->observe(residency_observer_);
    }
    void protect_resident(GpuAccess access) {
        if (!tags_ || !access.valid())
            throw std::invalid_argument("Priority requires a valid resident address");
        for (unsigned row = 0; row < access.spans; ++row) {
            const auto start = access.address + row * access.stride;
            const auto end = start + access.span_bytes;
            for (auto address = start - start % GpuL2Tags::line_bytes;; address += GpuL2Tags::line_bytes) {
                tags_->protect(access.route, address);
                if (end - address <= GpuL2Tags::line_bytes) break;
            }
        }
    }

    void enable_memory_issue(bool enabled) {
        if (memory_issue_ && !memory_issue_->idle())
            throw std::logic_error("Cannot switch GPU issue mode with outstanding requests");
        issue_enabled_ = enabled;
    }

    void gpu_write(GpuAccess range, gpu_replay::Supply::Done done) {
        const auto start = [this, range, done = std::move(done)](GpuMemoryIssue::Completion release) {
            struct Join { unsigned left; bool ok = true; };
            auto join = std::make_shared<Join>(Join{range.spans});
            for (unsigned row = 0; row < range.spans; ++row)
                supply.write_local(range.address + row * range.stride, range.span_bytes,
                    [join, done, release](double at, bool ok) {
                        join->ok &= ok;
                        if (--join->left) return;
                        if (release) release();
                        done(at, join->ok);
                    });
        };
        if (memory_issue()) memory_issue_->enqueue(issue_source(range), supply.now_fs(), start);
        else start({});
    }

    Address resident_bytes() const { return occupancy; }
    Address capacity_bytes() const { return capacity_; }
    Address evicted_sectors() const { return evicted_sectors_; }
    Address late_cross_slice_refills() const { return late_cross_slice_refills_; }
    Address max_slice_return_service_bytes() const {
        return std::max_element(slice_returns_.begin(), slice_returns_.end(),
                                [](const auto& a, const auto& b) { return a.bytes < b.bytes; })->bytes;
    }
    double slice_return_wait_ns() const { return slice_return_wait_ns_; }
    Address stored_bytes() const { return stored_bytes_; }
    Address dirty_sectors() const { return dirty_sectors_; }
    unsigned writeback_slots_used() const { return writeback_slots_used_; }
    unsigned peak_writeback_slots() const { return peak_writeback_slots_; }
    std::uint64_t blocked_writeback_mutations() const { return blocked_writeback_mutations_; }
    Address writeback_pending_mutations() const { return writeback_waiters_.size(); }

    unsigned peak_fills() const { return peak_fills_; }
    unsigned peak_fill_readers() const { return peak_fill_readers_; }
    Address reader_retries() const { return reader_retries_; }
    unsigned peak_descriptors() const { return peak_descriptors_; }
    Address descriptor_retries() const { return descriptor_retries_; }
    Address descriptor_credit_wakes() const { return descriptor_credit_wakes_; }
    Address descriptor_address_wakes() const { return descriptor_address_wakes_; }
    unsigned descriptors_in_use() const {
        unsigned total = 0;
        for (const auto count : descriptors_live_) total += count;
        return total;
    }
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
        if (slice_timing_.writeback_slots && dirty_sectors_) {
            unsigned slots_needed = 0;
            visit_access(access, [this, &slots_needed](Key key, Mask mask) {
                if (const auto* sector = find_sector(key); sector && (sector->dirty & mask)) ++slots_needed;
            }, [](Address) { return false; });
            if (slots_needed && (!writeback_waiters_.empty() ||
                slots_needed > slice_timing_.writeback_slots - writeback_slots_used_))
                throw std::logic_error("Use asynchronous L2 discard when writeback can block");
        }
        visit_access(access, [this](Key key, Mask mask) {
            if (auto* sector = find_sector(key)) {
                const bool dirty = slice_timing_.writeback_slots && (sector->dirty & mask);
                if (!mutate_with_writeback(dirty, [&] { discard_bits(key, *sector, mask); }))
                    throw std::logic_error("Synchronous GPU L2 discard needs a drained writeback boundary");
            }
        }, [this](Address base) {
            if (auto it = blocks.find(base); it != blocks.end()) erase_block(it);
            return local_pages.find(base) == local_pages.end();
        });
    }

    // Completion marks invalidation. Issued dirty transactions can still
    // occupy writeback slots and are drained through the normal HBM callbacks.
    void discard_packet_async(GpuAccess access, gpu_replay::Supply::Done done) {
        if (!access.valid() || !done) throw std::invalid_argument("Invalid asynchronous GPU L2 discard");
        if (!slice_timing_.writeback_slots) {
            discard_packet(access);
            supply.schedule(supply.now(), [done = std::move(done)](double at) { done(at, true); });
            return;
        }
        submit_mutation([this, access, done = std::move(done), cursor = Cursor{}]() mutable {
            visit_access(access, [this](Key key, Mask mask) {
                auto* sector = find_sector(key);
                if (!sector) return true;
                return mutate_with_writeback((sector->dirty & mask) != 0,
                    [&] { discard_bits(key, *sector, mask); });
            }, [](Address) { return false; }, &cursor);
            if (cursor.row != access.spans) return false;
            supply.schedule(supply.now(), [done](double at) { done(at, true); });
            return true;
        });
    }

    void discard(Address begin, Address end) {
        if (begin >= end || local_pages.empty()) return;
        if (slice_timing_.writeback_slots && dirty_sectors_) {
            discard_packet({Route::hbm, begin, end - begin});
            return;
        }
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
            if (!mutate_with_writeback(victim_needs_writeback(key), [&] { fill(key, entry(key), mask, replica); }))
                throw std::logic_error("GPU L2 warm-up needs a drained writeback boundary");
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
              unsigned copies = 1, int requester = -1, bool replicate = true,
              gpu_replay::Supply::Event failed = {}) {
        if (!access.valid() || !ready || !copies || access.bytes() > no_deadline / copies)
            throw std::invalid_argument("Invalid GPU L2 read");
        if (tags_ && !tags_->accepts_requester(requester))
            throw std::invalid_argument("Invalid requesting GPU L2 partition");
        if (memory_issue()) {
            issue_read(access, weight, total, std::move(ready), copies, requester, replicate, std::move(failed));
            return;
        }
        read_from_cache(access, weight, total, std::move(ready), copies, requester, replicate, std::move(failed));
    }

private:
    void read_from_cache(GpuAccess access, bool weight, GpuCacheStats& total, gpu_replay::Supply::Event ready,
                         unsigned copies, int requester, bool replicate, gpu_replay::Supply::Event failed) {
        if (access.cache == CachePolicy::bypass || capacity_ < sector_bytes) {
            if (copies != 1) throw std::invalid_argument("Cannot share uncached GPU reads");
            total.misses += access.bytes();
            if (count_sectors_) total.bypass_bytes += access.bytes();
            supply.read_access(access, [ready = std::move(ready), failed = std::move(failed)]
                               (double at, bool ok, auto) {
                if (ok) ready(at);
                else if (failed) failed(at);
                else throw std::runtime_error("Uncached GPU read failed");
            });
            return;
        }
        if (supply.phased_core()) {
            start_read(access, weight, total, std::move(ready), copies, requester, replicate, std::move(failed), {});
            return;
        }
        if (failed) throw std::invalid_argument("Recoverable L2 fill failure requires the phased GPU core");
        supply.schedule(supply.now() + lookup_ns_,
            [this, access, weight, &total, ready = std::move(ready), failed = std::move(failed),
             copies, requester, replicate](double now) mutable {
                lookup(access, weight, total, std::move(ready), now, copies, requester, replicate, std::move(failed));
            });
    }

    GpuIssueSource issue_source(const GpuAccess& access) {
        if (access.issue_source) return *access.issue_source;
        const auto sms = memory_issue_->config().sms;
        if (access.identity.issuer)
            return {unsigned((access.identity.issuer-1) % sms), access.identity.issuer};
        return {unsigned(next_issue_cohort_++ % sms), 0};
    }

    void issue_read(GpuAccess access, bool weight, GpuCacheStats& total, gpu_replay::Supply::Event ready,
                    unsigned copies, int requester, bool replicate, gpu_replay::Supply::Event failed) {
        const auto& cfg = memory_issue_->config();
        const auto source = issue_source(access);
        if (access.cache == CachePolicy::bypass && copies != 1)
            throw std::invalid_argument("Cannot share uncached GPU reads");
        struct Join {
            unsigned pending = 0;
            bool ok = true;
            gpu_replay::Supply::Event ready, failed;
        };
        auto join = std::make_shared<Join>(Join{0, true, std::move(ready), std::move(failed)});
        const auto enqueue = [&](GpuAccess packet) {
            ++join->pending;
            memory_issue_->enqueue(source, supply.now_fs(),
                [this, join, packet, weight, &total, copies, requester, replicate](GpuMemoryIssue::Completion release) {
                    const auto finish = [join, release = std::move(release)](double at, bool ok) {
                        release();
                        join->ok &= ok;
                        if (--join->pending) return;
                        if (join->ok) join->ready(at);
                        else if (join->failed) join->failed(at);
                        else throw std::runtime_error("GPU issue operand read failed");
                    };
                    read_from_cache(packet, weight, total,
                        [finish](double at) { finish(at, true); }, copies, requester, replicate,
                        [finish](double at) { finish(at, false); });
                });
        };
        const auto limit = cfg.packet_bytes;
        // A compressed cohort has no declared individual producer.
        // Charging all of its fragments to one stream would serialize
        // independent CTAs, so its address range remains a group grant.
        if (!limit || access.bytes() <= limit || !access.issue_source) {
            enqueue(access);
            return;
        }
        // Contiguous runs can be split at sectors. Group strided rows into
        // packets without touching their gaps or changing consumer counts.
        if (access.spans > 1 && access.span_bytes == access.stride) {
            access.span_bytes = access.bytes();
            access.spans = 1;
        }
        for (unsigned row = 0; row < access.spans;) {
            auto packet = access;
            packet.address += row * access.stride;
            if (access.span_bytes <= limit) {
                packet.spans = std::min<Address>(access.spans - row, limit / access.span_bytes);
                row += packet.spans;
                enqueue(packet);
                continue;
            }
            packet.spans = 1;
            ++row;
            for (Address remaining = access.span_bytes; remaining;) {
                packet.span_bytes = std::min(remaining, limit - packet.address % sector_bytes);
                enqueue(packet);
                packet.address += packet.span_bytes;
                remaining -= packet.span_bytes;
            }
        }
    }

public:
    // Tracked cached reads use the same ingress path as ordinary GPU consumers.
    std::uint64_t read_tracked(GpuAccess access, GpuCacheStats& total, Memory::AddressDone done,
                               int requester = -1) {
        if (!supply.phased_core() || !access.valid() || access.cache == CachePolicy::bypass ||
            capacity_ < sector_bytes || !done || (tags_ && !tags_->accepts_requester(requester)))
            throw std::invalid_argument("Tracked receipt requires a valid phased cached access");
        return start_read(access, false, total, {}, 1, requester, true, {}, std::move(done));
    }

    bool cancel_read(std::uint64_t id) {
        const auto found = tracked_.find(id);
        if (found == tracked_.end() || found->second->stop) return false;
        auto read = found->second;
        read->stop = RequestStatus::cancelled;
        unlink_waiter(*read);
        // A published fragment may already be using its promised return path.
        // Those completions drain. Readers still attached to a fill detach below.
        detach_readers(read);
        finish_read(read, supply.now());
        return true;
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
    using PeerPublications = std::vector<std::pair<Key, std::uint64_t>>;
    struct SliceReturn {
        unsigned slice;
        Address bytes = 0;
        PeerPublications publications;
        Address address = 0;
    };
    using SliceReturns = std::vector<SliceReturn>;
    struct Fill;
    struct Cursor {
        unsigned row = 0;
        Address offset = 0;
    };
    struct CacheRead;
    using ReadPtr = std::shared_ptr<CacheRead>;
    using ReadQueue = std::list<ReadPtr>;

    // One suspended cursor owns two indexes into the same wait. The Slice
    // index orders new descriptor credits. The address index reacts to hits
    // and merge opportunities without waiting for a new descriptor.
    struct DescriptorWait {
        unsigned slice;
        Key key;
        Mask mask;
        ReadQueue::iterator by_slice, by_address;
    };

    struct CacheRead {
        GpuAccess access;
        bool weight;
        GpuCacheStats& stats;
        unsigned copies;
        int requester;
        bool replicate;
        gpu_replay::Supply::Event ready, failed;
        Memory::AddressDone terminal;
        std::uint64_t id;
        Cursor cursor{};
        unsigned returning = 0;
        bool submitted = false;
        bool finished = false;
        std::optional<RequestStatus> stop{};
        Fill* waiting_reader = nullptr;
        std::optional<DescriptorWait> descriptor_wait{};
        std::unordered_set<Fill*> joined{};
    };
    struct Reader {
        gpu_replay::Supply::Event receive;
        gpu_replay::Supply::Event abandoned{};
        CacheRead* owner = nullptr;
    };
    struct Fill {
        ReadSpan span;
        std::vector<Key> sectors;
        std::vector<Reader> consumers;
        SliceReturns returns{};
        int replica_partition = -1;
        int ingress_partition = -1;
        double lookup_ns = 0;
        unsigned home = 0;
        RequestIdentity identity{};
        std::vector<ReadSpan> ranges{};
        std::vector<gpu_replay::Supply::Event> drain_notifications{};
    };
    struct Pending {
        Fill* operation;
        Mask mask;
        Mask allocate = ~Mask{0};
        Mask normal = ~Mask{0};
    };
    struct PeerCopy {
        std::uint64_t id;
        unsigned target;
        Mask mask;
    };
    static constexpr unsigned slice_count = 2 * GpuL2Tags::slices_per_partition;
    struct SlicePort { double free_ns = 0; Address bytes = 0; Time free_fs = 0; };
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
    void visit_access(GpuAccess access, Visit visit, WholePage whole_page, Cursor* position = nullptr) {
        for (unsigned row = position ? position->row : 0; row < access.spans; ++row) {
            const auto row_base = access.address + row * access.stride;
            auto cursor = row_base + (position && row == position->row ? position->offset : 0);
            const auto end = row_base + access.span_bytes;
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
                    const Key key{access.route, cursor - offset};
                    if constexpr (std::is_same_v<std::invoke_result_t<Visit, Key, Mask>, bool>) {
                        if (!visit(key, bits(offset, length))) {
                            *position = {row, cursor - row_base};
                            return;
                        }
                    } else {
                        visit(key, bits(offset, length));
                    }
                    cursor += length;
                }
            }
        }
        if (position) *position = {access.spans, 0};
    }

    void trace_residency(const char* event, Key key, Mask mask, int requester = -1) {
        if (!residency_observer_ || !mask) return;
        residency_observer_(event, key.route, key.base, mask,
            tags_->request_partition(key.base, requester), tags_->slice(key.base, requester),
            tags_->set(key.base, requester));
    }

    bool victim_needs_writeback(Key key, int requester = -1, bool peer_only = false) {
        if (!slice_timing_.writeback_slots) return false;
        return tags_->needs_writeback(key.route, key.base, requester,
            [this](Route route, Address address, Mask lost) {
                const auto* sector = find_sector({route, address});
                return sector && (sector->dirty & lost);
            }, peer_only);
    }

    struct WritebackBatch { unsigned sectors = 0; };

    template<typename Action>
    bool mutate_with_writeback(bool needs_slot, Action action) {
        if (!needs_slot) {
            action();
            return true;
        }
        if (writeback_slots_used_ >= slice_timing_.writeback_slots ||
            (!draining_writeback_waiters_ && !writeback_waiters_.empty())) return false;
        if (current_writeback_) throw std::logic_error("Nested GPU L2 writeback mutation");
        current_writeback_ = std::make_shared<WritebackBatch>();
        peak_writeback_slots_ = std::max(peak_writeback_slots_, ++writeback_slots_used_);
        action();
        if (!current_writeback_->sectors) --writeback_slots_used_;
        current_writeback_.reset();
        return true;
    }

    void wake_writeback_waiters() {
        if (wake_writeback_pending_ || writeback_waiters_.empty()) return;
        wake_writeback_pending_ = true;
        supply.schedule_fs(supply.now_fs(), EventPhase::arbitrate, [this] {
            wake_writeback_pending_ = false;
            draining_writeback_waiters_ = true;
            while (!writeback_waiters_.empty()) {
                if (!writeback_waiters_.front()()) break;
                writeback_waiters_.pop_front();
            }
            draining_writeback_waiters_ = false;
        });
    }

    void submit_mutation(std::function<bool()> attempt, bool allow_clean_fill = false) {
        if ((allow_clean_fill || writeback_waiters_.empty()) && attempt()) return;
        ++blocked_writeback_mutations_;
        writeback_waiters_.push_back(std::move(attempt));
    }

    void store_sector(Key key, Mask mask) {
        auto& sector = entry(key);
        if (tags_) tags_->discard(key.route, key.base, mask);
        cancel_peer_copies(key, mask);
        for (auto& pending : sector.pending) pending.mask &= ~mask;
        fill(key, sector, mask, {});
        if (!sector.dirty) ++dirty_sectors_;
        sector.dirty |= mask;
        trace_residency("sector_dirty", key, mask);
    }

    void store(Address address, Address bytes) {
        GpuAccess access{Route::hbm, address, bytes};
        if (!access.valid()) throw std::invalid_argument("Invalid GPU L2 store span");
        stored_bytes_ += bytes;
        visit_access(access, [this](Key key, Mask mask) { store_sector(key, mask); },
                     [](Address) { return false; });
    }

    void submit_store(GpuAccess access, gpu_replay::Supply::Done done) {
        if (!access.valid()) throw std::invalid_argument("Invalid GPU L2 store span");
        submit_mutation([this, access, done = std::move(done), cursor = Cursor{}]() mutable {
            visit_access(access, [this](Key key, Mask mask) {
                return mutate_with_writeback(victim_needs_writeback(key), [this, key, mask] {
                    store_sector(key, mask);
                    stored_bytes_ += __builtin_popcount(mask);
                });
            }, [](Address) { return false; }, &cursor);
            if (cursor.row != access.spans) return false;
            supply.schedule(supply.now(), [done](double at) { done(at, true); });
            return true;
        });
    }

    void write_dirty(Key key, Sector& sector, Mask lost) {
        if (!(sector.dirty & lost)) return;
        trace_residency("sector_writeback", key, sector.dirty);
        if (slice_timing_.writeback_slots) {
            if (!current_writeback_) throw std::logic_error("Dirty GPU L2 eviction needs reserved writeback");
            auto batch = current_writeback_;
            ++batch->sectors;
            supply.write_l2_sector(key.base, [this, batch](Time, bool) {
                if (--batch->sectors) return;
                --writeback_slots_used_;
                wake_writeback_waiters();
            });
        } else supply.write_l2_sector(key.base);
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

    static Fill& append_fragment(std::deque<Fill>& fragments, Route route, Address address, Address bytes,
                                 bool page_bounded = false, unsigned home = 0) {
        if (!fragments.empty() && fragments.back().span.address + fragments.back().span.bytes == address &&
            fragments.back().home == home && fragments.back().ranges.empty() && ((!page_bounded && route == Route::hbm) || address % page_bytes)) {
            fragments.back().span.bytes += bytes;
        } else {
            fragments.push_back({{address, bytes}, {}, {}});
            fragments.back().home = home;
        }
        return fragments.back();
    }

    static bool extends_fill(const std::deque<Fill>* fragments, Key key, Mask missing, unsigned home) {
        if (!fragments || fragments->empty()) return false;
        const auto first = unsigned(__builtin_ctz(missing));
        const auto shifted = missing >> first;
        const auto& last = fragments->back();
        const auto address = key.base + first;
        return (shifted & (shifted + 1)) == 0 && last.ranges.empty() &&
               last.span.address + last.span.bytes == address && last.home == home && address % page_bytes;
    }

    template<typename Account>
    static void add_fragments(std::deque<Fill>& fragments, Key key, Sector& sector, Mask missing,
                              int requester, double now, CachePolicy policy, bool phased, unsigned home,
                              Account account) {
        const auto shift = missing >> __builtin_ctz(missing);
        if (phased && (shift & (shift + 1)) != 0) {
            fragments.push_back({{key.base, sector_bytes}, {key}, {}});
            auto& fill = fragments.back();
            fill.home = home;
            fill.ingress_partition = requester;
            fill.lookup_ns = now;
            const auto allocate = policy == CachePolicy::lookup_only ? Mask{0} : missing;
            sector.pending.push_back({&fill, missing, allocate, policy == CachePolicy::cached ? missing : Mask{0}});
            account(fill.returns, key.base, requester, missing);
            while (missing) {
                const unsigned begin = __builtin_ctz(missing);
                const unsigned length = __builtin_ctz(~(missing >> begin));
                fill.ranges.push_back({begin, length});
                missing &= ~bits(begin, length);
            }
            return;
        }
        while (missing) {
            const unsigned begin = __builtin_ctz(missing);
            const Mask remaining = missing >> begin;
            const auto length = remaining == ~Mask{0} ? sector_bytes : __builtin_ctz(~remaining);
            const auto address = key.base + begin;
            auto& fill = append_fragment(fragments, key.route, address, length, phased, home);
            fill.ingress_partition = requester;
            fill.lookup_ns = now;
            const Mask mask = bits(begin, length);
            account(fill.returns, key.base, phased ? requester : -1, mask);
            if (sector.pending.empty() || sector.pending.back().operation != &fill) {
                sector.pending.push_back({&fill, 0, 0, 0});
                fill.sectors.push_back(key);
            }
            auto& pending = sector.pending.back();
            pending.mask |= mask;
            if (policy != CachePolicy::lookup_only) pending.allocate |= mask;
            if (policy == CachePolicy::cached) pending.normal |= mask;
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
            if (sector.valid & ~mask) {
                cancel_peer_copies(key, mask);
                sector.valid &= ~mask;
            } else {
                evict(key, sector);
                ++evicted_sectors_;
                if (sector.pending.empty()) erase(key);
            }
        };
    }

    void queue_peer_copy(Key key, unsigned target, Mask mask, PeerPublications& publications) {
        auto& active = peer_copies_[key];
        for (const auto& copy : active) {
            if (copy.target == target) mask &= ~copy.mask;
        }
        if (!mask) return;
        const auto id = next_peer_copy_++;
        active.push_back({id, target, mask});
        publications.emplace_back(key, id);
    }

    void cancel_peer_copies(Key key, Mask mask) {
        if (peer_copies_.empty()) return;
        const auto it = peer_copies_.find(key);
        if (it == peer_copies_.end()) return;
        auto& active = it->second;
        for (auto& copy : active) copy.mask &= ~mask;
        active.erase(std::remove_if(active.begin(), active.end(), [](const PeerCopy& copy) { return !copy.mask; }),
                     active.end());
        if (active.empty()) peer_copies_.erase(it);
    }

    void publish_peer_copies(const PeerPublications& publications) {
        for (const auto& [key, id] : publications) {
            const auto it = peer_copies_.find(key);
            if (it == peer_copies_.end()) continue;
            auto& active = it->second;
            const auto piece = std::find_if(active.begin(), active.end(), [id](const PeerCopy& copy) {
                return copy.id == id;
            });
            if (piece == active.end()) continue;
            const auto copy = *piece;
            active.erase(piece);
            if (active.empty()) peer_copies_.erase(it);
            // The peer read has completed. A speculative replica can skip installation if its victim cannot retire.
            mutate_with_writeback(victim_needs_writeback(key, static_cast<int>(copy.target), true), [&] {
                tags_->publish_peer_hit(key.route, key.base, copy.mask, copy.target, tag_eviction());
            });
        }
    }

    void return_slices(double now, SliceReturns returns, gpu_replay::Supply::Event ready,
                       Route route = Route::hbm) {
        if (supply.phased_core() && !returns.empty()) {
            auto left = std::make_shared<std::size_t>(returns.size());
            const auto consume = [left, ready](double at) { if (--*left == 0) ready(at); };
            const auto sample = GpuReplaySupply::ticks(now);
            for (auto& response : returns) {
                auto& port = slice_returns_[response.slice];
                const auto start = std::max(port.free_fs, sample);
                slice_return_wait_ns_ += static_cast<double>(start - sample) / fs_per_ns;
                if (response.address < (128ULL << 10)) {
                    supply.emit({sample, "probe_slice_enqueued", route, response.address, response.bytes, 0});
                    supply.emit({start, "probe_slice_service", route, response.address, response.bytes, 0});
                }
                port.bytes += response.bytes;
                port.free_fs = add_time(start, GpuReplaySupply::ticks(response.bytes * (slice_count / bytes_per_ns_)));
                supply.schedule_fs(port.free_fs, EventPhase::publish,
                    [this, response = std::move(response), consume, route] {
                        publish_peer_copies(response.publications);
                        if (response.address < (128ULL << 10))
                            supply.emit({supply.now_fs(), "probe_slice_complete", route, response.address, response.bytes, 0});
                        supply.return_l2(route, response.address, response.bytes, consume);
                    });
            }
            return;
        }
        double finish = now;
        for (auto& response : returns) {
            auto& port = slice_returns_[response.slice];
            const auto start = std::max(port.free_ns, now);
            slice_return_wait_ns_ += start - now;
            port.bytes += response.bytes;
            port.free_ns = start + response.bytes * (slice_count / bytes_per_ns_);
            finish = std::max(finish, port.free_ns);
            if (!response.publications.empty()) {
                supply.schedule(port.free_ns, [this, publications = std::move(response.publications)](double) {
                    publish_peer_copies(publications);
                });
            }
        }
        supply.schedule(finish, std::move(ready));
    }

    void return_shared(double now, double remote_ready, Address bytes, const gpu_replay::Supply::Event& ready,
                       Route route, Address address) {
        const auto after_slice = [this, route, address, bytes, ready](double at) {
            if (supply.phased_core()) supply.return_l2(route, address, bytes, ready);
            else ready(at);
        };
        if (remote_ready <= now) {
            supply.schedule(service(now, bytes), after_slice);
            return;
        }
        // 数据到达本分区时才占用 L2 返回端口，避免抢占更早就绪的读取。
        supply.schedule(remote_ready, [this, bytes, after_slice](double at) {
            supply.schedule(service(at, bytes), after_slice);
        });
    }

    bool can_merge(Key key, int requester, const Fill& fill, double now) const {
        return !slice_timing_.cross_slice_merge_ns || key.route != Route::hbm ||
               now - fill.lookup_ns <= *slice_timing_.cross_slice_merge_ns ||
               tags_->slice(key.base, requester) == tags_->slice(key.base, fill.ingress_partition);
    }

    std::uint64_t start_read(GpuAccess access, bool weight, GpuCacheStats& stats, gpu_replay::Supply::Event ready,
                             unsigned copies, int requester, bool replicate, gpu_replay::Supply::Event failed,
                             Memory::AddressDone terminal) {
        const auto id = terminal ? ++next_read_id_ : 0;
        auto read = std::make_shared<CacheRead>(CacheRead{access, weight, stats, copies, requester, replicate,
            std::move(ready), std::move(failed), std::move(terminal), id});
        if (id) tracked_.emplace(id, read);
        if (access.address < (128ULL << 10))
            supply.emit({supply.now_fs(), "probe_lookup_ingress", access.route, access.address, access.bytes(), id});
        supply.schedule(supply.now() + lookup_ns_, [this, read](double) {
            const auto& access = read->access;
            if (access.address < (128ULL << 10))
                supply.emit({supply.now_fs(), "probe_lookup_ready", access.route, access.address, access.bytes(), read->id});
            resume_read(read);
        });
        return id;
    }

    void resume_read(const ReadPtr& read, std::optional<unsigned> descriptor_grant = {}) {
        if (read->finished || read->stop) return;
        lookup(read->access, read->weight, read->stats, {}, supply.now(), read->copies, read->requester,
               read->replicate, {}, read, descriptor_grant);
    }

    void finish_read(const ReadPtr& read, double at) {
        if (read->finished || read->returning || (!read->submitted && !read->stop)) return;
        read->finished = true;
        if (read->id) tracked_.erase(read->id);
        const auto status = read->stop.value_or(RequestStatus::completed);
        if (read->terminal) read->terminal(supply.now_fs(), status);
        else if (status == RequestStatus::completed) read->ready(at);
        else if (read->failed) read->failed(at);
        else throw std::runtime_error("L2 fill service failed");
    }

    void finish_batch(const ReadPtr& read, double at, bool ok) {
        if (!ok && !read->stop) {
            read->stop = RequestStatus::failed;
            unlink_waiter(*read);
        }
        --read->returning;
        finish_read(read, at);
    }

    void schedule_read(const ReadPtr& read) {
        supply.schedule_fs(supply.now_fs(), EventPhase::arbitrate, [this, read] { resume_read(read); });
    }

    void wake_readers(Fill& fill, bool retired) {
        const auto found = reader_wait_.find(&fill);
        if (found == reader_wait_.end()) return;
        auto& waiting = found->second;
        const auto available = retired ? waiting.size() : slice_timing_.readers_per_fill - fill.consumers.size();
        for (std::size_t n = 0; n < available && !waiting.empty(); ++n) {
            auto read = std::move(waiting.front());
            waiting.pop_front();
            read->waiting_reader = nullptr;
            schedule_read(read);
        }
        if (waiting.empty()) reader_wait_.erase(found);
    }

    void enqueue_descriptor_wait(const ReadPtr& read, unsigned slice, Key key, Mask mask) {
        auto& by_slice = descriptor_wait_[slice];
        auto& by_address = descriptor_address_wait_[key];
        by_slice.push_back(read);
        by_address.push_back(read);
        read->descriptor_wait = DescriptorWait{slice, key, mask, std::prev(by_slice.end()), std::prev(by_address.end())};
    }

    void unlink_descriptor_wait(CacheRead& read) {
        const auto wait = *read.descriptor_wait;
        auto by_address = descriptor_address_wait_.find(wait.key);
        by_address->second.erase(wait.by_address);
        if (by_address->second.empty()) descriptor_address_wait_.erase(by_address);
        descriptor_wait_[wait.slice].erase(wait.by_slice);
        read.descriptor_wait.reset();
    }

    void publish_descriptor_address(Key key, Mask available) {
        if (!available || descriptor_address_wait_.empty()) return;
        const auto found = descriptor_address_wait_.find(key);
        if (found == descriptor_address_wait_.end()) return;
        std::vector<ReadPtr> ready;
        for (const auto& read : found->second)
            if (read->descriptor_wait->mask & available) ready.push_back(read);
        for (const auto& read : ready) {
            unlink_descriptor_wait(*read);
            ++descriptor_address_wakes_;
            schedule_read(read);
        }
    }

    void release_descriptor(unsigned slice) {
        --descriptors_live_[slice];
        if (descriptor_pump_[slice] || descriptor_wait_[slice].empty()) return;
        descriptor_pump_[slice] = true;
        supply.schedule_fs(supply.now_fs(), EventPhase::arbitrate, [this, slice] {
            auto& waiting = descriptor_wait_[slice];
            while (!waiting.empty() && descriptors_live_[slice] < slice_timing_.descriptors_per_slice) {
                auto read = waiting.front();
                unlink_descriptor_wait(*read);
                ++descriptor_credit_wakes_;
                resume_read(read, slice);
            }
            descriptor_pump_[slice] = false;
        });
    }

    void unlink_waiter(CacheRead& read) {
        if (read.waiting_reader) {
            const auto found = reader_wait_.find(read.waiting_reader);
            auto& waiting = found->second;
            const auto same = [&read](const ReadPtr& queued) { return queued.get() == &read; };
            waiting.erase(std::remove_if(waiting.begin(), waiting.end(), same), waiting.end());
            if (waiting.empty()) reader_wait_.erase(found);
            read.waiting_reader = nullptr;
        }
        if (read.descriptor_wait) unlink_descriptor_wait(read);
    }

    void detach_readers(const ReadPtr& read) {
        auto joined = std::move(read->joined);
        for (auto* fill : joined) {
            std::vector<gpu_replay::Supply::Event> detached;
            const bool was_full = fill->consumers.size() == slice_timing_.readers_per_fill;
            auto& readers = fill->consumers;
            const auto keep = [&](Reader& reader) {
                if (reader.owner != read.get()) return false;
                detached.push_back(std::move(reader.abandoned));
                return true;
            };
            readers.erase(std::remove_if(readers.begin(), readers.end(), keep), readers.end());
            if (was_full && readers.size() < slice_timing_.readers_per_fill) {
                --full_reader_lists_;
                wake_readers(*fill, false);
            }
            if (readers.empty() && !detached.empty()) {
                auto& start = fill_wait_[fill->home];
                auto it = std::find_if(start.begin(), start.end(), [fill](const auto& queue) { return queue.fill == fill; });
                if (it == start.end()) {
                    // An issued fill uses its reserved destination until completion.
                    auto& drained = fill->drain_notifications;
                    drained.insert(drained.end(), std::make_move_iterator(detached.begin()), std::make_move_iterator(detached.end()));
                    continue;
                }
                const auto home = fill->home;
                complete(*fill, {}, false);
                wake_readers(*fill, true);
                start.erase(it);
                release_descriptor(home);
            }
            for (const auto& notify : detached) notify(supply.now());
        }
    }

    void add_reader(Fill& fill, gpu_replay::Supply::Event ready, const gpu_replay::Supply::Event& abandoned,
                    const ReadPtr& read) {
        auto* owner = read.get();
        fill.consumers.push_back({std::move(ready), abandoned, owner});
        if (!read) return;
        if (read->id) read->joined.insert(&fill);
        const auto readers = unsigned(fill.consumers.size());
        peak_fill_readers_ = std::max(peak_fill_readers_, readers);
        if (readers == slice_timing_.readers_per_fill) ++full_reader_lists_;
    }

    void lookup(GpuAccess access, bool weight, GpuCacheStats& total,
                gpu_replay::Supply::Event ready, double now, unsigned copies, int requester, bool replicate,
                gpu_replay::Supply::Event failed, const ReadPtr& read = {}, std::optional<unsigned> descriptor_grant = {}) {
        std::shared_ptr<std::deque<Fill>> fragments;
        std::unordered_map<Fill*, SliceReturns> dependencies;
        const bool sliced = slice_timing_.independent_return;
        const bool phased = supply.phased_core();
        const auto route = access.route;
        bool needs_remote = false;
        SliceReturns local_returns, remote_returns;
        PeerPublications peer_publications;
        const auto account_return = [&](SliceReturns& returns, Address address, int provider, Mask mask)
            -> SliceReturn* {
            if (!sliced || !mask) return nullptr;
            const auto slice = tags_->slice(address, provider);
            const auto bytes = static_cast<Address>(__builtin_popcount(mask)) * copies;
            auto found = std::find_if(returns.begin(), returns.end(), [slice](const auto& item) {
                return item.slice == slice;
            });
            if (found == returns.end()) {
                returns.push_back({slice, bytes, {}, address});
                return &returns.back();
            }
            found->bytes += bytes;
            return &*found;
        };
        Address processed = 0;
        Cursor legacy_position{};
        visit_access(access, [&](Key key, Mask wanted) {
            const auto home = sliced ? tags_->slice(key.base, -1) : 0;
            const bool descriptor_blocked = read && (descriptors_live_[home] == slice_timing_.descriptors_per_slice ||
                (!descriptor_wait_[home].empty() && descriptor_grant != home));
            if (read && (full_reader_lists_ || descriptor_blocked)) {
                Mask needed = wanted;
                if (auto* sector = find_sector(key)) {
                    needed &= ~sector->valid;
                    for (const auto& pending : sector->pending) {
                        if (!(needed & pending.mask) || !can_merge(key, requester, *pending.operation, now)) continue;
                        const auto* fill = pending.operation;
                        if (fill->consumers.size() == slice_timing_.readers_per_fill && !dependencies.count(pending.operation)) {
                            ++reader_retries_;
                            read->waiting_reader = pending.operation;
                            reader_wait_[pending.operation].push_back(read);
                            return false;
                        }
                        needed &= ~pending.mask;
                    }
                }
                if (needed && descriptor_blocked && !extends_fill(fragments.get(), key, needed, home)) {
                    ++descriptor_retries_;
                    enqueue_descriptor_wait(read, home, key, needed);
                    return false;
                }
            }
            processed += __builtin_popcount(wanted);
            auto& sector = entry(key);
            const Mask hit = wanted & sector.valid;
            trace_residency("sector_lookup_miss", key, wanted & ~hit, requester);
            if (count_sectors_) {
                total.request_sectors += copies;
                if (hit == wanted) total.ready_hit_sectors += copies;
                if (wanted & ~hit) {
                    total.lookup_miss_sectors += copies;
                    ++total.unique_lookup_miss_sectors;
                    total.batch_duplicate_miss_sectors += copies - 1;
                }
            }
            if (hit) {
                const auto bytes = static_cast<Address>(__builtin_popcount(hit)) * copies;
                total.hit += bytes;
                if (weight) total.weight_hit += bytes;
                if (tags_) {
                    const auto local = tags_->request_partition(key.base, requester);
                    const auto remote = tags_->peer_hit_mask(key.route, key.base, hit, requester);
                    if (remote) {
                        needs_remote = true;
                        if (count_sectors_) total.remote_hit_sectors += copies;
                        auto* response = account_return(remote_returns, key.base, int(1 - local), remote);
                        // Reads may still use the peer while the destination copy is in flight.
                        if (replicate && tags_->copies_peer_hits())
                            queue_peer_copy(key, local, remote, response ? response->publications : peer_publications);
                    }
                    account_return(local_returns, key.base, int(local), hit & ~remote);
                } else lru.splice(lru.begin(), lru, sector.position);
                wanted &= ~hit;
            }
            // Both ingress partitions can still use an early in-flight
            // fill. A late join is an optional sensitivity, for HBM reads.
            bool late_join = false;
            const bool missing_after_lookup = wanted != 0;
            for (auto& pending : sector.pending) {
                const Mask joined = wanted & pending.mask;
                if (!joined) continue;
                if (!can_merge(key, requester, *pending.operation, now)) {
                    late_join = true;
                    continue;
                }
                trace_residency("sector_join", key, joined, requester);
                total.merged += static_cast<Address>(__builtin_popcount(joined)) * copies;
                account_return(dependencies[pending.operation], key.base, phased ? requester : -1, joined);
                if (access.cache != CachePolicy::lookup_only) pending.allocate |= joined;
                if (access.cache == CachePolicy::cached) pending.normal |= joined;
                wanted &= ~joined;
            }
            if (!wanted) {
                if (count_sectors_ && missing_after_lookup) ++total.in_flight_join_sectors;
                return true;
            }
            if (late_join) ++late_cross_slice_refills_;
            if (!fragments) fragments = std::make_shared<std::deque<Fill>>();
            const auto bytes = static_cast<Address>(__builtin_popcount(wanted));
            total.misses += bytes;
            total.merged += bytes * (copies - 1);
            if (count_sectors_ && key.route == Route::hbm) ++total.new_hbm_sectors;
            const auto previous = fragments->size();
            trace_residency("sector_new_fill", key, wanted, requester);
            add_fragments(*fragments, key, sector, wanted, requester, now, access.cache, phased, home, account_return);
            if (read) {
                if (fragments->size() != previous) {
                    fragments->back().identity = access.identity;
                    peak_descriptors_ = std::max(peak_descriptors_, ++descriptors_live_[home]);
                    if (descriptor_grant == home) descriptor_grant.reset();
                }
                publish_descriptor_address(key, wanted);
            }
            return true;
        }, [&](Address base) {
            if (phased || access.cache != CachePolicy::cached) return false;
            constexpr auto sectors = page_bytes / sector_bytes;
            if (auto found = blocks.find(base); found != blocks.end()) {
                auto& block = found->second;
                if (block.first) return false;
                if (block.pending) {
                    total.merged += page_bytes * copies;
                    if (count_sectors_) {
                        total.lookup_miss_sectors += sectors * copies;
                        total.unique_lookup_miss_sectors += sectors;
                        total.in_flight_join_sectors += sectors;
                        total.batch_duplicate_miss_sectors += sectors * (copies - 1);
                    }
                    dependencies.try_emplace(block.pending);
                } else {
                    total.hit += page_bytes * copies;
                    if (count_sectors_) total.ready_hit_sectors += sectors * copies;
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
                    total.unique_lookup_miss_sectors += sectors;
                    total.batch_duplicate_miss_sectors += sectors * (copies - 1);
                    total.new_hbm_sectors += sectors;
                }
            }
            if (count_sectors_) total.request_sectors += sectors * copies;
            return true;
        }, read ? &read->cursor : &legacy_position);

        if (read) {
            read->submitted = read->cursor.row == access.spans;
            if (!processed) {
                finish_read(read, now);
                return;
            }
            ++read->returning;
            ready = [this, read](double at) { finish_batch(read, at, true); };
        }
        const auto bytes = (read ? processed : access.bytes()) * copies;
        const auto remote_ready = now + (needs_remote ? remote_hit_ns_ : 0);
        if (!sliced) {
            ready = [this, bytes, remote_ready, route, address = access.address,
                     publications = std::move(peer_publications), ready = std::move(ready)](double at) {
                return_shared(at, remote_ready, bytes, [this, publications, ready](double delivered) {
                    publish_peer_copies(publications);
                    ready(delivered);
                }, route, address);
            };
        }
        if (dependencies.empty() && !fragments && remote_returns.empty()) {
            if (sliced) return_slices(now, std::move(local_returns), std::move(ready), route);
            else ready(now);
            return;
        }
        struct ReturnCount { std::size_t remaining; bool failed = false; };
        auto count = std::make_shared<ReturnCount>(ReturnCount{
            dependencies.size() + (fragments ? fragments->size() : 0) + !local_returns.empty() + !remote_returns.empty()});
        const auto consume = [count, read, this, ready = std::move(ready)](double at) {
            if (--count->remaining == 0) {
                if (read && count->failed) finish_batch(read, at, false);
                else ready(at);
            }
        };
        const gpu_replay::Supply::Event abandoned = read ? gpu_replay::Supply::Event([count, consume, read, this](double at) {
            count->failed = true;
            if (!read->stop) {
                read->stop = RequestStatus::failed;
                unlink_waiter(*read);
            }
            consume(at);
        }) : std::move(failed);
        if (!local_returns.empty()) return_slices(now, std::move(local_returns), consume, route);
        if (!remote_returns.empty()) {
            supply.schedule(remote_ready, [this, returns = std::move(remote_returns), consume, route](double at) mutable {
                return_slices(at, std::move(returns), consume, route);
            });
        }
        // Each return port serves only the bytes made ready by this fill.
        const auto deliver = [this, sliced, consume, route](SliceReturns returns) -> gpu_replay::Supply::Event {
            if (!sliced) return consume;
            return [this, returns = std::move(returns), consume, route](double at) mutable {
                return_slices(at, std::move(returns), consume, route);
            };
        };
        for (auto& [dependency, returns] : dependencies)
            add_reader(*dependency, deliver(std::move(returns)), abandoned, read);
        if (!fragments) return;
        std::vector<ReadSpan> ranges;
        ranges.reserve(fragments->size());
        for (auto& fragment : *fragments) {
            fragment.replica_partition = replicate && access.cache != CachePolicy::lookup_only ? requester : -1;
            ranges.push_back(fragment.span);
            add_reader(fragment, deliver(std::move(fragment.returns)), abandoned, read);
        }
        if (phased) {
            for (auto& fill : *fragments) {
                if (fill.span.address < (128ULL << 10))
                    supply.emit({supply.now_fs(),"probe_fill_enqueue",route,fill.span.address,fill.span.bytes,0});
                fill_wait_[fill.home].push_back({fragments, &fill});
                admit_fills(fill.home);
            }
            return;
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
                for (const auto& consumer : fragment->consumers) consumer.receive(static_cast<double>(at) / fs_per_ns);
            });
    }

    struct QueuedFill {
        std::shared_ptr<std::deque<Fill>> storage;
        Fill* fill;
    };

    void admit_fills(unsigned slice) {
        auto& queue = fill_wait_[slice];
        while (fills_live_[slice] < slice_timing_.fills_per_slice && !queue.empty()) {
            auto next = std::move(queue.front());
            queue.pop_front();
            peak_fills_ = std::max(peak_fills_, ++fills_live_[slice]);
            const auto route = next.fill->sectors.front().route;
            const auto span = next.fill->span;
            auto ranges = std::move(next.fill->ranges);
            const auto identity = next.fill->identity;
            if (span.address < (128ULL << 10))
                supply.emit({supply.now_fs(),"probe_fill_admit",route,span.address,span.bytes,0});
            supply.read_fill(route, span, [this, next = std::move(next), slice](ReadSpan, Time, bool ok, auto replica) {
                if (!slice_timing_.writeback_slots) {
                    const bool has_consumer = fill_has_consumer(*next.fill);
                    complete(*next.fill, replica, ok && has_consumer);
                    finish_admitted_fill(*next.fill, slice, ok);
                    return;
                }
                submit_mutation([this, next = std::move(next), slice, ok, cursor = std::size_t{}]() mutable {
                    auto& fill = *next.fill;
                    const bool publish = ok && fill_has_consumer(fill);
                    while (cursor < fill.sectors.size()) {
                        const auto key = fill.sectors[cursor];
                        if (key.block) throw std::logic_error("Finite writeback requires sector allocations");
                        const bool allocate = publish && fill_allocates(key, fill);
                        const bool needs_slot = allocate && victim_needs_writeback(key, fill.replica_partition);
                        if (!mutate_with_writeback(needs_slot, [&] { complete_sector(key, fill, {}, publish); }))
                            return false;
                        ++cursor;
                    }
                    finish_admitted_fill(fill, slice, ok);
                    return true;
                }, true);
            }, std::move(ranges), identity);
        }
    }

    bool fill_has_consumer(const Fill& fill) const {
        return std::any_of(fill.consumers.begin(), fill.consumers.end(),
                           [](const Reader& reader) { return !reader.owner || !reader.owner->stop; });
    }

    bool fill_allocates(Key key, const Fill& operation) {
        const auto* sector = find_sector(key);
        if (!sector) return false;
        return std::any_of(sector->pending.begin(), sector->pending.end(), [&](const Pending& p) {
            return p.operation == &operation && (p.mask & p.allocate);
        });
    }

    void finish_admitted_fill(Fill& fill, unsigned slice, bool ok) {
        if (fill.consumers.size() == slice_timing_.readers_per_fill) --full_reader_lists_;
        wake_readers(fill, true);
        release_descriptor(slice);
        --fills_live_[slice];
        admit_fills(slice);
        const auto now = supply.now();
        for (const auto& reader : fill.consumers)
            if (reader.owner && reader.owner->id) reader.owner->joined.erase(&fill);
        for (const auto& reader : fill.consumers) {
            if (ok && (!reader.owner || !reader.owner->stop)) reader.receive(now);
            else reader.abandoned(now);
        }
        for (const auto& notify : fill.drain_notifications) notify(now);
    }

    void complete(Fill& operation, std::optional<ReplicaLocation> replica, bool ok = true) {
        const auto route = operation.sectors.front().route;
        if (supply.phased_core()) replica.reset();
        else if (route == Route::staged && replica) {
            const auto visible = supply.ready_replica(Route::staged, replica->source_page);
            if (!visible || visible->target_page != replica->target_page || visible->generation != replica->generation)
                replica.reset();
        }
        for (const auto key : operation.sectors) {
            if (!key.block) {
                complete_sector(key, operation, replica, ok);
            } else if (auto found = blocks.find(key.base); found != blocks.end()) {
                if (found->second.pending == &operation) publish_block(key.base, found->second);
            } else if (local_pages.find(key.base) != local_pages.end()) {
                for (Address offset = 0; offset < page_bytes; offset += sector_bytes)
                    complete_sector({Route::hbm, key.base + offset}, operation, {});
            }
        }
    }

    void complete_sector(Key key, Fill& operation, std::optional<ReplicaLocation> replica, bool ok = true) {
        auto* found = find_sector(key);
        if (!found) return;
        auto& sector = *found;
        auto pending = std::find_if(sector.pending.begin(), sector.pending.end(),
                                    [&](const Pending& p) { return p.operation == &operation; });
        if (pending == sector.pending.end()) return;
        const auto mask = pending->mask & pending->allocate;
        const auto normal = mask & pending->normal;
        sector.pending.erase(pending);
        if (ok && (key.route != Route::staged || replica || supply.phased_core())) {
            fill(key, sector, mask & ~normal, replica, operation.replica_partition, true);
            fill(key, sector, normal, replica, operation.replica_partition);
        }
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
        cancel_peer_copies(key, sector.valid);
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
        cancel_peer_copies(key, mask);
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

    void fill(Key key, Sector& sector, Mask mask, std::optional<ReplicaLocation> replica, int requester = -1,
              bool streaming = false) {
        if (!mask) return;
        if (tags_) tags_->fill(key.route, key.base, mask, requester, tag_eviction(), streaming);
        if (!sector.valid) {
            if (!tags_) {
                make_room(sector_bytes);
                sector.position = lru.insert(streaming ? lru.end() : lru.begin(), key);
            }
            occupancy += sector_bytes;
            if (replica) {
                sector.generation = replica->generation;
                by_replica[replica->generation].insert(key);
            }
        } else if (!tags_ && !streaming) lru.splice(lru.begin(), lru, sector.position);
        const auto added = mask & ~sector.valid;
        sector.valid |= mask;
        publish_descriptor_address(key, added);
    }

    Address capacity_;
    GpuL2Tags::Observer residency_observer_;
    double lookup_ns_, bytes_per_ns_, remote_hit_ns_;
    std::unique_ptr<GpuMemoryIssue> memory_issue_;
    std::deque<std::function<bool()>> writeback_waiters_;
    std::shared_ptr<WritebackBatch> current_writeback_;
    unsigned writeback_slots_used_ = 0;
    unsigned peak_writeback_slots_ = 0;
    std::uint64_t blocked_writeback_mutations_ = 0;
    bool wake_writeback_pending_ = false;
    bool draining_writeback_waiters_ = false;

    bool issue_enabled_ = true;
    std::uint64_t next_issue_cohort_ = 0;
    GpuReplaySupply& supply;
    bool compact_local_;
    bool count_sectors_;
    GpuL2SliceTiming slice_timing_;
    std::optional<GpuL2Tags> tags_;
    std::array<SlicePort, slice_count> slice_returns_{};
    std::array<unsigned, slice_count> fills_live_{};
    std::array<std::deque<QueuedFill>, slice_count> fill_wait_{};
    unsigned peak_fills_ = 0, peak_fill_readers_ = 0;
    unsigned peak_descriptors_ = 0;
    std::size_t full_reader_lists_ = 0;
    Address reader_retries_ = 0, descriptor_retries_ = 0;
    Address descriptor_credit_wakes_ = 0, descriptor_address_wakes_ = 0;
    std::array<unsigned, slice_count> descriptors_live_{};
    std::array<bool, slice_count> descriptor_pump_{};
    std::array<ReadQueue, slice_count> descriptor_wait_{};
    std::unordered_map<Key, ReadQueue, KeyHash> descriptor_address_wait_;
    std::unordered_map<Fill*, std::deque<ReadPtr>> reader_wait_;
    std::unordered_map<std::uint64_t, ReadPtr> tracked_;
    std::uint64_t next_read_id_ = 0;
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
    std::unordered_map<Key, std::vector<PeerCopy>, KeyHash> peer_copies_;
    std::uint64_t next_peer_copy_ = 0;
    Recency lru{&storage_};
    Address occupancy = 0;
    double free = 0;
};

}  // namespace hbf_hybrid
