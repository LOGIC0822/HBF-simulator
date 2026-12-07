#include "memory.hpp"
#include "hbm_topology.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <iterator>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace hbf_hybrid {
namespace {

Time add_time(Time first, Time second) {
    if (second >= no_deadline - first) {
        throw std::overflow_error("Hybrid event exceeds the simulated time range");
    }
    return first + second;
}

Time transfer_time(Address bytes, double rate) {
    if (rate == 0) return 0;
    const long double fs = std::ceil(static_cast<long double>(bytes) * fs_per_ns / rate);
    if (fs >= no_deadline) throw std::overflow_error("Hybrid transfer duration is too large");
    return static_cast<Time>(fs);
}

void require_range(Address address, Address bytes, Address limit) {
    if (bytes == 0 || address >= limit || bytes > limit - address) {
        throw std::invalid_argument("Hybrid access is outside its configured address range");
    }
}

struct Event {
    Time time;
    std::uint64_t sequence;
    // 事件出队时移动回调。堆的比较键只包含时刻和顺序号。
    mutable std::function<void()> action;

    bool operator>(const Event& other) const {
        return std::tie(time, sequence) > std::tie(other.time, other.sequence);
    }
};

struct Transfer {
    Route route;
    Address address;
    Address bytes;
    std::function<void()> done;
    std::function<bool()> background;
    std::optional<ReplicaLocation> replica;
    bool rx_forward = false;
};

struct Port {
    PortTiming timing;
    const char* service_start;
    const char* service_end;
    std::deque<Transfer> queue;
    bool busy = false;
    std::uint32_t in_flight = 0;
    std::function<void()> wake{};
    unsigned trace_id = 0;
};

using Direction = HbmDirection;

struct ChannelTransfer {
    std::uint64_t order;
    Transfer transfer;
};

struct HbmChannel {
    Port port;
    std::array<std::deque<ChannelTransfer>, 2> queues;
    std::optional<Direction> last_direction{};
    Time last_wire_end = 0;
    bool turn_wakeup = false;
};

bool valid_port(PortTiming timing, bool allow_zero_rate) {
    return std::isfinite(timing.bytes_per_ns) && timing.bytes_per_ns >= 0 &&
           (allow_zero_rate || timing.bytes_per_ns > 0) && timing.propagation < no_deadline;
}

struct Part {
    Route route;
    Address address;
    Address bytes;
    using Done = std::function<void(Time, bool, std::optional<ReplicaLocation>)>;
    Done done;
    bool prepare_only = false;
    bool speculative = false;
    // Zero keeps single-page and unaligned requests independent.
    std::uint64_t read_group = 0;

    Address page() const { return address - address % page_bytes; }
};

enum class PageState { reserved, filling, ready };
enum class ColdRead { first, deferred, collected, done };

struct Replica {
    ReplicaLocation location;
    PageState state = PageState::reserved;
    std::size_t readers = 0;
    std::uint64_t last_use = 0;
    bool required = false;
    bool prefetched = false;
    std::vector<Part> waiting;
};

// 副本按页查找。回收次序由独立的 LRU 集合维护。
using Replicas = std::unordered_map<Address, Replica>;
using EvictablePages = std::set<std::pair<std::uint64_t, Address>>;

struct ReplicaSlots {
    Address base = 0;
    Address next = 0;
    std::vector<Address> recycled;

    Address acquire(Address limit) {
        if (!recycled.empty()) {
            const auto address = recycled.back();
            recycled.pop_back();
            return address;
        }
        if (next >= limit) throw std::logic_error("No free Hybrid replica slot");
        return base + next++ * page_bytes;
    }

    void release(Address address) { recycled.push_back(address); }
};

using WaitKey = std::tuple<bool, std::uint64_t, Address>;

struct WaitingPage {
    std::uint64_t order;
    bool preparation_only;
    bool shared;
    std::vector<Part> parts;

    WaitKey key(Address page) const { return {preparation_only, order, page}; }
};

struct PendingPages {
    std::unordered_map<Address, WaitingPage> pages;
    std::size_t demand_pages = 0;
    // 按是否可附着到在途源页分开，方便在设备满额时直接选出可合并的请求。
    std::array<std::set<WaitKey>, 2> by_order;
};

struct Flight {
    std::uint64_t id;
    std::vector<Route> targets;
    std::uint64_t read_group;
    bool accepted = false;
    bool grouped = false;
};

struct Source {
    Address valid_end;
    Address allocation_end;
};

struct Writeback {
    Address source;
    Address tx_slot = 0;
    Memory::Done done;
};

struct AcceptedRequest {
    Address page;
    bool write;
};

}  // namespace

class Memory::Impl {
public:
    Impl(Config config, ReadDevice* device, Observer observer)
        : config_(config), device_(device), observer_(std::move(observer)),
          hbm_{config.hbm, "hbm_bus_start", "hbm_bus_end", {}},
          sram_{config.sram, "sram_port_start", "sram_port_end", {}},
          gpu_{config.gpu_return, "gpu_return_start", "gpu_return_end", {}},
          rx_{config.rx.value_or(config.sram), "rx_port_start", "rx_port_end", {}},
          hbf_return_{config.hbf_return.value_or(PortTiming{}), "hbf_return_start", "hbf_return_end", {}} {
        const auto local_reserved = config.hbm_local_reserved.value_or(config.hbm_local_bytes);
        const auto hbm_tx_bytes = config.tx_in_hbm ? config.tx_capacity : 0;
        const auto sram_tx_bytes = config.tx_in_hbm ? 0 : config.tx_capacity;
        if (!valid_port(config.hbm, false) || !valid_port(config.sram, false) ||
            !valid_port(config.gpu_return, true) || !valid_port(rx_.timing, false) ||
            !valid_port(hbf_return_.timing, true) ||
            local_reserved > config.hbm_capacity || local_reserved > config.hbm_local_bytes ||
            hbm_tx_bytes > config.hbm_capacity - local_reserved ||
            config.lhb_capacity > config.sram_capacity ||
            config.rx_capacity > config.sram_capacity - config.lhb_capacity ||
            sram_tx_bytes > config.sram_capacity - config.lhb_capacity - config.rx_capacity ||
            config.tx_capacity % page_bytes || (config.tx_capacity && !device) ||
            (device && !config.device_credits) || config.hbf_read_max_bytes < page_bytes ||
            config.hbf_read_max_bytes > hbf_default_read_bytes || config.hbf_read_max_bytes % page_bytes) {
            throw std::invalid_argument("Invalid Hybrid memory configuration");
        }
        if (const auto channels = config.hbm_channels) {
            if (!channels->groups || channels->groups > 40 || channels->stripe_bytes < 32 ||
                channels->stripe_bytes > page_bytes || page_bytes % channels->stripe_bytes)
                throw std::invalid_argument("HBM channel groups require a sector-aligned stripe dividing a page");
            auto timing = config.hbm;
            timing.bytes_per_ns /= channels->groups;
            hbm_channels_.resize(channels->groups);
            for (unsigned i = 0; i < hbm_channels_.size(); ++i) {
                auto& channel = hbm_channels_[i];
                channel.port = Port{timing, "hbm_group_start", "hbm_group_end", {}};
                channel.port.trace_id = i;
                channel.port.wake = [this, i] { start_channel(hbm_channels_[i]); };
            }
        }
        if (config.hbm_topology) {
            if (config.hbm_channels) throw std::invalid_argument("Select one HBM controller model");
            topology_.emplace(*config.hbm_topology, config.hbm, now_, counters_,
                [this](Time at, std::function<void()> work) { schedule(at, std::move(work)); }, observer_);
        }
        tx_slots_.base = config.lhb_capacity + config.rx_capacity;
        const auto staged_pages = page_limit(Route::staged);
        if (staged_pages || config.hbm_replica_base || hbm_tx_bytes) {
            const auto end = config.hbm_local_bytes;
            constexpr auto max_address = std::numeric_limits<Address>::max();
            const auto padding = (page_bytes - end % page_bytes) % page_bytes;
            if (padding > max_address - end) throw std::invalid_argument("HBM replica window overflows");
            const auto aligned_end = end + padding;
            if (hbm_tx_bytes > max_address - aligned_end) throw std::invalid_argument("HBM TX window overflows");
            if (hbm_tx_bytes) tx_slots_.base = aligned_end;
            const auto replica_start = aligned_end + hbm_tx_bytes;
            const auto base = config.hbm_replica_base.value_or(replica_start);
            if (base % page_bytes || base < replica_start || staged_pages > (max_address - base) / page_bytes)
                throw std::invalid_argument("Invalid HBM replica address window");
            hbm_slots_.base = base;
        }
    }

    void schedule(Time at, std::function<void()> action) {
        if (at < now_ || at == no_deadline || !action) {
            throw std::invalid_argument("Invalid Hybrid event");
        }
        events_.push({at, sequence_++, std::move(action)});
    }

    void run(Time deadline) {
        if (deadline < now_) throw std::invalid_argument("Hybrid time cannot move backwards");
        while (advance_one(deadline)) {}
        if (deadline != no_deadline) {
            now_ = deadline;
        } else if (!flights_.empty() || !returning_.empty() || !writebacks_.empty() ||
                   pending_pages() || !accepted_.empty()) {
            throw std::logic_error("Hybrid requests remain with no future event to release resources");
        }
    }

    void run_until(const std::function<bool()>& completed) {
        while (!completed()) {
            if (!advance_one(no_deadline)) throw std::logic_error("No event can finish the Hybrid consumer");
        }
    }

    void register_source(Address base, Address valid_bytes) {
        if (!device_ || base % page_bytes != 0) {
            throw std::invalid_argument("Immutable Hybrid source needs a device and a page-aligned base");
        }
        const auto capacity = device_->capacity() / page_bytes * page_bytes;
        require_range(base, valid_bytes, capacity);
        const auto valid_end = base + valid_bytes;
        const auto last_page = (valid_end - 1) / page_bytes;
        const auto allocation_end = (last_page + 1) * page_bytes;
        const auto next = sources_.lower_bound(base);
        const auto writer = writebacks_.lower_bound(base);
        if ((next != sources_.end() && allocation_end > next->first) ||
            (next != sources_.begin() && base < std::prev(next)->second.allocation_end)) {
            throw std::invalid_argument("Immutable Hybrid source allocations overlap");
        }
        if (writer != writebacks_.end() && writer->first < allocation_end) {
            throw std::invalid_argument("Immutable Hybrid source overlaps a pending writeback");
        }
        sources_.emplace_hint(next, base, Source{valid_end, allocation_end});
    }

    void read(Route route, Address address, Address bytes, Done done) {
        if (!done) throw std::invalid_argument("Hybrid read needs a completion callback");
        read_ranges(route, {{address, bytes}}, [done = std::move(done)](Time at, bool ok, auto) { done(at, ok); });
    }

    void read_ranges(Route route, std::vector<ReadSpan> ranges, ReadDone done, ReadFragment fragment = {}) {
        if (ranges.empty() || (!done && !fragment))
            throw std::invalid_argument("Hybrid read needs ranges and a callback");
        for (const auto& span : ranges) {
            if (route == Route::hbm) require_range(span.address, span.bytes, config_.hbm_local_bytes);
            else require_source(route, span.address, span.bytes);
        }
        ++counters_.read_batches;
        counters_.read_input_spans += ranges.size();
        if (route == Route::hbm && ranges.size() == 1) {
            const auto [address, bytes] = ranges.front();
            ++counters_.read_segments;
            read_hbm(address, bytes, [address, bytes, done = std::move(done), fragment = std::move(fragment)]
                     (Time at, bool ok) {
                if (fragment) fragment({address, bytes}, at, ok, {});
                if (done) done(at, ok, {});
            });
            return;
        }
        // 先核验所有范围。合并不跨 HBF 源对象边界，后续照常按页准入。
        std::sort(ranges.begin(), ranges.end(), [](auto a, auto b) { return a.address < b.address; });
        std::size_t merged = 0;
        for (const auto range : ranges) {
            if (merged) {
                auto& last = ranges[merged-1];
                if (range.address <= last.address + last.bytes &&
                    (route == Route::hbm || sources_.upper_bound(range.address) == sources_.upper_bound(last.address))) {
                    last.bytes = std::max(last.address + last.bytes, range.address + range.bytes) - last.address;
                    continue;
                }
            }
            ranges[merged++] = range;
        }
        ranges.resize(merged);
        struct Join {
            Address remaining = 0;
            bool ok = true;
            ReadDone done;
            ReadFragment fragment;
            std::vector<ReplicaLocation> locations;
        };
        auto join = std::make_shared<Join>();
        join->done = std::move(done);
        join->fragment = std::move(fragment);
        // 一个跨页批次有一个完成回调。每个页片段保留所需字节和实际服务的副本。
        const auto finish = [join](ReadSpan span, Time time, bool ok, std::optional<ReplicaLocation> location) {
            if (join->fragment) join->fragment(span, time, ok, location);
            if (!join->done) return;
            join->ok &= ok;
            if (location) join->locations.push_back(*location);
            if (--join->remaining == 0) join->done(time, join->ok, std::move(join->locations));
        };
        for (auto [address, bytes] : ranges) {
            if (route == Route::hbm) {
                ++join->remaining;
                ++counters_.read_segments;
                read_hbm(address, bytes, [finish, address, bytes](Time at, bool ok) {
                    finish({address, bytes}, at, ok, {});
                });
                continue;
            }
            const auto group = read_group(address, bytes);
            while (bytes) {
                const Address size = std::min(bytes, page_bytes - address % page_bytes);
                ++join->remaining;
                ++counters_.read_segments;
                admit_or_wait({route, address, size, [finish, address, size](Time at, bool ok, auto replica) {
                    finish({address, size}, at, ok, replica);
                }, false, false, group});
                address += size;
                bytes -= size;
            }
        }
        if (route != Route::hbm) pump();
    }

    void prepare_staged(Address page, Done ready) {
        prepare_staged_pages(page, page_bytes, std::move(ready));
    }

    void prepare_staged_pages(Address base, Address bytes, Done ready) {
        prepare_pages(Route::staged, base, bytes, std::move(ready), false);
    }

    void prefetch_pages(Route route, Address base, Address bytes, Done ready) {
        prepare_pages(route, base, bytes, std::move(ready), true);
    }

    void prepare_pages(Route route, Address base, Address bytes, Done ready, bool speculative) {
        if (route == Route::hbm || !ready || base % page_bytes || !bytes || bytes % page_bytes)
            throw std::invalid_argument("Invalid remote page preparation");
        require_source(route, base, bytes-page_bytes+1);
        struct Join { Address pending; bool ok; Done ready; };
        const auto join = std::make_shared<Join>(Join{bytes/page_bytes, true, std::move(ready)});
        const auto group = read_group(base, bytes);
        for (Address offset = 0; offset < bytes; offset += page_bytes) {
            const auto page = base + offset;
            if (speculative) ++counters_.prefetch_issued;
            trace(speculative ? "prefetch_issued" : "staged_prepare_submit", route, page, page_bytes);
            admit_or_wait({route, page, page_bytes, [join](Time at, bool ok, auto) {
                join->ok &= ok;
                if (--join->pending == 0) join->ready(at, join->ok);
            }, true, speculative, group});
        }
        pump();
    }

    void discard_pages(Route route, Address base, Address bytes) {
        if (route == Route::hbm || base % page_bytes || !bytes || bytes % page_bytes)
            throw std::invalid_argument("Invalid scratch replica range");
        require_source(route, base, bytes-page_bytes+1);
        auto& pool = replicas(route);
        for (Address offset = 0; offset < bytes; offset += page_bytes) {
            const auto page = base + offset;
            const auto it = pool.find(page);
            if (it == pool.end()) continue;
            const auto& replica = it->second;
            if (replica.state != PageState::ready || replica.readers)
                throw std::logic_error("Scratch replica still in use");
            evictable(route).erase({replica.last_use, page});
            slots(route).release(replica.location.target_page);
            if (replica_evicted_) replica_evicted_(replica.location);
            pool.erase(it);
        }
        pump();
    }

    Prefetch try_prefetch(Route route, Address page, Done ready) {
        if (route == Route::hbm || !ready || page % page_bytes != 0)
            throw std::invalid_argument("Invalid Hybrid prefetch page");
        require_source(route, page, 1);
        const auto& pool = replicas(route);
        if (pool.count(page)) return Prefetch::present;
        // 保留至少一页目标空间、一个设备信用，staged 还保留一个 RX 页供必需读。
        if (pending(route).demand_pages || pending(route).pages.count(page) ||
            device_busy_ || flights_.size() + 1 >= config_.device_credits ||
            pool.size() + 1 >= page_limit(route) ||
            (route == Route::staged && config_.rx_capacity - rx_used_ < 2 * page_bytes)) {
            return Prefetch::blocked;
        }
        Part part{route, page, page_bytes, [ready = std::move(ready)](Time at, bool ok, auto) { ready(at, ok); },
                  true, true};
        if (!admit(part)) return Prefetch::blocked;
        ++counters_.prefetch_issued;
        trace("prefetch_issued", route, page, page_bytes);
        pump();
        return Prefetch::issued;
    }

    void write_local(Address address, Address bytes, Done done) {
        require_range(address, bytes, config_.hbm_local_bytes);
        if (!done) throw std::invalid_argument("Hybrid write needs a completion callback");
        counters_.hbm_local_write += bytes;
        enqueue_hbm(Direction::write, Route::hbm, address, bytes, [this, done = std::move(done)] {
            done(now_, true);
        });
    }

    void write_l2_sector(Address address) {
        require_range(address, l2_sector_bytes, config_.hbm_local_bytes);
        if (address % l2_sector_bytes) throw std::invalid_argument("Unaligned GPU L2 writeback");
        ++dirty_writes_[address].pending;
        counters_.hbm_l2_writeback_submitted_bytes += l2_sector_bytes;
        auto& peak = counters_.peak_hbm_l2_writeback_in_flight_bytes;
        peak = std::max(peak, counters_.hbm_l2_writeback_submitted_bytes - counters_.hbm_l2_writeback_completed_bytes);
        write_local(address, l2_sector_bytes, [this, address](Time at, bool ok) {
            if (!ok) throw std::runtime_error("GPU L2 writeback failed");
            counters_.hbm_l2_writeback_completed_bytes += l2_sector_bytes;
            auto write = dirty_writes_.find(address);
            if (--write->second.pending) return;
            auto waiters = std::move(write->second.waiters);
            dirty_writes_.erase(write);
            for (auto& waiter : waiters) schedule(at, std::move(waiter));
        });
    }

    void writeback_page(Address source, Address target, Done done) {
        if (!config_.tx_capacity || !done || source % page_bytes || target % page_bytes) {
            throw std::invalid_argument("Hybrid writeback needs TX space, aligned pages and a callback");
        }
        require_range(source, page_bytes, config_.hbm_local_bytes);
        require_range(target, page_bytes, device_->capacity());
        const auto next = sources_.upper_bound(target);
        if (next != sources_.begin() && target < std::prev(next)->second.allocation_end) {
            throw std::invalid_argument("Hybrid writeback cannot overwrite an immutable HBF source");
        }
        if (!writebacks_.emplace(target, Writeback{source, 0, std::move(done)}).second) {
            throw std::invalid_argument("Hybrid writeback target already has a pending write");
        }
        waiting_tx_.push_back(target);
        start_writebacks();
    }

    Time now() const { return now_; }
    const Counters& counters() const { return counters_; }
    void set_replica_evicted(ReplicaEvicted callback) { replica_evicted_ = std::move(callback); }
    void set_resource_wakeup(std::function<void()> callback) { resource_wakeup_ = std::move(callback); }

    void set_hbm_gpu_return_rate(double bytes_per_ns) {
        if (device_ || gpu_.busy || gpu_.in_flight || !gpu_.queue.empty() ||
            (config_.hbm_topology && config_.hbm_topology->effective_read_service) ||
            !std::isfinite(bytes_per_ns) || bytes_per_ns < 0)
            throw std::invalid_argument("HBM-only return adjustment requires a drained GPU port");
        gpu_.timing.bytes_per_ns = bytes_per_ns;
    }

    std::optional<ReplicaLocation> ready_replica(Route route, Address source_page) const {
        if (route == Route::hbm || source_page % page_bytes != 0) return {};
        const auto& pool = route == Route::staged ? hbm_pages_ : lhb_pages_;
        const auto entry = pool.find(source_page);
        if (entry == pool.end() || entry->second.state != PageState::ready) return {};
        return entry->second.location;
    }

private:
    void read_hbm(Address address, Address bytes, Done done) {
        if (!dirty_writes_.empty()) {
            auto write = dirty_writes_.lower_bound(address - address % l2_sector_bytes);
            if (write != dirty_writes_.end() && write->first < address + bytes) {
                ++counters_.hbm_l2_writeback_read_deferrals;
                write->second.waiters.push_back([this, address, bytes, done = std::move(done)]() mutable {
                    read_hbm(address, bytes, std::move(done));
                });
                return;
            }
        }
        counters_.hbm_local_read += bytes;
        enqueue_hbm(Direction::read, Route::hbm, address, bytes, [this, address, bytes, done = std::move(done)] {
            return_to_gpu(Route::hbm, address, bytes, done);
        }, {}, {}, true);
    }

    bool advance_one(Time deadline) {
        const auto next = events_.empty() ? no_deadline : events_.top().time;
        // 设备推进受下一外层事件与截止时刻约束。
        if (!accepted_.empty()) collect(std::min(deadline, next));
        if (events_.empty() || events_.top().time > deadline) return false;
        const auto time = events_.top().time;
        auto action = std::move(events_.top().action);
        events_.pop();
        now_ = time;
        action();
        return true;
    }

    void require_source(Route route, Address address, Address bytes) const {
        if (!device_ || page_limit(route) == 0 || (route == Route::staged && config_.rx_capacity < page_bytes)) {
            throw std::invalid_argument("Hybrid route has no device or no page capacity");
        }
        const auto source = sources_.upper_bound(address);
        if (source == sources_.begin()) throw std::invalid_argument("Unknown immutable Hybrid source");
        require_range(address, bytes, std::prev(source)->second.valid_end);
    }

    std::uint64_t read_group(Address address, Address bytes) {
        if (config_.hbf_read_max_bytes == page_bytes || bytes <= page_bytes ||
            address % page_bytes || bytes % page_bytes) return 0;
        return next_read_group_++;
    }

    void trace(const char* name, Route route, Address address, Address bytes, std::uint64_t id = 0,
               std::optional<ReplicaLocation> replica = {}) const {
        if (observer_) observer_({now_, name, route, address, bytes, id, replica});
    }

    void enqueue(Port& port, Route route, Address address, Address bytes, std::function<void()> done,
                 std::function<bool()> background = {}, std::optional<ReplicaLocation> replica = {},
                 bool rx_forward = false) {
        port.queue.push_back({route, address, bytes, std::move(done), std::move(background), replica, rx_forward});
        start(port);
    }

    void enqueue_hbm(Direction direction, Route route, Address address, Address bytes, std::function<void()> done,
                     std::function<bool()> background = {}, std::optional<ReplicaLocation> replica = {},
                     bool gpu_read = false) {
        if (topology_) {
            topology_->enqueue(direction, route, address, bytes, std::move(done), std::move(background), replica, gpu_read);
            return;
        }
        if (hbm_channels_.empty()) {
            enqueue(hbm_, route, address, bytes, std::move(done), std::move(background), replica);
            return;
        }
        const auto stripe = config_.hbm_channels->stripe_bytes;
        const auto groups = hbm_channels_.size();
        std::array<Address, 40> group_bytes{};
        const auto offset = address % stripe;
        auto group = (address / stripe) % groups;
        const Address first = std::min(bytes, stripe - offset);
        group_bytes[group] += first;
        group = (group + 1) % groups;
        const auto remaining = bytes - first;
        const auto each = (remaining / (stripe * groups)) * stripe;
        for (unsigned i = 0; i < groups; ++i) group_bytes[i] += each;
        for (Address tail = remaining % (stripe * groups); tail; group = (group + 1) % groups) {
            const auto part = std::min(tail, stripe);
            group_bytes[group] += part;
            tail -= part;
        }
        auto left = std::make_shared<unsigned>(std::count_if(group_bytes.begin(), group_bytes.end(),
                                                            [](Address count) { return count != 0; }));
        const auto arrived = [left, done = std::move(done)] { if (--*left == 0) done(); };
        const auto order = hbm_arrival_order_++;
        for (unsigned i = 0; i < groups; ++i) {
            if (!group_bytes[i]) continue;
            auto& channel = hbm_channels_[i];
            channel.queues[static_cast<unsigned>(direction)].push_back(
                {order, {route, address, group_bytes[i], arrived, background, replica}});
            start_channel(channel);
        }
    }

    void start_channel(HbmChannel& channel) {
        auto& port = channel.port;
        const auto limit = port.timing.max_in_flight;
        if (port.busy || channel.turn_wakeup || (limit && port.in_flight == limit)) return;
        const auto demand = [](const ChannelTransfer& x) {
            return !x.transfer.background || !x.transfer.background();
        };
        std::optional<unsigned> selected;
        std::deque<ChannelTransfer>::iterator next;
        for (unsigned i = 0; i < channel.queues.size(); ++i) {
            auto& queue = channel.queues[i];
            if (queue.empty()) continue;
            auto request = std::find_if(queue.begin(), queue.end(), demand);
            if (request == queue.end()) request = queue.begin();
            if (!selected || std::make_pair(!demand(*request), request->order) <
                             std::make_pair(!demand(*next), next->order)) {
                selected = i;
                next = request;
            }
        }
        if (!selected) return;
        const auto direction = static_cast<Direction>(*selected);
        if (channel.last_direction && direction != *channel.last_direction) {
            const auto turn = direction == Direction::write ? config_.hbm_channels->read_to_write
                                                            : config_.hbm_channels->write_to_read;
            if (now_ - channel.last_wire_end < turn) {
                channel.turn_wakeup = true;
                schedule(add_time(channel.last_wire_end, turn), [this, &channel] {
                    channel.turn_wakeup = false;
                    start_channel(channel);
                });
                return;
            }
        }
        auto request = std::move(next->transfer);
        channel.queues[*selected].erase(next);
        channel.last_direction = direction;
        channel.last_wire_end = add_time(now_, transfer_time(request.bytes, port.timing.bytes_per_ns));
        port.queue.push_back(std::move(request));
        start(port);
    }

    void start(Port& port) {
        const auto limit = port.timing.max_in_flight;
        if (port.busy || port.queue.empty() || (limit && port.in_flight == limit)) return;
        const auto required = [](const Transfer& x) { return !x.background || !x.background(); };
        auto next = std::find_if(port.queue.begin(), port.queue.end(), required);
        if (next == port.queue.end()) next = port.queue.begin();
        if (&port == &rx_ && config_.hbf_rx_forward_first) {
            const bool demand = required(*next);
            const auto forward = std::find_if(port.queue.begin(), port.queue.end(), [&](const Transfer& transfer) {
                return transfer.rx_forward && required(transfer) == demand;
            });
            if (forward != port.queue.end()) next = forward;
        }
        auto request = std::move(*next);
        port.queue.erase(next);
        port.busy = true;
        const auto finish = add_time(now_, transfer_time(request.bytes, port.timing.bytes_per_ns));
        trace(port.service_start, request.route, request.address, request.bytes, port.trace_id, request.replica);
        auto wire_complete = [this, &port, route = request.route, address = request.address,
                              bytes = request.bytes, replica = request.replica] {
            trace(port.service_end, route, address, bytes, port.trace_id, replica);
            port.busy = false;
            start(port);
            if (port.wake) port.wake();
        };
        if (limit) ++port.in_flight;
        auto arrive = [this, &port, limit, done = std::move(request.done)] {
            if (limit) {
                --port.in_flight;
            }
            done();
            if (limit) {
                start(port);
                if (port.wake) port.wake();
            }
        };
        // 无传播延时时，串行端口释放与接收方就绪在同一事件内按原顺序处理。
        ++counters_.port_transfers;
        ++counters_.port_events;
        if (!port.timing.propagation) {
            schedule(finish, [wire = std::move(wire_complete), arrive = std::move(arrive)] {
                wire();
                arrive();
            });
        } else {
            ++counters_.port_events;
            schedule(finish, std::move(wire_complete));
            schedule(add_time(finish, port.timing.propagation), std::move(arrive));
        }
    }

    void return_to_gpu(Route route, Address address, Address bytes, Done done,
                       std::optional<ReplicaLocation> replica = {}) {
        counters_.gpu_return += bytes;
        auto ready = [this, route, address, bytes, done = std::move(done), replica] {
            trace("gpu_data_ready", route, address, bytes, 0, replica);
            done(now_, true);
        };
        if (route != Route::direct && config_.hbm_topology && config_.hbm_topology->effective_read_service)
            schedule(now_, std::move(ready));
        else enqueue(gpu_, route, address, bytes, std::move(ready), {}, replica);
    }

    Replicas& replicas(Route route) { return route == Route::staged ? hbm_pages_ : lhb_pages_; }

    EvictablePages& evictable(Route route) {
        return route == Route::staged ? hbm_evictable_ : lhb_evictable_;
    }

    ReplicaSlots& slots(Route route) { return route == Route::staged ? hbm_slots_ : lhb_slots_; }

    Address page_limit(Route route) const {
        const auto capacity = route == Route::staged
                                  ? std::min(config_.max_replica_bytes, config_.hbm_capacity -
                                      config_.hbm_local_reserved.value_or(config_.hbm_local_bytes) -
                                      (config_.tx_in_hbm ? config_.tx_capacity : 0))
                                  : config_.lhb_capacity;
        return capacity / page_bytes;
    }

    bool reserve_replica(Route route, Address page) {
        auto& pool = replicas(route);
        if (pool.size() == page_limit(route)) {
            auto& candidates = evictable(route);
            if (candidates.empty()) return false;
            const auto victim = candidates.begin()->second;
            const auto& entry = pool.at(victim);
            if (entry.prefetched && !entry.required) {
                ++counters_.prefetch_evicted_unused;
                trace("prefetch_evicted_unused", route, victim, page_bytes);
            }
            const auto location = entry.location;
            trace("replica_evicted", route, victim, page_bytes, 0, location);
            slots(route).release(location.target_page);
            pool.erase(victim);
            candidates.erase(candidates.begin());
            if (replica_evicted_) replica_evicted_(location);
            ++(route == Route::staged ? counters_.hbm_evictions : counters_.lhb_evictions);
        }
        const ReplicaLocation location{route, page, slots(route).acquire(page_limit(route)),
                                       next_replica_generation_++};
        pool.emplace(page, Replica{location, PageState::reserved, 0, 0, false, false, {}});
        if (route == Route::staged) {
            rx_used_ += page_bytes;
            counters_.peak_rx_bytes = std::max(counters_.peak_rx_bytes, rx_used_);
            counters_.peak_replica_bytes = std::max(counters_.peak_replica_bytes, pool.size() * page_bytes);
        } else {
            counters_.peak_lhb_bytes = std::max(counters_.peak_lhb_bytes, pool.size() * page_bytes);
        }
        trace("replica_reserved", route, page, page_bytes, 0, location);
        return true;
    }

    void serve_replica(Part part) {
        auto& replica = replicas(part.route).at(part.page());
        if (replica.state != PageState::ready) throw std::logic_error("Read from unpublished Hybrid replica");
        // 副本正在读出时退出回收候选，最后一次读出结束后重新加入。
        if (replica.readers == 0) evictable(part.route).erase({replica.last_use, part.page()});
        ++replica.readers;
        replica.last_use = use_sequence_++;
        const auto location = replica.location;
        if (part.prepare_only) {
            // 回调时保留页引用，调用方可以当场提交读取。
            schedule(now_, [this, part = std::move(part), location] {
                if (!part.speculative) trace("staged_prepare_ready", part.route, part.address, part.bytes, 0, location);
                part.done(now_, true, location);
                release_replica(part.route, part.page());
            });
            return;
        }
        const bool staged = part.route == Route::staged;
        (staged ? counters_.hbm_replica_read : counters_.lhb_read) += part.bytes;
        const auto target = location.target_page + (part.address - location.source_page);
        const auto route = part.route;
        const auto bytes = part.bytes;
        const auto ready = [this, part = std::move(part), location] {
            return_to_gpu(part.route, part.address, part.bytes,
                          [done = part.done, location](Time at, bool ok) { done(at, ok, location); }, location);
            release_replica(part.route, part.page());
        };
        if (staged) enqueue_hbm(Direction::read, route, target, bytes, ready, {}, location);
        else enqueue(sram_, route, target, bytes, ready, {}, location);
    }

    void release_replica(Route route, Address page) {
        auto& pool = replicas(route);
        auto& entry = pool.at(page);
        if (--entry.readers != 0) return;
        evictable(route).emplace(entry.last_use, page);
        // 新的回收候选只能解除已满副本池的阻塞。设备额度和 RX 由完成事件另行释放。
        if (pool.size() == page_limit(route) && !pending(route).pages.empty()) pump();
        wake_resources();
    }

    bool admit(Part& part) {
        const auto page = part.page();
        auto& pool = replicas(part.route);
        const auto existing = pool.find(page);
        if (existing != pool.end()) {
            auto& replica = existing->second;
            if (!part.prepare_only && !replica.required) {
                replica.required = true;
                if (replica.prefetched) {
                    const bool ready = replica.state == PageState::ready;
                    ++(ready ? counters_.prefetch_hit : counters_.prefetch_late);
                    trace(ready ? "prefetch_hit" : "prefetch_late", part.route, page, page_bytes);
                }
            }
            if (existing->second.state == PageState::ready) {
                serve_replica(std::move(part));
            } else {
                ++counters_.page_merges;
                existing->second.waiting.push_back(std::move(part));
            }
            return true;
        }
        const auto flight = flights_.find(page);
        const auto returning = returning_.find(page);
        // 各目标独立预留空间，已有在途页共用一次设备读。
        if ((flight == flights_.end() && returning == returning_.end() &&
             flights_.size() == config_.device_credits) ||
            (part.route == Route::staged && config_.rx_capacity - rx_used_ < page_bytes) ||
            !reserve_replica(part.route, page)) {
            return false;
        }
        auto& entry = pool.at(page);
        entry.required = !part.prepare_only;
        entry.prefetched = part.speculative;
        if (flight != flights_.end()) {
            ++counters_.page_merges;
            flight->second.targets.push_back(part.route);
        } else if (returning != returning_.end()) {
            ++counters_.page_merges;
            returning->second.push_back(part.route);
        } else {
            flights_.emplace(page, Flight{next_request_id_++, {part.route}, part.read_group});
            update_shared_waiters(page);
        }
        entry.waiting.push_back(std::move(part));
        return true;
    }

    void admit_or_wait(Part part) {
        const auto route = part.route;
        const auto page = part.page();
        auto& queue = pending(route);
        auto it = queue.pages.find(page);
        if (it == queue.pages.end()) {
            if (admit(part)) return;
            const bool shared = flights_.count(page) || returning_.count(page);
            it = queue.pages.emplace(page, WaitingPage{next_wait_order_++, part.prepare_only, shared, {}}).first;
            auto& waiter = it->second;
            queue.by_order[shared].insert(waiter.key(page));
            if (!waiter.preparation_only) ++queue.demand_pages;
            counters_.peak_pending_pages = std::max(counters_.peak_pending_pages, pending_pages());
        } else {
            ++counters_.pending_page_merges;
            auto& waiter = it->second;
            if (waiter.preparation_only && !part.prepare_only) {
                auto& index = queue.by_order[waiter.shared];
                index.erase(waiter.key(page));
                waiter.preparation_only = false;
                index.insert(waiter.key(page));
                ++queue.demand_pages;
            }
        }
        ++counters_.capacity_stalls;
        trace("page_wait", route, page, page_bytes);
        it->second.parts.push_back(std::move(part));
    }

    PendingPages& pending(Route route) { return route == Route::staged ? staged_pending_ : direct_pending_; }

    std::size_t pending_pages() const { return staged_pending_.pages.size() + direct_pending_.pages.size(); }

    void update_shared_waiters(Address page) {
        const bool shared = flights_.count(page) || returning_.count(page);
        for (const auto route : {Route::staged, Route::direct}) {
            auto& queue = pending(route);
            const auto entry = queue.pages.find(page);
            if (entry == queue.pages.end() || entry->second.shared == shared) continue;
            auto& waiter = entry->second;
            const auto key = waiter.key(page);
            queue.by_order[waiter.shared].erase(key);
            waiter.shared = shared;
            queue.by_order[shared].insert(key);
        }
    }

    std::optional<std::pair<Route, WaitKey>> next_waiter() {
        const bool has_device_credit = flights_.size() < config_.device_credits;
        std::optional<std::pair<Route, WaitKey>> next;
        for (const auto route : {Route::staged, Route::direct}) {
            auto& queue = pending(route);
            if (queue.pages.empty() ||
                (route == Route::staged && config_.rx_capacity - rx_used_ < page_bytes) ||
                (replicas(route).size() == page_limit(route) && evictable(route).empty())) continue;
            for (const bool shared : {false, true}) {
                if (!shared && !has_device_credit) continue;
                const auto& index = queue.by_order[shared];
                if (!index.empty() && (!next || *index.begin() < next->second))
                    next = {route, *index.begin()};
            }
        }
        return next;
    }

    void pump() {
        // 每次只检查可用资源对应队列的队首，同页等待者一起准入。
        while (const auto next = next_waiter()) {
            const auto route = next->first;
            const auto page = std::get<2>(next->second);
            auto& queue = pending(route);
            auto entry = queue.pages.extract(page);
            auto& waiter = entry.mapped();
            queue.by_order[waiter.shared].erase(next->second);
            if (!waiter.preparation_only) --queue.demand_pages;
            ++counters_.pending_page_admissions;
            for (auto& part : waiter.parts) {
                if (!admit(part)) throw std::logic_error("Ready Hybrid page could not be admitted");
            }
        }
        submit_queued();
    }

    void submit_queued() {
        if (device_busy_ || accepted_.size() >= config_.device_credits) return;
        if (accepted_.size() - accepted_writes_ < flights_.size()) submit_reads();
        if (cold_read_ != ColdRead::deferred) submit_writes();
    }

    void submit_reads() {
        if (cold_read_ == ColdRead::deferred) return;
        std::vector<std::tuple<bool, std::uint64_t, Address>> queued;
        for (const auto& [page, flight] : flights_) {
            if (!flight.accepted) queued.emplace_back(background(flight.targets, page), flight.id, page);
        }
        // 先提交必需读，同级按页的准入顺序。尚未接收时，同页必需读可提升优先级。
        std::sort(queued.begin(), queued.end());
        std::vector<std::uint64_t> ids;
        const auto sdk_pages = device_->max_read_pages();
        if (!sdk_pages) throw std::logic_error("Device does not accept a complete read page");
        const auto max_pages = std::min<std::size_t>(sdk_pages, config_.hbf_read_max_bytes/page_bytes);
        std::size_t priming_pages = 0;
        constexpr std::size_t stripe_pages = 16;
        if (cold_read_ != ColdRead::done) {
            // A short first response helps only when the host already has a cold burst ready.
            // Wait until the end of the current tick to see simultaneous host submissions.
            const bool can_prime = config_.rx && config_.hbf_rx_prime && max_pages == 2*stripe_pages &&
                                   config_.device_credits - accepted_.size() >= 2*max_pages;
            const auto full_window = [&](std::size_t first) {
                if (first+max_pages > queued.size()) return false;
                const auto [priority, id, base] = queued[first];
                const auto group = flights_.at(base).read_group;
                if (!group || (base/page_bytes) % sdk_pages) return false;
                for (std::size_t offset = 0; offset < max_pages; ++offset) {
                    const auto [candidate_priority, candidate_id, address] = queued[first+offset];
                    const auto& candidate = flights_.at(address);
                    if (candidate_priority != priority || address != base+offset*page_bytes ||
                        candidate.read_group != group || candidate.targets.size() != 1 ||
                        candidate.targets.front() != Route::staged) return false;
                }
                return true;
            };
            if (can_prime && full_window(0)) {
                if (cold_read_ == ColdRead::first) {
                    cold_read_ = ColdRead::deferred;
                    schedule(now_, [this] {
                        cold_read_ = ColdRead::collected;
                        submit_queued();
                    });
                    return;
                }
                if (full_window(max_pages)) {
                    const auto first = std::get<2>(queued.front());
                    const auto second = std::get<2>(queued[max_pages]);
                    if (std::get<0>(queued.front()) == std::get<0>(queued[max_pages]) &&
                        second == first+max_pages*page_bytes &&
                        flights_.at(first).read_group != flights_.at(second).read_group &&
                        sources_.upper_bound(first) == sources_.upper_bound(second))
                        priming_pages = 2*max_pages;
                }
            }
            cold_read_ = ColdRead::done;
        }
        for (std::size_t i = 0; i < queued.size() && accepted_.size() < config_.device_credits;) {
            const auto [priority, id, page] = queued[i];
            const auto group = flights_.at(page).read_group;
            const auto until_boundary = sdk_pages - (page/page_bytes) % sdk_pages;
            const auto packet_pages = i < priming_pages ? stripe_pages : max_pages;
            const auto limit = std::min({packet_pages, until_boundary, config_.device_credits - accepted_.size()});
            ids.assign(1, id);
            while (group && ids.size() < limit && i + ids.size() < queued.size()) {
                const auto [next_priority, next_id, next_page] = queued[i + ids.size()];
                if (next_priority != priority || next_page != page + ids.size()*page_bytes ||
                    flights_.at(next_page).read_group != group) break;
                ids.push_back(next_id);
            }
            const auto status = device_->submit_read_pages(ids, page, now_);
            if (wait_for_device(status)) break;
            if (status == Submit::accepted) {
                ++counters_.hbf_sdk_read_requests;
                trace("sdk_read_transaction_accept", flights_.at(page).targets.front(),
                      page, ids.size()*page_bytes, id);
            }
            for (std::size_t p = 0; p < ids.size(); ++p) {
                const auto addr = page + p*page_bytes;
                auto& flight = flights_.at(addr);
                flight.accepted = true;
                if (status != Submit::accepted) {
                    schedule(now_, [this, addr] { finish_device(addr, false); });
                    continue;
                }
                flight.grouped = ids.size() > 1;
                accepted_.emplace(ids[p], AcceptedRequest{addr, false});
                ++counters_.hbf_submitted;
                trace("sdk_accept", flight.targets.front(), addr, page_bytes, ids[p]);
            }
            counters_.peak_device_reads = std::max(counters_.peak_device_reads,
                                                   static_cast<std::uint32_t>(accepted_.size() - accepted_writes_));
            i += ids.size();
        }
    }

    bool wait_for_device(Submit status) {
        if (status != Submit::busy) return false;
        if (accepted_.empty()) {
            const auto retry = device_->retry_at();
            if (!retry) return false;
            schedule(*retry, [this] {
                device_busy_ = false;
                pump();
            });
        }
        ++counters_.sdk_busy;
        device_busy_ = true;
        return true;
    }

    void enqueue_tx(Direction direction, Address slot, std::function<void()> done) {
        if (config_.tx_in_hbm) enqueue_hbm(direction, Route::hbm, slot, page_bytes, std::move(done));
        else enqueue(sram_, Route::hbm, slot, page_bytes, std::move(done));
    }

    void start_writebacks() {
        while (!waiting_tx_.empty() && tx_used_ < config_.tx_capacity) {
            const auto target = waiting_tx_.front();
            waiting_tx_.pop_front();
            auto& write = writebacks_.at(target);
            write.tx_slot = tx_slots_.acquire(config_.tx_capacity / page_bytes);
            tx_used_ += page_bytes;
            counters_.peak_tx_bytes = std::max(counters_.peak_tx_bytes, tx_used_);
            counters_.writeback_hbm_read += page_bytes;
            trace("writeback_hbm_read", Route::hbm, write.source, page_bytes);
            enqueue_hbm(Direction::read, Route::hbm, write.source, page_bytes, [this, target, slot = write.tx_slot] {
                counters_.tx_write += page_bytes;
                trace("tx_write", Route::hbm, slot, page_bytes);
                enqueue_tx(Direction::write, slot, [this, target, slot] {
                    counters_.tx_read += page_bytes;
                    trace("tx_read", Route::hbm, slot, page_bytes);
                    enqueue_tx(Direction::read, slot, [this, target] {
                        ready_tx_.push_back(target);
                        submit_queued();
                    });
                });
            });
        }
    }

    void submit_writes() {
        while (!device_busy_ && !ready_tx_.empty() && accepted_.size() < config_.device_credits) {
            const auto target = ready_tx_.front();
            const auto id = next_request_id_++;
            const auto status = device_->submit_write(id, target, now_);
            if (wait_for_device(status)) break;
            ready_tx_.pop_front();
            if (status != Submit::accepted) {
                schedule(now_, [this, target, id] { finish_writeback(target, id, false); });
                continue;
            }
            accepted_.emplace(id, AcceptedRequest{target, true});
            ++accepted_writes_;
            ++counters_.hbf_write_submitted;
            trace("sdk_write_accept", Route::hbm, target, page_bytes, id);
        }
    }

    void finish_writeback(Address target, std::uint64_t id, bool ok) {
        auto write = writebacks_.extract(target);
        device_busy_ = false;
        if (ok) counters_.hbf_write_bytes += page_bytes;
        else ++counters_.sdk_failures;
        tx_slots_.release(write.mapped().tx_slot);
        tx_used_ -= page_bytes;
        trace(ok ? "sdk_write_ack" : "sdk_write_failure", Route::hbm, target, page_bytes, id);
        start_writebacks();
        pump();
        wake_resources();
        write.mapped().done(now_, ok);
    }

    void collect(Time bound) {
        for (const auto& complete : device_->advance(bound)) {
            if (complete.time < now_ || complete.time > bound) {
                throw std::logic_error("Device completion outside the host event interval");
            }
            const auto accepted = accepted_.extract(complete.id);
            if (accepted.empty()) throw std::logic_error("Completion of unknown Hybrid device request");
            const auto request = accepted.mapped();
            if (request.write) --accepted_writes_;
            schedule(complete.time, [this, request, complete] {
                if (request.write) finish_writeback(request.page, complete.id, complete.ok);
                else finish_device(request.page, complete.ok);
            });
        }
    }

    void finish_device(Address page, bool ok) {
        auto flight = flights_.extract(page);
        if (flight.empty()) throw std::logic_error("Hybrid page completed twice");
        device_busy_ = false;
        auto& completed = flight.mapped();
        trace(ok ? "sdk_complete" : "sdk_failure", completed.targets.front(), page, page_bytes, completed.id);
        if (ok) {
            counters_.hbf_read_bytes += page_bytes;
            if (config_.hbf_return) {
                // 同页合并只占一次外部传输，完成后再分别填充目标副本。
                const auto first = completed.targets.front();
                returning_.emplace(page, std::move(completed.targets));
                enqueue(hbf_return_, first, page, page_bytes, [this, page, grouped = completed.grouped] {
                    auto arrived = returning_.extract(page);
                    update_shared_waiters(page);
                    for (const auto route : arrived.mapped()) fill(route, page, grouped);
                }, [this, page] { return background(returning_.at(page), page); });
            } else {
                update_shared_waiters(page);
                for (const auto route : completed.targets) fill(route, page, completed.grouped);
            }
        } else {
            update_shared_waiters(page);
            ++counters_.sdk_failures;
            for (const auto route : completed.targets) {
                auto failed = replicas(route).extract(page);
                const auto location = failed.mapped().location;
                slots(route).release(location.target_page);
                trace("replica_failed", route, page, page_bytes, 0, location);
                if (failed.mapped().prefetched) ++counters_.prefetch_failed;
                if (route == Route::staged) rx_used_ -= page_bytes;
                for (auto& part : failed.mapped().waiting) {
                    schedule(now_, [this, done = std::move(part.done)] { done(now_, false, {}); });
                }
            }
        }
        pump();
        wake_resources();
    }

    void fill(Route route, Address page, bool grouped) {
        auto& replica = replicas(route).at(page);
        replica.state = PageState::filling;
        const auto location = replica.location;
        const auto background_fill = [this, route, page] { return !replicas(route).at(page).required; };
        if (route == Route::direct) {
            counters_.lhb_write += page_bytes;
            enqueue(sram_, route, location.target_page, page_bytes, [this, route, page] { publish(route, page); },
                    background_fill, location);
            return;
        }
        // staged 先写入中转 SRAM，再读出并填到 HBM 副本。
        counters_.rx_write += page_bytes;
        enqueue(rx_port(), route, page, page_bytes, [this, route, page, grouped, background_fill, location] {
            trace("rx_filled", route, page, page_bytes, 0, location);
            counters_.rx_read += page_bytes;
            enqueue(rx_port(), route, page, page_bytes, [this, route, page, background_fill, location] {
                counters_.hbm_replica_write += page_bytes;
                trace("hbm_replica_write_submit", route, page, page_bytes, 0, location);
                enqueue_hbm(Direction::write, route, location.target_page, page_bytes,
                        [this, route, page] { publish(route, page); },
                        background_fill, location);
            }, background_fill, {}, grouped);
        }, background_fill);
    }

    bool background(const std::vector<Route>& targets, Address page) {
        return std::none_of(targets.begin(), targets.end(),
                            [this, page](Route route) { return replicas(route).at(page).required; });
    }

    Port& rx_port() { return config_.rx ? rx_ : sram_; }

    void publish(Route route, Address page) {
        auto& replica = replicas(route).at(page);
        if (replica.state != PageState::filling) throw std::logic_error("Unexpected Hybrid page publish");
        replica.state = PageState::ready;
        replica.last_use = use_sequence_++;
        evictable(route).emplace(replica.last_use, page);
        trace(route == Route::staged ? "hbm_replica_ready" : "lhb_page_ready", route, page, page_bytes, 0, replica.location);
        if (replica.prefetched) {
            ++counters_.prefetch_ready;
            trace("prefetch_ready", route, page, page_bytes);
        }
        if (route == Route::staged) {
            // HBM 副本可读后才归还中转接收额度。
            rx_used_ -= page_bytes;
            trace("rx_released", route, page, page_bytes);
        }
        auto consumers = std::move(replica.waiting);
        for (auto& part : consumers) serve_replica(std::move(part));
        pump();
        wake_resources();
    }

    void wake_resources() {
        if (!resource_wakeup_ || wakeup_pending_) return;
        wakeup_pending_ = true;
        schedule(now_, [this] {
            wakeup_pending_ = false;
            auto callback = resource_wakeup_;
            if (callback) callback();
        });
    }

    Config config_;
    ReadDevice* device_;
    Observer observer_;
    ReplicaEvicted replica_evicted_;
    std::function<void()> resource_wakeup_;
    bool wakeup_pending_ = false;
    Counters counters_;
    Time now_ = 0;
    std::uint64_t sequence_ = 0;
    std::uint64_t use_sequence_ = 0;
    std::uint64_t next_request_id_ = 1;
    std::uint64_t next_read_group_ = 1;
    ColdRead cold_read_ = ColdRead::first;
    std::uint64_t next_replica_generation_ = 1;
    std::uint64_t next_wait_order_ = 0;
    Address rx_used_ = 0;
    Address tx_used_ = 0;
    std::size_t accepted_writes_ = 0;
    bool device_busy_ = false;
    // 本地 HBM 与副本共用 HBM 端口，LHB 与中转区共用 SRAM 端口。
    struct DirtyWrite {
        unsigned pending = 0;
        std::vector<std::function<void()>> waiters;
    };
    std::map<Address, DirtyWrite> dirty_writes_;
    Port hbm_, sram_, gpu_, rx_, hbf_return_;
    std::uint64_t hbm_arrival_order_ = 0;
    std::vector<HbmChannel> hbm_channels_;
    std::optional<HbmTopology> topology_;
    Replicas hbm_pages_, lhb_pages_;
    EvictablePages hbm_evictable_, lhb_evictable_;
    ReplicaSlots hbm_slots_, lhb_slots_, tx_slots_;
    std::map<Address, Source> sources_;
    std::map<Address, Flight> flights_;
    std::map<Address, std::vector<Route>> returning_;
    std::map<std::uint64_t, AcceptedRequest> accepted_;
    std::map<Address, Writeback> writebacks_;
    std::deque<Address> waiting_tx_, ready_tx_;
    PendingPages staged_pending_, direct_pending_;
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events_;
};

Memory::Memory(Config config, ReadDevice* device, Observer observer)
    : impl_(std::make_unique<Impl>(config, device, std::move(observer))) {}
Memory::~Memory() = default;

void Memory::register_source(Address base, Address bytes) { impl_->register_source(base, bytes); }
void Memory::read(Route route, Address address, Address bytes, Done done) {
    impl_->read(route, address, bytes, std::move(done));
}
void Memory::read_ranges(Route route, std::vector<ReadSpan> ranges, ReadDone done, ReadFragment fragment) {
    impl_->read_ranges(route, std::move(ranges), std::move(done), std::move(fragment));
}
std::optional<ReplicaLocation> Memory::ready_replica(Route route, Address source_page) const {
    return impl_->ready_replica(route, source_page);
}
void Memory::set_replica_evicted(ReplicaEvicted callback) { impl_->set_replica_evicted(std::move(callback)); }
void Memory::set_resource_wakeup(std::function<void()> callback) { impl_->set_resource_wakeup(std::move(callback)); }
void Memory::set_hbm_gpu_return_rate(double bytes_per_ns) { impl_->set_hbm_gpu_return_rate(bytes_per_ns); }
void Memory::prepare_staged(Address page, Done ready) { impl_->prepare_staged(page, std::move(ready)); }
void Memory::prepare_staged_pages(Address base, Address bytes, Done ready) {
    impl_->prepare_staged_pages(base, bytes, std::move(ready));
}
void Memory::prefetch_pages(Route route, Address base, Address bytes, Done ready) {
    impl_->prefetch_pages(route, base, bytes, std::move(ready));
}
void Memory::discard_pages(Route route, Address base, Address bytes) {
    impl_->discard_pages(route, base, bytes);
}
Prefetch Memory::try_prefetch(Route route, Address page, Done ready) {
    return impl_->try_prefetch(route, page, std::move(ready));
}
void Memory::write_local(Address address, Address bytes, Done done) {
    impl_->write_local(address, bytes, std::move(done));
}

void Memory::write_l2_sector(Address address) { impl_->write_l2_sector(address); }
void Memory::writeback_page(Address hbm_source, Address hbf_target, Done done) {
    impl_->writeback_page(hbm_source, hbf_target, std::move(done));
}
void Memory::schedule(Time at, std::function<void()> action) { impl_->schedule(at, std::move(action)); }
void Memory::run(Time deadline) { impl_->run(deadline); }
void Memory::run_until(const std::function<bool()>& completed) { impl_->run_until(completed); }
Time Memory::now() const { return impl_->now(); }
const Counters& Memory::counters() const { return impl_->counters(); }

}  // namespace hbf_hybrid
