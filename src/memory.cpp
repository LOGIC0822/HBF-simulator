#include "memory.hpp"
#include "hbm_topology.hpp"
#include "credits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <iterator>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace hbf_hybrid {
namespace {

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

struct EventOrder {
    Time time;
    unsigned round;
    EventPhase phase;
};

struct Event {
    EventOrder order;
    std::uint64_t sequence;
    // 事件出队时移动回调。堆的比较键只包含时刻和顺序号。
    mutable std::function<void()> action;

    bool operator>(const Event& other) const {
        return std::tie(order.time, order.round, order.phase, sequence) >
               std::tie(other.order.time, other.order.round, other.order.phase, other.sequence);
    }
};

// Host storage only. These FIFOs grow on demand and impose no device
// capacity. A push may relocate entries. Move any callback out before
// dispatch, and never hold a queue reference across a callback.
template<class T>
class ReplayFifo {
    std::vector<T> data_;
    std::size_t head_=0, size_=0;

    void grow() {
        if (size_>data_.max_size()/2) throw std::length_error("Replay queue overflow");
        std::vector<T> next(size_ ? size_*2 : 16);
        for (std::size_t i=0;i<size_;++i) next[i]=std::move((*this)[i]);
        head_=0;
        data_.swap(next);
    }
public:
    bool empty() const { return !size_; }
    std::size_t size() const { return size_; }
    const T& operator[](std::size_t i) const { return data_[(head_+i)&(data_.size()-1)]; }
    T& operator[](std::size_t i) { return data_[(head_+i)&(data_.size()-1)]; }
    T& front() { return data_[head_]; }
    const T& back() const { return (*this)[size_-1]; }
    void push_back(T item) {
        if (size_==data_.size()) grow();
        (*this)[size_++]=std::move(item);
    }
    // Only used after the payload has been moved out.
    void pop_front() {
        head_=(head_+1)&(data_.size()-1);
        --size_;
    }
};

// Fixed-latency pipelines often enqueue strictly ordered completions. Keep
// monotone runs outside the heap. A late insertion uses the regular heap.
// The lane is just a hint: no rounding of timestamps or change of tie order.
class FutureEvents {
    using Heap = std::priority_queue<Event, std::vector<Event>, std::greater<Event>>;
    Heap heap_;
    // Compare two cached lane winners after a pop. Rebind the head on
    // each push because a ring can grow while its previous head is live.
    std::array<ReplayFifo<Event>,4> lanes_;
    std::array<const Event*,4> heads_{};
    std::array<unsigned,2> best_{0,2};
    unsigned first_=0;

    unsigned earlier(unsigned i,unsigned j) const {
        const auto* a=heads_[i];
        const auto* b=heads_[j];
        return !a || (b && *a>*b) ? j : i;
    }
    void update(unsigned i) {
        heads_[i]=lanes_[i].empty() ? nullptr : &lanes_[i].front();
        const auto pair=i/2;
        best_[pair]=earlier(2*pair,2*pair+1);
        first_=earlier(best_[0],best_[1]);
    }
    bool heap_first() const {
        return !heads_[first_] || (!heap_.empty() && *heads_[first_]>heap_.top());
    }
public:
    bool empty() const { return !heads_[first_] && heap_.empty(); }
    const Event& top() const { return heap_first() ? heap_.top() : *heads_[first_]; }
    void pop() {
        if (heap_first()) return heap_.pop();
        lanes_[first_].pop_front();
        update(first_);
    }
    void push(Event event, Time now, bool batch) {
        if (batch && event.order.phase==EventPhase::publish) {
            // Short wire, slice, GPU receiver and HBM completion latencies.
            const auto lag=event.order.time-now;
            const unsigned i=(lag>=fs_per_ns)+(lag>=8*fs_per_ns)+(lag>=128*fs_per_ns);
            auto& lane=lanes_[i];
            const bool empty=lane.empty();
            if (empty || !(lane.back()>event)) {
                lane.push_back(std::move(event));
                if (empty) update(i);
                else heads_[i]=&lane.front();
                return;
            }
        }
        heap_.push(std::move(event));
    }
};

// Event callbacks carry only two pointers (owner + slot). Slots live in
// the replay instance and are recycled after pickup, before notifications
// can submit more work. Unfinished callbacks remain owned by the calendar.
template<class T>
class PendingPool {
public:
    struct Slot { T data; Slot* next; };
    Slot* put(T item) {
        if (!free_) {
            storage_.push_back({std::move(item),nullptr});
            return &storage_.back();
        }
        auto* slot=free_;
        free_=slot->next;
        slot->next=nullptr;
        slot->data=std::move(item);
        return slot;
    }
    T take(Slot* slot) {
        slot->next=free_;
        free_=slot;
        return std::move(slot->data);
    }
private:
    std::deque<Slot> storage_;
    Slot* free_=nullptr;
};

struct Transfer {
    Route route;
    Address address;
    Address bytes;
    std::function<void()> done;
    std::function<bool()> background;
    std::optional<ReplicaLocation> replica;
    std::optional<FragmentRef> link;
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
    bool wake_scheduled = false;
};

using Direction = HbmDirection;

struct LocalDelivery {
    ReadSpan span;
    CreditPool::Ticket ticket;
    Memory::ReadFragment ready;
};
using LocalSlot = PendingPool<LocalDelivery>::Slot;

struct ChannelTransfer {
    std::uint64_t order;
    // Only handles move on admission, backpressure and selection. Local
    // fills already own the address, credit and callback in pending_local_.
    PendingPool<Transfer>::Slot* full;
    LocalSlot* local = nullptr;
    bool demand() const {
        return local || !full->data.background || !full->data.background();
    }
};

struct HbmChannel {
    Port port;
    std::array<std::deque<ChannelTransfer>, 2> queues;
    std::array<std::deque<ChannelTransfer>, 2> upstream;
    std::optional<Direction> last_direction{};
    Time last_wire_end = 0;
    unsigned contested_grants = 0;
    bool turn_wakeup = false;
    Address width = 0;
    Time duration = 0;
    HbmChannel* next_wire = nullptr;  // Only one active grant per channel.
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
    std::optional<FragmentRef> link{};
    ReadEndpoint endpoint = ReadEndpoint::gpu_receiver;

    Address page() const { return address - address % page_bytes; }
};

enum class PageState { reserved, filling, ready };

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
    bool accepted = false;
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
    CreditPool::Ticket credit;
};

}  // namespace

class Memory::Impl {
public:
    Impl(Config config, ReadDevice* device, Observer observer)
        : config_(config), device_(device), observer_(std::move(observer)),
          receive_credits_(config.address_receive_bytes), fill_credits_(config.address_l2_fill_bytes),
          device_credits_(config.device_credits),
          hbm_{config.hbm, "hbm_bus_start", "hbm_bus_end", {}},
          sram_{config.sram, config.sram_write ? "sram_read_start" : "sram_port_start",
                config.sram_write ? "sram_read_end" : "sram_port_end", {}},
          sram_write_{config.sram_write.value_or(config.sram), "sram_write_start", "sram_write_end", {}},
          gpu_{config.gpu_return, "gpu_return_start", "gpu_return_end", {}},
          rx_{config.rx.value_or(config.sram), "rx_port_start", "rx_port_end", {}},
          hbf_return_{config.hbf_return.value_or(PortTiming{}), "hbf_return_start", "hbf_return_end", {}} {
        const auto local_reserved = config.hbm_local_reserved.value_or(config.hbm_local_bytes);
        const auto hbm_lhb_bytes = config.lhb_in_hbm ? config.lhb_capacity : 0;
        const auto sram_lhb_bytes = config.lhb_in_hbm ? 0 : config.lhb_capacity;
        const auto hbm_tx_bytes = config.tx_in_hbm ? config.tx_capacity : 0;
        const auto sram_tx_bytes = config.tx_in_hbm ? 0 : config.tx_capacity;
        if (!valid_port(config.hbm, false) || !valid_port(config.sram, false) ||
            (config.sram_write && !valid_port(*config.sram_write, false)) ||
            !valid_port(config.gpu_return, true) || !valid_port(rx_.timing, false) ||
            !valid_port(hbf_return_.timing, true) ||
            local_reserved > config.hbm_capacity || local_reserved > config.hbm_local_bytes ||
            hbm_lhb_bytes > config.hbm_capacity - local_reserved || hbm_lhb_bytes % page_bytes ||
            hbm_tx_bytes > config.hbm_capacity - local_reserved - hbm_lhb_bytes ||
            sram_lhb_bytes > config.sram_capacity ||
            config.rx_capacity > config.sram_capacity - sram_lhb_bytes ||
            sram_tx_bytes > config.sram_capacity - sram_lhb_bytes - config.rx_capacity ||
            !config.address_receive_bytes || !config.address_fragment_bytes || !config.address_l2_fill_bytes ||
            config.tx_capacity % page_bytes ||
            (device && !config.device_credits)) {
            throw std::invalid_argument("Invalid Hybrid memory configuration");
        }
        if (const auto channels = config.hbm_channels) {
            if (!channels->groups || channels->groups > 40 || channels->stripe_bytes < 32 ||
                (channels->xor_stripes && (channels->groups & (channels->groups - 1))) ||
                channels->stripe_bytes > page_bytes || page_bytes % channels->stripe_bytes ||
                channels->service_quantum_bytes % 32)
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
                [this](Time at, EventPhase phase, std::function<void()> work) {
                    schedule(at, phase, std::move(work));
                }, observer_ ? Observer([this](const TraceEvent& event) { emit(event); }) : Observer{},
                [this] {
                    if (!accepted_.empty() || device_busy_) return now_;
                    return std::min(advance_limit_, tick_mask_ ? now_ :
                                    next_future_time());
                });
        }
        tx_slots_.base = sram_lhb_bytes + config.rx_capacity;
        const auto staged_pages = page_limit(Route::staged);
        if (staged_pages || config.hbm_replica_base || hbm_lhb_bytes || hbm_tx_bytes) {
            const auto end = config.hbm_local_bytes;
            constexpr auto max_address = std::numeric_limits<Address>::max();
            const auto padding = (page_bytes - end % page_bytes) % page_bytes;
            if (padding > max_address - end) throw std::invalid_argument("HBM replica window overflows");
            const auto aligned_end = end + padding;
            if (hbm_lhb_bytes > max_address - aligned_end) throw std::invalid_argument("HBM LHB window overflows");
            if (hbm_lhb_bytes) lhb_slots_.base = aligned_end;
            const auto tx_start = aligned_end + hbm_lhb_bytes;
            if (hbm_tx_bytes > max_address - tx_start) throw std::invalid_argument("HBM TX window overflows");
            if (hbm_tx_bytes) tx_slots_.base = tx_start;
            const auto replica_start = tx_start + hbm_tx_bytes;
            const auto base = config.hbm_replica_base.value_or(replica_start);
            if (base % page_bytes || base < replica_start || staged_pages > (max_address - base) / page_bytes)
                throw std::invalid_argument("Invalid HBM replica address window");
            hbm_slots_.base = base;
        }
    }

    void schedule(Time at, std::function<void()> action) {
        schedule(at, EventPhase::notify, std::move(action));
    }

    void schedule(Time at, EventPhase phase, std::function<void()> action) {
        if (at < now_ || at == no_deadline || !action) {
            throw std::invalid_argument("Invalid Hybrid event");
        }
        unsigned round = 0;
        if (last_event_ && last_event_->time == at) {
            round = last_event_->round + (phase <= last_event_->phase ||
                                          last_event_->phase == EventPhase::arbitrate);
        }
        if (round >= 10000)
            throw std::logic_error("Hybrid same-tick event rounds did not make progress");
        if (sequence_ == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Hybrid event sequence exhausted");
        ++counters_.scheduled_events;
        Event e{{at,round,phase},sequence_++,std::move(action)};
        // Same-tick arbitration cannot interleave two strictly future
        // publishes. A future insertion, including a GPU return, ends a run.
        if (at>now_) future_stamp_=sequence_;
        if (config_.batch_service && last_event_ && last_event_->time==at) {
            // Only the current and following rounds can be active. Each phase
            // appends in sequence order and competes with the future heap.
            const unsigned lane = 3*(round%2)+static_cast<unsigned>(phase);
            tick_queues_[lane].push_back(std::move(e));
            tick_mask_ |= 1u << lane;
            ++counters_.same_tick_events;
        } else events_.push(std::move(e),now_,config_.batch_service);
    }

    bool schedule_or_join(std::uint64_t& previous,std::function<void()> arbitrate) {
        // A matching token is safe only at the tail of this exact round.
        // A callback already popped from its lane cannot gain new members.
        if (bulk_drain_ && last_event_ && last_event_->phase!=EventPhase::arbitrate) {
            const auto phase=static_cast<unsigned>(EventPhase::arbitrate);
            const auto& lane=tick_queues_[3*(last_event_->round%2)+phase];
            if (previous && !lane.empty() && lane.back().sequence+1==previous &&
                lane.back().order.round==last_event_->round) {
                ++counters_.batched_descriptor_wakes;
                return false;
            }
        }
        schedule(now_,EventPhase::arbitrate,std::move(arbitrate));
        previous=sequence_;
        return true;
    }

    bool enter_idle_arbitration() {
        if (!config_.batch_service || observer_ || !isolated_publish()) return false;
        last_event_->phase=EventPhase::arbitrate;
        return true;
    }

    // 没有已接收事务、等待重试或设备忙信号时，SDK 不会先于本地事件产生回调。
    // 任一回调都可能重新提交 HBF 工作，连续推进前必须再次判断。
    bool local_only() const {
        return !device_ || (config_.speed_idle_sdk && config_.batch_service && !observer_ &&
            accepted_.empty() && !device_busy_ && !retry_scheduled_ &&
            writebacks_.empty() && flights_.empty() && returning_.empty());
    }

    bool quiet_through(Time through) const {
        return config_.batch_service && !observer_ && local_only() && !tick_mask_ &&
               through<=advance_limit_ && next_future_time()>through;
    }

    // Nested waits inside a consumer callback also need their own boundary.
    struct DrainScope {
        bool& flag;
        bool previous;
        explicit DrainScope(bool& mode) : flag(mode), previous(mode) {}
        ~DrainScope() { flag=previous; }
    };

    void run(Time deadline,const std::function<bool()>& retired={}) {
        if (deadline < now_) throw std::invalid_argument("Hybrid time cannot move backwards");
        DrainScope restore(bulk_drain_);
        bulk_drain_=deadline==no_deadline && config_.batch_service && !observer_ && !topology_;
        // 最后一个同刻回调可能刚启动 TX。连续处理完一批回调后也要检查
        // GPU 退役条件，避免误把尚在自主推进的 TX 算进内核间的排空时间。
        const auto gpu_done=[&] {
            return retired && !writebacks_.empty() && !tick_mask_ && next_future_time()>now_ &&
                retired() && dirty_writes_.empty() && flights_.empty() && returning_.empty() &&
                !pending_pages() && address_requests_.empty() && l2_returns_.empty() &&
                fill_queue_.empty() && gpu_deliveries_.empty() && !fill_credits_.used() &&
                !receive_credits_.used() && accepted_.size()==accepted_writes_;
        };
        while (advance_one(deadline)) {
            if (gpu_done()) return;
            // Once all future-queue entries due at now_ have been dispatched,
            // every new same-tick event goes to a phase lane. Drain the lanes
            // in round order without polling the future queue for each action.
            // run_until still checks its caller's predicate after every event.
            if (tick_mask_ && local_only() && next_future_time()>now_) {
                do {
                    const auto i=next_tick_lane();
                    auto& lane=tick_queues_[i];
                    last_event_=lane.front().order;
                    auto action=std::move(lane.front().action);
                    lane.pop_front();
                    if (lane.empty()) tick_mask_ &= ~(1u<<i);
                    action();
                } while (tick_mask_ && local_only());
                if (gpu_done()) return;
            }
        }
        if (deadline != no_deadline) {
            now_ = deadline;
        } else if (!flights_.empty() || !returning_.empty() || !writebacks_.empty() ||
                   pending_pages() || !accepted_.empty() || !address_requests_.empty() || !l2_returns_.empty() ||
                   !fill_queue_.empty() || !gpu_deliveries_.empty() || fill_credits_.used() || receive_credits_.used()) {
            throw std::logic_error("Hybrid requests cannot progress: " + waiting_resources());
        }
    }

    void run_until(const std::function<bool()>& completed) {
        DrainScope restore(bulk_drain_);
        bulk_drain_=false;
        while (!completed()) {
            if (!advance_one(no_deadline))
                throw std::logic_error("No event can finish the Hybrid consumer: " + waiting_resources());
        }
    }

    void release_source_page(Address page) {
        auto it=sources_.upper_bound(page);
        if (page%page_bytes || it==sources_.begin() || page>=std::prev(it)->second.valid_end ||
            flights_.count(page) || returning_.count(page) || writebacks_.count(page))
            throw std::logic_error("Unknown or in-flight KV page");
        --it;
        for (auto route : {Route::direct,Route::staged}) {
            auto& pool=replicas(route);
            auto entry=pool.find(page);
            if (pending(route).pages.count(page) || (entry!=pool.end() &&
                (entry->second.state!=PageState::ready || entry->second.readers ||
                 !entry->second.waiting.empty())))
                throw std::logic_error("Cannot recycle a live Hybrid replica");
        }
        for (auto route : {Route::direct,Route::staged}) {
            auto& pool=replicas(route);
            auto entry=pool.find(page);
            if (entry==pool.end()) continue;
            const auto location=entry->second.location;
            if (!evictable(route).erase({entry->second.last_use,page}))
                throw std::logic_error("Reclaimed replica missing from LRU");
            if (replica_evicted_) replica_evicted_(location);
            slots(route).release(location.target_page);
            pool.erase(entry);
        }
        const auto [base,source]=*it;
        sources_.erase(it);
        if (page>base) sources_.emplace(base,Source{page,page});
        if (page+page_bytes<source.valid_end) sources_.emplace(page+page_bytes,source);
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

    std::uint64_t submit(AddressRequest request, AddressDelivery deliver, AddressDone done) {
        if (!deliver || !done || (request.operation == AccessOperation::write && request.route != Route::hbm))
            throw std::invalid_argument("Invalid Hybrid address request");
        require_range(request.logical_address, request.bytes, std::numeric_limits<Address>::max());
        if (request.route == Route::hbm) {
            require_range(request.backend_address, request.bytes, config_.hbm_local_bytes);
        } else {
            require_source(request.route, request.backend_address, request.bytes);
        }
        if (request.valid_ranges.empty()) request.valid_ranges.push_back({0, request.bytes});
        Address previous_end = 0;
        for (const auto& range : request.valid_ranges) {
            require_range(range.address, range.bytes, request.bytes);
            if (range.address < previous_end)
                throw std::invalid_argument("Hybrid address request has overlapping or unordered valid ranges");
            previous_end = range.address + range.bytes;
        }
        const auto id = new_request_id();
        address_requests_.emplace(id, PendingAddress{std::move(request), std::move(deliver), std::move(done)});
        address_waiters_.push_back(id);
        wake_address_requests();
        return id;
    }

    bool cancel(std::uint64_t id) {
        const auto request = address_requests_.find(id);
        if (request == address_requests_.end() || request->second.stop) return false;
        request->second.stop = RequestStatus::cancelled;
        schedule(now_, EventPhase::notify, [this, id] { finish_address_request(id); });
        wake_address_requests();
        return true;
    }

    bool queue_fill(Route route, ReadSpan span, ReadFragment& ready) {
        if (!config_.batch_service || observer_ || !ready || !span.bytes ||
            span.bytes > std::min({config_.address_fragment_bytes, config_.address_l2_fill_bytes,
                                   page_bytes - span.address % page_bytes})) return false;
        if (route == Route::hbm) require_range(span.address,span.bytes,config_.hbm_local_bytes);
        else require_source(route,span.address,span.bytes);
        const auto id = new_request_id();
        address_waiters_.push_back(id);
        fill_queue_.push_back({id,route,span,std::move(ready)});
        ++counters_.packed_fills;
        wake_address_requests();
        return true;
    }

    void return_from_l2(Route route, Address address, Address bytes, Done done) {
        if (!bytes || !done) throw std::invalid_argument("An L2 response needs data and a receiver");
        l2_returns_.push_back({route, address, bytes, std::move(done)});
        wake_address_requests();
    }

    void schedule_l2_return(Time at, Route route, Address address, Address bytes, Done done) {
        if (!bytes || !done) throw std::invalid_argument("An L2 response needs data and a receiver");
        auto* slot=pending_returns_.put({route,address,bytes,std::move(done)});
        // Never cross an intervening future insertion or append to a
        // current-tick slot, which may have already been recycled.
        if (bulk_drain_ && at>now_ && at==return_tail_.at && future_stamp_==return_tail_.stamp) {
            return_tail_.last->next=slot;
            return_tail_.last=slot;
            ++counters_.batched_slice_rows;
            return;
        }
        schedule(at,EventPhase::publish,[this,slot] {
            if (slot->next) {
                // As with separate simultaneous publishes, no row can get
                // receiver space until the whole publish phase has ended.
                for (auto* row=slot;row;) {
                    auto* next=row->next;
                    l2_returns_.push_back(pending_returns_.take(row));
                    row=next;
                }
                wake_address_requests();
                return;
            }
            auto row=pending_returns_.take(slot);
            // Only skip the pump when this would be the sole arbitration.
            if (project_returns() && !address_pump_pending_ && l2_returns_.empty() &&
                address_waiters_.empty() && row.bytes<=receive_credits_.available() && isolated_publish()) {
                last_event_->phase=EventPhase::arbitrate;
                const auto ticket=*receive_credits_.reserve(row.bytes,new_request_id());
                counters_.gpu_return+=row.bytes;
                reserve_gpu_return(row.bytes,std::move(row.done),ticket);
            } else return_from_l2(row.route,row.address,row.bytes,std::move(row.done));
        });
        if (bulk_drain_) return_tail_={at,future_stamp_,slot};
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
            while (bytes) {
                const Address size = std::min(bytes, page_bytes - address % page_bytes);
                ++join->remaining;
                ++counters_.read_segments;
                admit_or_wait({route, address, size, [finish, address, size](Time at, bool ok, auto replica) {
                    finish({address, size}, at, ok, replica);
                }});
                address += size;
                bytes -= size;
            }
        }
        if (route != Route::hbm) pump();
    }

    void prepare_staged(Address page, Done ready) {
        if (!ready || page % page_bytes != 0) throw std::invalid_argument("Invalid staged page preparation");
        require_source(Route::staged, page, 1);
        trace("staged_prepare_submit", Route::staged, page, page_bytes);
        admit_or_wait({Route::staged, page, page_bytes,
                       [ready = std::move(ready)](Time at, bool ok, auto) { ready(at, ok); }, true});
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

    void replay_local_hbm_offer(AccessOperation operation, Address address, Address bytes, Done done) {
        require_range(address, bytes, config_.hbm_local_bytes);
        if (!done) throw std::invalid_argument("Controller replay needs a completion callback");
        const bool read = operation == AccessOperation::read;
        (read ? counters_.hbm_local_read : counters_.hbm_local_write) += bytes;
        enqueue_hbm(read ? Direction::read : Direction::write, Route::hbm, address, bytes,
                    [this, done = std::move(done)] { done(now_, true); }, {}, {}, read);
    }

    void write_local(Address address, Address bytes, Done done, std::optional<FragmentRef> link = {}) {
        require_range(address, bytes, config_.hbm_local_bytes);
        if (!done) throw std::invalid_argument("Hybrid write needs a completion callback");
        counters_.hbm_local_write += bytes;
        enqueue_hbm(Direction::write, Route::hbm, address, bytes, [this, address, bytes, done = std::move(done), link] {
            if (link) trace("hbm_write_visible", Route::hbm, address, bytes, 0, {}, link);
            schedule(now_, EventPhase::notify, [this, done] { done(now_, true); });
        }, {}, {}, false, link);
    }

    void write_l2_sector(Address address, Done done) {
        require_range(address, l2_sector_bytes, config_.hbm_local_bytes);
        if (address % l2_sector_bytes) throw std::invalid_argument("Unaligned GPU L2 writeback");
        ++dirty_writes_[address].pending;
        counters_.hbm_l2_writeback_submitted_bytes += l2_sector_bytes;
        auto& peak = counters_.peak_hbm_l2_writeback_in_flight_bytes;
        peak = std::max(peak, counters_.hbm_l2_writeback_submitted_bytes - counters_.hbm_l2_writeback_completed_bytes);
        write_local(address, l2_sector_bytes, [this, address, done = std::move(done)](Time at, bool ok) {
            if (!ok) throw std::runtime_error("GPU L2 writeback failed");
            counters_.hbm_l2_writeback_completed_bytes += l2_sector_bytes;
            auto write = dirty_writes_.find(address);
            if (!--write->second.pending) {
                auto waiters = std::move(write->second.waiters);
                dirty_writes_.erase(write);
                for (auto& waiter : waiters) schedule(at, std::move(waiter));
            }
            if (done) done(at, true);
        });
    }

    void writeback_page(Address source, Address target, Done done) {
        if (!device_ || !config_.tx_capacity || !done || source % page_bytes || target % page_bytes) {
            throw std::invalid_argument("Hybrid writeback needs a device, TX space, aligned pages and a callback");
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
        if (device_ || gpu_.busy || gpu_.in_flight || !gpu_.queue.empty() || !gpu_deliveries_.empty() ||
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
    struct GpuDelivery {
        Done done;
        CreditPool::Ticket receiver;
        std::uint64_t sequence;
        Time arrival;
    };

    struct L2Return {
        Route route;
        Address address, bytes;
        Done done;
    };

    struct PendingAddress {
        AddressRequest request;
        AddressDelivery deliver;
        AddressDone done;
        Address submitted = 0;
        std::size_t next_range = 0;
        Address range_offset = 0;
        std::uint64_t next_fragment = 0;
        std::size_t in_flight = 0;
        std::optional<RequestStatus> stop{};
        bool blocked = false;
    };

    std::uint64_t new_request_id() {
        if (next_request_id_ == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Hybrid request IDs exhausted");
        return next_request_id_++;
    }

    std::string waiting_resources() const {
        std::string waiting = "SDK accepted=" + std::to_string(accepted_.size()) +
                              " busy=" + std::to_string(device_busy_) +
                              ", RX bytes=" + std::to_string(rx_used_) +
                              ", page waiters=" + std::to_string(pending_pages()) +
                              ", receiver bytes=" + std::to_string(receive_credits_.used());
        if (!address_requests_.empty()) {
            const auto& [id, request] = *address_requests_.begin();
            waiting += ", request=" + std::to_string(id) +
                       " submitted=" + std::to_string(request.submitted) +
                       " in-flight=" + std::to_string(request.in_flight) +
                       " blocked on=" + (request.blocked ? "receiver_bytes" : "backend");
        }
        if (!flights_.empty()) {
            const auto& [page, flight] = *flights_.begin();
            waiting += ", SDK request=" + std::to_string(flight.id) + " page=" + std::to_string(page);
        }
        return waiting;
    }

    void wake_address_requests() {
        if (address_pump_pending_) return;
        address_pump_pending_ = true;
        schedule(now_, EventPhase::arbitrate, [this] {
            address_pump_pending_ = false;
            pump_l2_returns();
            pump_address_requests();
        });
    }

    void pump_l2_returns() {
        while (!l2_returns_.empty()) {
            auto& waiting = l2_returns_.front();
            const auto bytes = std::min(waiting.bytes, config_.address_receive_bytes);
            if (bytes > receive_credits_.available()) return;
            const auto ticket = *receive_credits_.reserve(bytes, new_request_id());
            const bool tail = bytes == waiting.bytes;
            auto done = tail ? std::move(waiting.done) : Done{};
            const auto route = waiting.route;
            const auto address = waiting.address;
            waiting.bytes -= bytes;
            if (tail) l2_returns_.pop_front();
            else waiting.address += bytes;
            if (project_returns()) {
                counters_.gpu_return+=bytes;
                reserve_gpu_return(bytes,std::move(done),ticket);
                continue;
            }
            trace_return_credit("l2_receiver_accept", route, address, ticket);
            return_to_gpu(route, address, bytes, [this, route, address, done = std::move(done), ticket](Time at, bool ok) {
                receive_credits_.release(ticket);
                trace_return_credit("l2_receiver_release", route, address, ticket);
                if (done) done(at, ok);
                if (!l2_returns_.empty() || !address_waiters_.empty()) wake_address_requests();
            }, {}, {}, true);
        }
    }

    void trace_return_credit(const char* event, Route route, Address addr, CreditPool::Ticket ticket) const {
        if (observer_) emit({now_, event, route, addr, ticket.units, ticket.owner, {}, {},
                             CreditTrace{CreditResource::receiver_bytes, ticket.id, receive_credits_.used()}});
    }

    CreditPool& address_pool(ReadEndpoint endpoint) {
        return endpoint == ReadEndpoint::l2_fill ? fill_credits_ : receive_credits_;
    }

    static CreditResource address_resource(ReadEndpoint endpoint) {
        return endpoint == ReadEndpoint::l2_fill ? CreditResource::l2_fill_bytes : CreditResource::receiver_bytes;
    }

    struct PackedFill {
        std::uint64_t id;
        Route route;
        ReadSpan span;
        ReadFragment ready;
    };

    void publish_local(PendingPool<LocalDelivery>::Slot* slot) {
        auto delivery=pending_local_.take(slot);
        fill_credits_.release(delivery.ticket);
        delivery.ready(delivery.span,now_,true,{});
        if (!address_waiters_.empty() || !l2_returns_.empty()) wake_address_requests();
    }

    // 同一准入队列、同一份填充额度。单片段请求只保存一次完成回调。
    bool start_packed_fill() {
        const auto span = fill_queue_.front().span;
        const auto id = fill_queue_.front().id;
        const auto ticket = fill_credits_.reserve(span.bytes,id);
        if (!ticket) return false;
        auto request = std::move(fill_queue_.front());
        fill_queue_.pop_front();
        // Local reads with no outstanding dirty writes already have a
        // guaranteed completion on the grouped channel. Keep the ticket
        // alive until notify, including when the request spans groups.
        if (request.route==Route::hbm && dirty_writes_.empty() && !hbm_channels_.empty() &&
            !hbm_.timing.max_in_flight && hbm_.timing.propagation) {
            auto* slot=pending_local_.put({span,*ticket,std::move(request.ready)});
            counters_.hbm_local_read+=span.bytes;
            const auto& layout=*config_.hbm_channels;
            if (bulk_drain_ && span.bytes<=layout.stripe_bytes-span.address%layout.stripe_bytes &&
                (!layout.service_quantum_bytes || span.bytes<=layout.service_quantum_bytes)) {
                // Single-stripe reads join the normal queue. A split span
                // still needs the original last-grant completion callback.
                auto& channel=hbm_channels_[layout.group_of(span.address/layout.stripe_bytes)];
                offer_channel(channel,Direction::read,{hbm_arrival_order_++,nullptr,slot});
            } else {
                enqueue_hbm(Direction::read,Route::hbm,span.address,span.bytes,[this,slot] {
                    notify_delivery([this,slot] { publish_local(slot); });
                },{},{},true,FragmentRef{id,0});
            }
            return true;
        }
        auto finish = [this, span, ticket=*ticket, ready=std::move(request.ready)]
                      (Time at, bool ok, std::optional<ReplicaLocation> location) mutable {
            auto deliver=[this,span,ticket,ok,location,ready=std::move(ready)] {
                fill_credits_.release(ticket);
                ready(span,now_,ok,location);
                if (!address_waiters_.empty() || !l2_returns_.empty()) wake_address_requests();
            };
            if (at==now_ && !hbm_channels_.empty() && !hbm_.timing.max_in_flight && hbm_.timing.propagation)
                notify_delivery(std::move(deliver));
            else schedule(at,EventPhase::notify,std::move(deliver));
        };
        if (request.route==Route::hbm) {
            if (dirty_writes_.empty()) {
                counters_.hbm_local_read+=span.bytes;
                enqueue_hbm(Direction::read,Route::hbm,span.address,span.bytes,
                    [this,finish=std::move(finish)]() mutable { finish(now_,true,{}); },
                    {},{},true,FragmentRef{id,0});
            } else {
                read_hbm(span.address,span.bytes,[finish=std::move(finish)](Time at,bool ok) mutable {
                    finish(at,ok,{});
                },FragmentRef{id,0},ReadEndpoint::l2_fill);
            }
        } else {
            admit_or_wait({request.route,span.address,span.bytes,std::move(finish),false,false,
                           FragmentRef{id,0},ReadEndpoint::l2_fill});
            pump();
        }
        return true;
    }

    void pump_address_requests() {
        // Keep the blocked head in place so that smaller newcomers cannot
        // indefinitely prevent enough receive space from accumulating.
        auto remaining = address_waiters_.size();
        while (remaining--) {
            const auto id = address_waiters_.front();
            address_waiters_.pop_front();
            if (!fill_queue_.empty() && fill_queue_.front().id==id) {
                if (start_packed_fill()) continue;
                address_waiters_.push_front(id);
                break;
            }
            auto found = address_requests_.find(id);
            if (found == address_requests_.end()) continue;
            auto& pending = found->second;
            const auto& request = pending.request;
            if (pending.stop || pending.next_range == request.valid_ranges.size()) continue;

            const auto& range = request.valid_ranges[pending.next_range];
            const auto offset = range.address + pending.range_offset;
            const auto backend = request.backend_address + offset;
            const auto cap = request.endpoint == ReadEndpoint::l2_fill ?
                             config_.address_l2_fill_bytes : config_.address_receive_bytes;
            const auto bytes = std::min({range.bytes - pending.range_offset, cap,
                                         config_.address_fragment_bytes, page_bytes - backend % page_bytes});
            AddressFragment part{id, pending.next_fragment, {request.logical_address + offset, bytes},
                                 {backend, bytes}, backend, request.identity};
            auto& pool = address_pool(request.endpoint);
            const auto credit = pool.reserve(bytes, id);
            if (!credit) {
                if (!pending.blocked) {
                    pending.blocked = true;
                    trace_address("address_wait", request.route, part);
                }
                address_waiters_.push_front(id);
                break;
            }
            pending.blocked = false;
            pending.submitted += bytes;
            pending.range_offset += bytes;
            if (pending.range_offset == range.bytes) {
                ++pending.next_range;
                pending.range_offset = 0;
            }
            ++pending.next_fragment;
            ++pending.in_flight;
            if (pending.next_range < request.valid_ranges.size()) {
                address_waiters_.push_back(id);
                ++remaining;
            }
            trace_address("address_accept", request.route, part,
                          CreditTrace{address_resource(request.endpoint), credit->id, pool.used()});
            start_address_fragment(request, part, *credit);
        }
    }

    void trace_address(const char* event, Route route, const AddressFragment& part,
                       std::optional<CreditTrace> credit = {}) const {
        if (observer_)
            emit({now_, event, route, part.backend.address, part.backend.bytes, part.request_id,
                  part.replica, part, credit, FragmentRef{part.request_id, part.fragment_id}});
    }

    void start_address_fragment(const AddressRequest& request, AddressFragment part, CreditPool::Ticket credit) {
        const auto complete = [this, part, credit](Time at, bool ok, std::optional<ReplicaLocation> replica) {
            auto delivered = part;
            delivered.replica = replica;
            if (replica) delivered.physical_address = replica->target_page + part.backend.address - replica->source_page;
            finish_address_fragment(at, delivered, credit, ok);
        };
        const auto finish_hbm = [complete](Time at, bool ok) { complete(at, ok, {}); };
        const FragmentRef link{part.request_id, part.fragment_id};
        if (request.operation == AccessOperation::write) {
            write_local(part.backend.address, part.backend.bytes, finish_hbm, link);
        } else if (request.route == Route::hbm) {
            read_hbm(part.backend.address, part.backend.bytes, finish_hbm, link, request.endpoint);
        } else {
            admit_or_wait({request.route, part.backend.address, part.backend.bytes, complete, false, false, link,
                           request.endpoint});
            pump();
        }
    }

    void finish_address_fragment(Time at, AddressFragment part, CreditPool::Ticket credit, bool ok) {
        schedule(at, EventPhase::notify, [this, part, credit, ok] {
            auto& pending = address_requests_.at(part.request_id);
            const auto route = pending.request.route;
            if (!pending.stop) {
                if (ok) {
                    trace_address(pending.request.operation == AccessOperation::read &&
                                      pending.request.endpoint == ReadEndpoint::l2_fill
                                      ? "address_l2_fill" : "address_deliver", route, part);
                    pending.deliver(part, now_);
                } else {
                    pending.stop = RequestStatus::failed;
                    trace_address("address_error", route, part);
                }
            } else {
                trace_address("address_drained", route, part);
            }
            --pending.in_flight;
            const auto endpoint = pending.request.endpoint;
            auto& pool = address_pool(endpoint);
            pool.release(credit);
            trace_address("address_release", route, part,
                          CreditTrace{address_resource(endpoint), credit.id, pool.used()});
            finish_address_request(part.request_id);
            if (!address_waiters_.empty() || !l2_returns_.empty()) wake_address_requests();
        });
    }

    void finish_address_request(std::uint64_t id) {
        const auto found = address_requests_.find(id);
        if (found == address_requests_.end()) return;
        const auto& pending = found->second;
        if (pending.in_flight ||
            (!pending.stop && pending.next_range != pending.request.valid_ranges.size())) return;
        auto completed = address_requests_.extract(found);
        auto& result = completed.mapped();
        const auto status = result.stop.value_or(RequestStatus::completed);
        const auto* event = status == RequestStatus::completed ? "address_done" :
                            status == RequestStatus::failed ? "address_failed" : "address_cancelled";
        trace(event, result.request.route, result.request.backend_address, result.submitted, id);
        result.done(now_, status);
    }

    void read_hbm(Address address, Address bytes, Done done, std::optional<FragmentRef> link = {},
                  ReadEndpoint endpoint = ReadEndpoint::gpu_receiver) {
        if (!dirty_writes_.empty()) {
            auto write = dirty_writes_.lower_bound(address - address % l2_sector_bytes);
            if (write != dirty_writes_.end() && write->first < address + bytes) {
                ++counters_.hbm_l2_writeback_read_deferrals;
                write->second.waiters.push_back([this, address, bytes, done = std::move(done), link, endpoint]() mutable {
                    read_hbm(address, bytes, std::move(done), link, endpoint);
                });
                return;
            }
        }
        counters_.hbm_local_read += bytes;
        enqueue_hbm(Direction::read, Route::hbm, address, bytes,
                    [this, address, bytes, done = std::move(done), link, endpoint] {
            if (endpoint == ReadEndpoint::l2_fill) done(now_, true);
            else return_to_gpu(Route::hbm, address, bytes, done, {}, link);
        }, {}, {}, true, link);
    }

    bool advance_one(Time deadline) {
        if (!accepted_.empty() || device_busy_) sync_device(deadline);
        return dispatch_next(deadline);
    }

    void sync_device(Time deadline) {
        const auto outer = tick_mask_ ? now_ : next_future_time();
        auto retry = device_busy_ && !retry_scheduled_ ? device_->retry_at() : std::optional<Time>{};
        if (retry && (*retry < now_ || *retry == no_deadline))
            throw std::logic_error("Device retry outside the host event interval");
        if (retry && last_retry_ == retry) retry.reset();
        const auto bound = std::min({deadline, outer, retry.value_or(no_deadline)});
        const auto completion = !accepted_.empty() || (retry && *retry == bound) ? collect(bound) : no_deadline;
        if (retry && *retry == bound && completion >= bound) {
            retry_scheduled_ = true;
            schedule(bound, EventPhase::notify, [this] {
                retry_scheduled_ = false;
                if (!device_busy_) return;
                last_retry_ = now_;
                device_busy_ = false;
                pump();
            });
        }
    }

    unsigned next_tick_lane() const {
        const unsigned base=3*(last_event_->round%2);
        const auto active=tick_mask_ & (7u<<base);
        return __builtin_ctz(active ? active : tick_mask_);
    }

    // The GPU return stream competes with the ordinary calendar using the
    // original sequence stamp. Its head also bounds every SDK advance.
    Time next_future_time() const {
        return events_.empty() ? gpu_head_.order.time :
               std::min(events_.top().order.time,gpu_head_.order.time);
    }

    bool dispatch_next(Time deadline) {
        const Event* head = events_.empty() ? nullptr : &events_.top();
        if (!gpu_deliveries_.empty() && (!head || *head>gpu_head_)) head=&gpu_head_;
        ReplayFifo<Event>* lane = nullptr;
        unsigned index = 0;
        if (tick_mask_) {
            index = next_tick_lane();
            auto& due = tick_queues_[index];
            if (!head || *head > due.front()) {
                lane = &due;
                head = &due.front();
            }
        }
        if (!head || head->order.time > deadline) return false;
        last_event_ = head->order;
        now_ = last_event_->time;
        advance_limit_ = deadline;
        if (head==&gpu_head_) {
            publish_gpu_return();
            // Return stamps are strictly increasing on this FIFO. Resume
            // directly only before the next competing event. Each callback
            // can introduce a new barrier, even at the current tick.
            if (bulk_drain_) {
                while (!tick_mask_ && !gpu_deliveries_.empty() && local_only() &&
                       (events_.empty() || gpu_head_.order.time<events_.top().order.time)) {
                    ++counters_.consecutive_returns;
                    last_event_=gpu_head_.order;
                    last_event_->phase=EventPhase::notify;
                    now_=last_event_->time;
                    advance_limit_=deadline;
                    deliver_gpu(take_gpu_delivery());
                }
            }
            return true;
        }
        auto action = std::move(head->action);
        if (lane) {
            lane->pop_front();
            if (lane->empty()) tick_mask_ &= ~(1u << index);
        } else events_.pop();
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

    void emit(TraceEvent event) const {
        if (last_event_ && event.time == last_event_->time) {
            event.round = last_event_->round;
            event.phase = last_event_->phase;
        }
        observer_(event);
    }

    void trace(const char* name, Route route, Address address, Address bytes, std::uint64_t id = 0,
               std::optional<ReplicaLocation> replica = {}, std::optional<FragmentRef> link = {}) const {
        if (observer_) emit({now_, name, route, address, bytes, id, replica, {}, {}, link});
    }

    void enqueue(Port& port, Route route, Address address, Address bytes, std::function<void()> done,
                 std::function<bool()> background = {}, std::optional<ReplicaLocation> replica = {},
                 std::optional<FragmentRef> link = {}) {
        port.queue.push_back({route, address, bytes, std::move(done), std::move(background), replica, link});
        wake_port(port);
    }

    void enqueue_hbm(Direction direction, Route route, Address address, Address bytes, std::function<void()> done,
                     std::function<bool()> background = {}, std::optional<ReplicaLocation> replica = {},
                     bool gpu_read = false, std::optional<FragmentRef> link = {}) {
        if (observer_) {
            const auto id = ++offer_trace_id_;
            trace(direction == Direction::read ? "hbm_offer_read" : "hbm_offer_write",
                  route, address, bytes, id);
            done = [this, route, address, bytes, id, complete = std::move(done)] {
                trace("hbm_offer_done",route,address,bytes,id);
                if (complete) complete();
            };
        }
        if (topology_) {
            topology_->enqueue(direction, route, address, bytes, std::move(done), std::move(background), replica, gpu_read, link);
            return;
        }
        if (hbm_channels_.empty()) {
            enqueue(hbm_, route, address, bytes, std::move(done), std::move(background), replica, link);
            return;
        }
        const auto stripe = config_.hbm_channels->stripe_bytes;
        const auto groups = hbm_channels_.size();
        std::array<Address, 40> group_bytes;
        const auto& layout = *config_.hbm_channels;
        const Address first = std::min(bytes, stripe - address % stripe);
        const auto first_group = layout.group_of(address / stripe);
        if (first!=bytes) group_bytes.fill(0);
        group_bytes[first_group] = first;
        // A complete aligned row always visits every group once, even when
        // the row permutation changes. Split the two partial rows explicitly.
        Address left_bytes = bytes - first;
        auto index = address / stripe + 1;
        while (left_bytes) {
            if (left_bytes >= stripe * groups && index % groups == 0) {
                const auto rows = left_bytes / (stripe * groups);
                for (unsigned i=0; i<groups; ++i) group_bytes[i] += rows * stripe;
                index += rows * groups;
                left_bytes -= rows * stripe * groups;
            } else {
                const auto part = std::min(left_bytes, stripe);
                group_bytes[layout.group_of(index++)] += part;
                left_bytes -= part;
            }
        }
        if (first!=bytes) {
            auto left = std::make_shared<unsigned>(std::count_if(group_bytes.begin(), group_bytes.end(),
                                                                [](Address count) { return count != 0; }));
            done = [left, complete = std::move(done)] { if (--*left == 0) complete(); };
        }
        const auto order = hbm_arrival_order_++;
        const auto begin = first==bytes ? first_group : 0u;
        const auto end = first==bytes ? first_group+1 : groups;
        for (unsigned i=begin; i<end; ++i) {
            if (!group_bytes[i]) continue;
            auto* slot=pending_channel_.put({route,address,group_bytes[i],
                first==bytes ? std::move(done) : done,background,replica,link});
            offer_channel(hbm_channels_[i],direction,{order,slot});
        }
    }

    void offer_channel(HbmChannel& channel,Direction direction,ChannelTransfer request) {
        const auto index=static_cast<unsigned>(direction);
        auto& queue=channel.queues[index];
        const auto limit=config_.hbm_channels->queue_entries_per_direction;
        if (limit && queue.size()>=limit) {
            channel.upstream[index].push_back(std::move(request));
            ++counters_.fast_hbm_queue_stalls;
        } else {
            queue.push_back(std::move(request));
            auto& peak=direction==Direction::read ? counters_.peak_fast_hbm_read_queue
                                                  : counters_.peak_fast_hbm_write_queue;
            peak=std::max(peak,unsigned(queue.size()));
        }
        if (!config_.batch_service || !channel.port.busy || channel.last_wire_end<=now_)
            wake_port(channel.port);
    }

    void release_wires(HbmChannel* first) {
        HbmChannel *head=nullptr, *tail=nullptr;
        while (first) {
            auto* channel=first;
            first=std::exchange(channel->next_wire,nullptr);
            auto& port=channel->port;
            port.busy=false;
            // A wake queued by an earlier event at this tick keeps its turn.
            if (port.wake_scheduled) continue;
            port.wake_scheduled=true;
            if (tail) tail->next_wire=channel;
            else head=channel;
            tail=channel;
        }
        if (!head) return;
        auto wake=[this,head] {
            auto* next=head;
            while (next) {
                auto* channel=next;
                next=std::exchange(channel->next_wire,nullptr);
                channel->port.wake_scheduled=false;
                start_channel(*channel);
            }
        };
        if (enter_idle_arbitration()) wake();
        else schedule(now_,EventPhase::arbitrate,wake);
    }

    void schedule_local(HbmChannel& channel,LocalSlot* slot) {
        const auto end=channel.last_wire_end;
        const auto arrival=add_time(end,channel.port.timing.propagation);
        ++counters_.port_events;
        // Identical wire ends imply identical arrival times: all groups
        // share one propagation delay. Never cross a competing insertion.
        if (bulk_drain_ && end>now_ && end==local_tail_.at && future_stamp_==local_tail_.stamp) {
            local_tail_.wire->next_wire=&channel;
            local_tail_.data->next=slot;
            local_tail_.wire=&channel;
            local_tail_.data=slot;
            ++counters_.batched_hbm_grants;
            return;
        }
        schedule(end,EventPhase::publish,[this,&channel] { release_wires(&channel); });
        schedule(arrival,EventPhase::publish,[this,slot] {
            notify_delivery([this,slot] {
                for (auto* row=slot;row;) {
                    // The receiver may synchronously allocate another slot.
                    auto* next=row->next;
                    publish_local(row);
                    row=next;
                }
            });
        });
        local_tail_={end,future_stamp_,&channel,slot};
    }

    void start_channel(HbmChannel& channel) {
        auto& port = channel.port;
        const auto limit = port.timing.max_in_flight;
        if (port.busy || channel.turn_wakeup || (limit && port.in_flight == limit)) return;
        const auto demand = [](const ChannelTransfer& x) {
            return x.demand();
        };
        std::optional<unsigned> selected;
        std::deque<ChannelTransfer>::iterator next;
        std::array<std::deque<ChannelTransfer>::iterator,2> candidates{};
        for (unsigned i = 0; i < channel.queues.size(); ++i) {
            auto& queue = channel.queues[i];
            if (queue.empty()) continue;
            auto request = std::find_if(queue.begin(), queue.end(), demand);
            if (request == queue.end()) request = queue.begin();
            candidates[i]=request;
            if (!selected || std::make_pair(!demand(*request), request->order) <
                             std::make_pair(!demand(*next), next->order)) {
                selected = i;
                next = request;
            }
        }
        if (!selected) return;
        const auto run=config_.hbm_channels->direction_run_grants;
        // Demand still beats background. Count only grants made while a
        // peer is waiting. A pending turn is not a grant, nor a reservation.
        const bool contested=run && !channel.queues[0].empty() && !channel.queues[1].empty()
                && demand(*candidates[0])==demand(*candidates[1]);
        if (contested && channel.last_direction) {
            auto prev=static_cast<unsigned>(*channel.last_direction);
            selected=channel.contested_grants<run ? prev : 1-prev;
            next=candidates[*selected];
        }
        const auto direction = static_cast<Direction>(*selected);
        if (channel.last_direction && direction != *channel.last_direction) {
            const auto turn = direction == Direction::write ? config_.hbm_channels->read_to_write
                                                            : config_.hbm_channels->write_to_read;
            if (now_ - channel.last_wire_end < turn) {
                channel.turn_wakeup = true;
                schedule(add_time(channel.last_wire_end, turn), EventPhase::arbitrate, [this, &channel] {
                    channel.turn_wakeup = false;
                    start_channel(channel);
                });
                return;
            }
        }
        auto& queue = channel.queues[*selected];
        auto& upstream = channel.upstream[*selected];
        auto selected_request = std::move(*next);
        if (next==queue.begin()) queue.pop_front();
        else queue.erase(next);
        const auto quantum = config_.hbm_channels->service_quantum_bytes;
        auto* full=selected_request.full;
        auto* local=selected_request.local;
        const auto bytes=local ? local->data.span.bytes : full->data.bytes;
        const bool split=quantum && bytes>quantum;
        if (split) {
            // A split request keeps its payload until its final grant.
            // Requeue the remainder in the original arbitration order.
            if (local) throw std::logic_error("Local HBM row requires multiple grants");
            full->data.bytes-=quantum;
            ChannelTransfer remainder{hbm_arrival_order_++,full};
            if (upstream.empty()) queue.push_back(remainder);
            else upstream.push_back(remainder);
        }
        const auto depth = config_.hbm_channels->queue_entries_per_direction;
        if (!upstream.empty() && queue.size() < depth) {
            queue.push_back(std::move(upstream.front()));
            upstream.pop_front();
        }
        ++counters_.fast_hbm_service_grants;
        if (channel.last_direction && direction != *channel.last_direction)
            ++counters_.fast_hbm_direction_switches;
        if (!contested) channel.contested_grants=0;
        else if (channel.last_direction==direction) ++channel.contested_grants;
        else channel.contested_grants=1;
        channel.last_direction = direction;
        // All grants on a group share its immutable wire rate.
        const auto width=split ? quantum : bytes;
        if (width!=channel.width) {
            channel.duration=transfer_time(width,port.timing.bytes_per_ns);
            channel.width=width;
        }
        channel.last_wire_end=add_time(now_,channel.duration);
        if (local) {
            port.busy=true;
            ++counters_.port_transfers;
            ++counters_.port_events;
            return schedule_local(channel,local);
        }
        auto request=split ? full->data : pending_channel_.take(full);
        if (split) {
            request.bytes=width;
            request.done={};
        }
        // Arbitration already selected one grant. Avoid a second queue,
        // selection and transfer calculation on an unobserved pipelined bus.
        if (config_.batch_service && !observer_ && !limit && port.timing.propagation) {
            port.busy=true;
            ++counters_.port_transfers;
            ++counters_.port_events;
            schedule(channel.last_wire_end,EventPhase::publish,[this,&port] {
                port.busy=false;
                if (!port.wake_scheduled && isolated_publish()) {
                    last_event_->phase=EventPhase::arbitrate;
                    port.wake();
                } else wake_port(port);
            });
            if (request.done) {
                ++counters_.port_events;
                schedule(add_time(channel.last_wire_end,port.timing.propagation),
                         EventPhase::publish,std::move(request.done));
            }
            return;
        }
        port.queue.push_back(std::move(request));
        start(port);
    }

    void wake_port(Port& port) {
        // Even a busy port may complete later in this same tick. Preserve
        // the order of wakeups relative to other ports at arbitration.
        if (port.wake_scheduled) return;
        port.wake_scheduled = true;
        schedule(now_, EventPhase::arbitrate, [this, &port] {
            port.wake_scheduled = false;
            start(port);
            if (port.wake) port.wake();
        });
    }

    void start(Port& port) {
        const auto limit = port.timing.max_in_flight;
        if (port.busy || port.queue.empty() || (limit && port.in_flight == limit)) return;
        const auto required = [](const Transfer& x) { return !x.background || !x.background(); };
        auto next = std::find_if(port.queue.begin(), port.queue.end(), required);
        if (next == port.queue.end()) next = port.queue.begin();
        auto request = std::move(*next);
        port.queue.erase(next);
        port.busy = true;
        const auto finish = add_time(now_, transfer_time(request.bytes, port.timing.bytes_per_ns));
        trace(port.service_start, request.route, request.address, request.bytes, port.trace_id, request.replica, request.link);
        auto wire_complete = [this, &port, route = request.route, address = request.address,
                              bytes = request.bytes, replica = request.replica, link = request.link] {
            trace(port.service_end, route, address, bytes, port.trace_id, replica, link);
            port.busy = false;
            wake_port(port);
        };
        if (limit) ++port.in_flight;
        const bool needs_arrival = limit || request.done;
        auto arrive = [this, &port, limit, done = std::move(request.done)] {
            if (limit) {
                --port.in_flight;
            }
            if (done) done();
            if (limit) wake_port(port);
        };
        // 无传播延时时，串行端口释放与接收方就绪在同一事件内按原顺序处理。
        ++counters_.port_transfers;
        ++counters_.port_events;
        if (!needs_arrival) {
            schedule(finish, EventPhase::publish, std::move(wire_complete));
        } else if (!port.timing.propagation) {
            schedule(finish, EventPhase::publish, [wire = std::move(wire_complete), arrive = std::move(arrive)] {
                wire();
                arrive();
            });
        } else {
            ++counters_.port_events;
            schedule(finish, EventPhase::publish, std::move(wire_complete));
            schedule(add_time(finish, port.timing.propagation), EventPhase::publish, std::move(arrive));
        }
    }

    bool isolated_publish() const {
        return local_only() && !tick_mask_ && next_future_time()>now_ &&
               last_event_ && last_event_->phase==EventPhase::publish;
    }

    bool project_returns() const {
        return config_.batch_service && !observer_ && !topology_ && gpu_.timing.bytes_per_ns>0;
    }

    // If this is the last publication of the tick and no competing event
    // exists, the next notification is already known. Keep its phase; a
    // dependent publish must still go into the following round.
    template<class F>
    void notify_delivery(F done) {
        if (isolated_publish()) {
            last_event_->phase=EventPhase::notify;
            done();
        } else schedule(now_,EventPhase::notify,std::move(done));
    }

    // At a fixed-rate FIFO, an admitted transfer has an immutable service
    // window. Arrival i-C frees the credit for i. The receiver still holds
    // its own reservation until the individually scheduled notification.
    void reserve_gpu_return(Address bytes, Done done, CreditPool::Ticket receiver={}) {
        const auto limit = gpu_.timing.max_in_flight;
        auto start = std::max(now_,gpu_free_);
        // The i-limit delivery constrains the next start only if it is
        // still in this FIFO. After publication its time is already <= now.
        const auto pending=gpu_deliveries_.size();
        if (limit && pending>=limit)
            start=std::max(start,gpu_deliveries_[pending-limit].arrival);
        const bool same=pending && gpu_width_==bytes;
        if (!same) {
            gpu_width_=bytes;
            gpu_interval_=transfer_time(bytes,gpu_.timing.bytes_per_ns);
        }
        if (same && start==gpu_free_) ++gpu_run_members_;
        else {
            ++counters_.return_runs;
            gpu_run_members_=1;
        }
        counters_.max_return_run=std::max(counters_.max_return_run,gpu_run_members_);
        gpu_free_=add_time(start,gpu_interval_);
        const auto arrival=add_time(gpu_free_,gpu_.timing.propagation);
        if (arrival<=now_ || sequence_==std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Invalid projected GPU return");
        if (!pending) {
            gpu_head_.order.time=arrival;
            gpu_head_.sequence=sequence_;
        }
        ++counters_.reserved_returns;
        ++counters_.port_transfers;
        ++counters_.port_events;
        gpu_deliveries_.push_back({std::move(done),receiver,sequence_++,arrival});
        future_stamp_=sequence_;
    }

    GpuDelivery take_gpu_delivery() {
        auto delivery=std::move(gpu_deliveries_.front());
        gpu_deliveries_.pop_front();
        if (!gpu_deliveries_.empty()) {
            const auto& next=gpu_deliveries_.front();
            gpu_head_.order.time=next.arrival;
            gpu_head_.sequence=next.sequence;
        } else gpu_head_.order.time=no_deadline;
        return delivery;
    }

    void deliver_gpu(const GpuDelivery& d) {
        if (d.receiver.id) receive_credits_.release(d.receiver);
        if (d.done) d.done(now_,true);
        if (d.receiver.id && (!l2_returns_.empty() || !address_waiters_.empty()))
            wake_address_requests();
    }

    void publish_gpu_return() {
        auto delivery=take_gpu_delivery();
        if (isolated_publish()) {
            last_event_->phase=EventPhase::notify;
            deliver_gpu(delivery);
        } else schedule(now_,EventPhase::notify,[this,d=std::move(delivery)] { deliver_gpu(d); });
    }

    void return_to_gpu(Route route, Address address, Address bytes, Done done,
                       std::optional<ReplicaLocation> replica = {}, std::optional<FragmentRef> link = {},
                       bool l2_return = false) {
        counters_.gpu_return += bytes;
        if (project_returns()) {
            reserve_gpu_return(bytes,std::move(done));
            return;
        }
        auto ready = [this, route, address, bytes, done = std::move(done), replica, link] {
            trace("gpu_data_ready", route, address, bytes, 0, replica, link);
            schedule(now_, EventPhase::notify, [this, done] { done(now_, true); });
        };
        if ((!l2_return && route != Route::direct && config_.hbm_topology &&
             config_.hbm_topology->effective_read_service) ||
            ((l2_return || link) && !gpu_.timing.bytes_per_ns && !gpu_.timing.propagation &&
              !gpu_.timing.max_in_flight))
            ready();
        else enqueue(gpu_, route, address, bytes, std::move(ready), {}, replica, link);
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
                                      (config_.lhb_in_hbm ? config_.lhb_capacity : 0) -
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
        const auto link = part.link;
        const auto ready = [this, part = std::move(part), location] {
            if (part.endpoint == ReadEndpoint::l2_fill) part.done(now_, true, location);
            else return_to_gpu(part.route, part.address, part.bytes,
                               [done = part.done, location](Time at, bool ok) { done(at, ok, location); }, location, part.link);
            release_replica(part.route, part.page());
        };
        if (staged || config_.lhb_in_hbm)
            enqueue_hbm(Direction::read, route, target, bytes, ready, {}, location, false, link);
        else enqueue(sram_port(Direction::read), route, target, bytes, ready, {}, location, link);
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
            if (part.link) trace("address_page_attach", part.route, page, page_bytes,
                                 0, replica.location, part.link);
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
        const bool fresh = flight == flights_.end() && returning == returning_.end();
        if ((fresh && flights_.size() >= config_.device_credits) ||
            (part.route == Route::staged && config_.rx_capacity - rx_used_ < page_bytes) ||
            (pool.size() == page_limit(part.route) && evictable(part.route).empty())) return false;

        std::optional<CreditPool::Ticket> accepted;
        if (fresh && config_.sdk_accept_before_eviction) {
            if (device_busy_ || !device_credits_.available()) return false;
            const auto ticket = *device_credits_.reserve(1, new_request_id());
            const auto status = device_->submit(ticket.owner, page, now_);
            if (status != Submit::accepted) device_credits_.release(ticket);
            if (wait_for_device(status)) return false;
            if (status == Submit::rejected) {
                const auto route = part.route;
                schedule(now_, EventPhase::publish, [this, page, route, id = ticket.owner, done = std::move(part.done)] {
                    ++counters_.sdk_failures;
                    trace("sdk_failure", route, page, page_bytes, id);
                    done(now_, false, {});
                });
                return true;
            }
            accepted = ticket;
        }
        // Between checking the candidate and SDK acceptance no event runs.
        // Only now may the previous valid replica be evicted.
        if (!reserve_replica(part.route, page))
            throw std::logic_error("Hybrid replica reservation changed during admission");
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
            const auto id = accepted ? accepted->owner : new_request_id();
            flights_.emplace(page, Flight{id, {part.route}, bool(accepted)});
            if (accepted) account_read_accept(page, part.route, *accepted);
            update_shared_waiters(page);
        }
        if (part.link) trace("address_page_attach", part.route, page, page_bytes,
                             0, entry.location, part.link);
        entry.waiting.push_back(std::move(part));
        return true;
    }

    void admit_or_wait(Part part) {
        const auto route = part.route;
        const auto page = part.page();
        auto& queue = pending(route);
        auto it = queue.pages.find(page);
        if (it == queue.pages.end()) {
            if ((!config_.sdk_accept_before_eviction || replicas(route).count(page)) && admit(part)) return;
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
        trace("page_wait", route, page, page_bytes, 0, {}, part.link);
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
        const bool has_device_credit = flights_.size() < config_.device_credits &&
            (!config_.sdk_accept_before_eviction || (!device_busy_ && device_credits_.available()));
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
        if (page_pump_pending_) return;
        page_pump_pending_ = true;
        schedule(now_, EventPhase::arbitrate, [this] {
            page_pump_pending_ = false;
            pump_pages();
        });
    }

    void pump_pages() {
        // 同页等待者在一次仲裁中准入。
        while (const auto next = next_waiter()) {
            const auto route = next->first;
            const auto page = std::get<2>(next->second);
            auto& queue = pending(route);
            auto entry = queue.pages.extract(page);
            auto& waiter = entry.mapped();
            queue.by_order[waiter.shared].erase(next->second);
            if (!waiter.preparation_only) --queue.demand_pages;
            if (!admit(waiter.parts.front())) {
                if (!device_busy_ || !config_.sdk_accept_before_eviction)
                    throw std::logic_error("Ready Hybrid page could not be admitted");
                if (!waiter.preparation_only) ++queue.demand_pages;
                queue.by_order[waiter.shared].insert(waiter.key(page));
                queue.pages.insert(std::move(entry));
                continue;
            }
            ++counters_.pending_page_admissions;
            for (std::size_t i = 1; i < waiter.parts.size(); ++i) {
                if (!admit(waiter.parts[i])) admit_or_wait(std::move(waiter.parts[i]));
            }
        }
        submit_queued();
    }

    void submit_queued() {
        if (device_busy_ || !device_credits_.available()) return;
        if (accepted_.size() - accepted_writes_ < flights_.size()) submit_reads();
        submit_writes();
    }

    void submit_reads() {
        std::vector<std::tuple<bool, std::uint64_t, Address>> queued;
        for (const auto& [page, flight] : flights_) {
            if (!flight.accepted) queued.emplace_back(background(flight.targets, page), flight.id, page);
        }
        // 先提交必需读，同级按页的准入顺序。尚未接收时，同页必需读可提升优先级。
        std::sort(queued.begin(), queued.end());
        for (const auto& [priority, id, page] : queued) {
            if (!device_credits_.available()) break;
            auto& flight = flights_.at(page);
            const auto ticket = *device_credits_.reserve(1, id);
            const auto status = device_->submit(id, page, now_);
            if (status != Submit::accepted) device_credits_.release(ticket);
            if (wait_for_device(status)) break;
            if (status != Submit::accepted) {
                schedule(now_, EventPhase::publish, [this, page] { finish_device(page, false); });
                flight.accepted = true;
                continue;
            }
            flight.accepted = true;
            account_read_accept(page, flight.targets.front(), ticket);
        }
    }

    void account_read_accept(Address page, Route route, CreditPool::Ticket ticket) {
        accepted_.emplace(ticket.owner, AcceptedRequest{page, false, ticket});
        ++counters_.hbf_submitted;
        account_sdk_concurrency();
        counters_.peak_device_reads = std::max(counters_.peak_device_reads,
                                               static_cast<std::uint32_t>(accepted_.size() - accepted_writes_));
        trace_sdk_credit("sdk_accept", route, page, ticket);
    }

    bool wait_for_device(Submit status) {
        if (status != Submit::busy) return false;
        ++counters_.sdk_busy;
        device_busy_ = true;
        return true;
    }

    void enqueue_tx(Direction direction, Address slot, std::function<void()> done) {
        if (config_.tx_in_hbm) enqueue_hbm(direction, Route::hbm, slot, page_bytes, std::move(done));
        else enqueue(sram_port(direction), Route::hbm, slot, page_bytes, std::move(done));
    }

    void start_writebacks() {
        while (!waiting_tx_.empty() && tx_used_ < config_.tx_capacity) {
            const auto target = waiting_tx_.front();
            waiting_tx_.pop_front();
            auto& write = writebacks_.at(target);
            write.tx_slot = tx_slots_.acquire(config_.tx_capacity / page_bytes);
            tx_used_ += page_bytes;
            counters_.peak_tx_bytes = std::max(counters_.peak_tx_bytes, tx_used_);
            read_writeback_source(target);
        }
    }

    void read_writeback_source(Address target) {
        auto& write=writebacks_.at(target);
        // A DMA read, like an ordinary fill, must wait for older dirty sectors.
        auto prior=dirty_writes_.lower_bound(write.source);
        if (prior!=dirty_writes_.end() && prior->first<write.source+page_bytes) {
            ++counters_.writeback_source_waits;
            prior->second.waiters.push_back([this,target] { read_writeback_source(target); });
            return;
        }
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
                    pump();
                });
            });
        });
    }

    void account_sdk_concurrency() {
        counters_.peak_sdk_transactions=std::max(counters_.peak_sdk_transactions,
                                                static_cast<std::uint32_t>(accepted_.size()));
        if (accepted_writes_ && accepted_.size()>accepted_writes_) ++counters_.sdk_mixed_admissions;
    }

    void submit_writes() {
        while (!device_busy_ && !ready_tx_.empty() && device_credits_.available()) {
            const auto target = ready_tx_.front();
            const auto id = new_request_id();
            const auto ticket = *device_credits_.reserve(1, id);
            const auto status = device_->submit_write(id, target, now_);
            if (status != Submit::accepted) device_credits_.release(ticket);
            if (wait_for_device(status)) break;
            ready_tx_.pop_front();
            if (status != Submit::accepted) {
                schedule(now_, EventPhase::publish, [this, target, id] { finish_writeback(target, id, false); });
                continue;
            }
            accepted_.emplace(id, AcceptedRequest{target, true, ticket});
            ++accepted_writes_;
            ++counters_.hbf_write_submitted;
            account_sdk_concurrency();
            trace_sdk_credit("sdk_write_accept", Route::hbm, target, ticket);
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
        schedule(now_, EventPhase::notify, [this, done = std::move(write.mapped().done), ok] { done(now_, ok); });
    }

    void trace_sdk_credit(const char* event, Route route, Address page, CreditPool::Ticket ticket) const {
        if (observer_) emit({now_, event, route, page, page_bytes, ticket.owner, {}, {},
                                  CreditTrace{CreditResource::sdk_transactions, ticket.id, device_credits_.used()}});
    }

    Time collect(Time bound) {
        auto completions = device_->advance(bound);
        std::sort(completions.begin(), completions.end(), [](auto a, auto b) {
            return std::tie(a.time, a.id) < std::tie(b.time, b.id);
        });
        for (const auto complete : completions) {
            if (complete.time < now_ || complete.time > bound || complete.time == no_deadline) {
                throw std::logic_error("Device completion outside the host event interval");
            }
            schedule(complete.time, EventPhase::publish, [this, complete] {
                const auto accepted = accepted_.extract(complete.id);
                if (accepted.empty()) throw std::logic_error("Completion of unknown Hybrid device request");
                const auto request = accepted.mapped();
                device_credits_.release(request.credit);
                trace_sdk_credit("sdk_credit_release",
                                 request.write ? Route::hbm : flights_.at(request.page).targets.front(),
                                 request.page, request.credit);
                last_retry_.reset();
                if (request.write) {
                    --accepted_writes_;
                    finish_writeback(request.page, complete.id, complete.ok);
                } else {
                    finish_device(request.page, complete.ok);
                }
            });
        }
        return completions.empty() ? no_deadline : completions.front().time;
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
                enqueue(hbf_return_, first, page, page_bytes, [this, page] {
                    auto arrived = returning_.extract(page);
                    update_shared_waiters(page);
                    for (const auto route : arrived.mapped()) fill(route, page);
                }, [this, page] { return background(returning_.at(page), page); });
            } else {
                update_shared_waiters(page);
                for (const auto route : completed.targets) fill(route, page);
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

    void fill(Route route, Address page) {
        auto& replica = replicas(route).at(page);
        replica.state = PageState::filling;
        const auto location = replica.location;
        const auto background_fill = [this, route, page] { return !replicas(route).at(page).required; };
        if (route == Route::direct) {
            counters_.lhb_write += page_bytes;
            auto ready = [this, route, page] { publish(route, page); };
            if (config_.lhb_in_hbm)
                enqueue_hbm(Direction::write, route, location.target_page, page_bytes,
                            std::move(ready), background_fill, location);
            else
                enqueue(sram_port(Direction::write), route, location.target_page, page_bytes,
                        std::move(ready), background_fill, location);
            return;
        }
        // staged 先写入中转 SRAM，再读出并填到 HBM 副本。
        counters_.rx_write += page_bytes;
        enqueue(rx_port(Direction::write), route, page, page_bytes, [this, route, page, background_fill, location] {
            trace("rx_filled", route, page, page_bytes, 0, location);
            counters_.rx_read += page_bytes;
            enqueue(rx_port(Direction::read), route, page, page_bytes, [this, route, page, background_fill, location] {
                counters_.hbm_replica_write += page_bytes;
                trace("hbm_replica_write_submit", route, page, page_bytes, 0, location);
                enqueue_hbm(Direction::write, route, location.target_page, page_bytes,
                        [this, route, page] { publish(route, page); },
                        background_fill, location);
            }, background_fill);
        }, background_fill);
    }

    bool background(const std::vector<Route>& targets, Address page) {
        return std::none_of(targets.begin(), targets.end(),
                            [this, page](Route route) { return replicas(route).at(page).required; });
    }

    Port& sram_port(Direction direction) {
        return direction == Direction::write && config_.sram_write ? sram_write_ : sram_;
    }

    Port& rx_port(Direction direction) { return config_.rx ? rx_ : sram_port(direction); }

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
    bool page_pump_pending_ = false;
    Counters counters_;
    CreditPool receive_credits_;
    CreditPool fill_credits_;
    CreditPool device_credits_;
    bool bulk_drain_=false;
    // Non-owning tails are usable only for a strictly future publication
    // with an unchanged sequence stamp.
    struct {
        Time at=0;
        std::uint64_t stamp=0;
        PendingPool<L2Return>::Slot* last=nullptr;
    } return_tail_;
    struct {
        Time at=0;
        std::uint64_t stamp=0;
        HbmChannel* wire=nullptr;
        LocalSlot* data=nullptr;
    } local_tail_;
    PendingPool<L2Return> pending_returns_;
    PendingPool<LocalDelivery> pending_local_;
    PendingPool<Transfer> pending_channel_;
    ReplayFifo<L2Return> l2_returns_;
    ReplayFifo<PackedFill> fill_queue_;
    std::map<std::uint64_t, PendingAddress> address_requests_;
    std::deque<std::uint64_t> address_waiters_;
    bool address_pump_pending_ = false;
    Time now_ = 0;
    Time advance_limit_ = no_deadline;
    std::uint64_t sequence_ = 0, future_stamp_ = 0;
    std::uint64_t use_sequence_ = 0;
    std::uint64_t next_request_id_ = 1;
    std::uint64_t next_replica_generation_ = 1;
    std::uint64_t next_wait_order_ = 0;
    Address rx_used_ = 0;
    Address tx_used_ = 0;
    std::size_t accepted_writes_ = 0;
    bool device_busy_ = false;
    bool retry_scheduled_ = false;
    std::optional<Time> last_retry_;
    std::optional<EventOrder> last_event_;
    // 本地 HBM 与副本共用 HBM 端口，LHB 与中转区共用 SRAM 端口。
    struct DirtyWrite {
        unsigned pending = 0;
        std::vector<std::function<void()>> waiters;
    };
    std::map<Address, DirtyWrite> dirty_writes_;
    Time gpu_free_=0, gpu_interval_=0;
    Address gpu_width_=0, gpu_run_members_=0;
    Event gpu_head_{{no_deadline,0,EventPhase::publish},0,{}};
    ReplayFifo<GpuDelivery> gpu_deliveries_;
    Port hbm_, sram_, sram_write_, gpu_, rx_, hbf_return_;
    std::uint64_t offer_trace_id_ = 0;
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
    std::array<ReplayFifo<Event>,6> tick_queues_;
    unsigned tick_mask_ = 0;
    FutureEvents events_;
};

Memory::Memory(Config config, ReadDevice* device, Observer observer)
    : impl_(std::make_unique<Impl>(config, device, std::move(observer))) {}
Memory::~Memory() = default;

void Memory::register_source(Address base, Address bytes) { impl_->register_source(base, bytes); }
void Memory::read(Route route, Address address, Address bytes, Done done) {
    impl_->read(route, address, bytes, std::move(done));
}
std::uint64_t Memory::submit(AddressRequest request, AddressDelivery deliver, AddressDone done) {
    return impl_->submit(request, std::move(deliver), std::move(done));
}
bool Memory::cancel(std::uint64_t request) { return impl_->cancel(request); }
bool Memory::queue_fill(Route route, ReadSpan span, ReadFragment& ready) {
    return impl_->queue_fill(route,span,ready);
}
void Memory::schedule_l2_return(Time at, Route route, Address address, Address bytes, Done done) {
    impl_->schedule_l2_return(at,route,address,bytes,std::move(done));
}
void Memory::return_from_l2(Route route, Address address, Address bytes, Done done) {
    impl_->return_from_l2(route, address, bytes, std::move(done));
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
Prefetch Memory::try_prefetch(Route route, Address page, Done ready) {
    return impl_->try_prefetch(route, page, std::move(ready));
}
void Memory::replay_local_hbm_offer(AccessOperation operation, Address address, Address bytes, Done done) {
    impl_->replay_local_hbm_offer(operation,address,bytes,std::move(done));
}

void Memory::write_local(Address address, Address bytes, Done done) {
    impl_->write_local(address, bytes, std::move(done));
}

void Memory::write_l2_sector(Address address, Done done) {
    impl_->write_l2_sector(address, std::move(done));
}
void Memory::writeback_page(Address hbm_source, Address hbf_target, Done done) {
    impl_->writeback_page(hbm_source, hbf_target, std::move(done));
}
void Memory::schedule(Time at, std::function<void()> action) { impl_->schedule(at, std::move(action)); }
void Memory::schedule(Time at, EventPhase phase, std::function<void()> action) {
    impl_->schedule(at, phase, std::move(action));
}
bool Memory::schedule_or_join(std::uint64_t& previous,std::function<void()> arbitrate) {
    return impl_->schedule_or_join(previous,std::move(arbitrate));
}
bool Memory::enter_idle_arbitration() { return impl_->enter_idle_arbitration(); }
bool Memory::quiet_through(Time through) const { return impl_->quiet_through(through); }
void Memory::run(Time deadline) { impl_->run(deadline); }
void Memory::drain_gpu(const std::function<bool()>& retired) { impl_->run(no_deadline,retired); }
void Memory::release_source_page(Address page) { impl_->release_source_page(page); }
void Memory::run_until(const std::function<bool()>& completed) { impl_->run_until(completed); }
Time Memory::now() const { return impl_->now(); }
const Counters& Memory::counters() const { return impl_->counters(); }

}  // namespace hbf_hybrid
