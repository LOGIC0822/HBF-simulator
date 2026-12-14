#pragma once

#include "memory.hpp"
#include "gpu_memory_issue.hpp"
#include "prefetch.hpp"
#include "supply.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

namespace hbf_hybrid {

enum class CachePolicy { cached, bypass, lookup_only, streaming };

struct GpuAccess {
    Route route;
    Address address;
    Address span_bytes;
    unsigned spans = 1;
    Address stride = 0;
    CachePolicy cache = CachePolicy::cached;
    RequestIdentity identity{};
    std::optional<GpuIssueSource> issue_source{};

    Address bytes() const { return span_bytes * spans; }

    bool valid() const {
        constexpr auto max = std::numeric_limits<Address>::max();
        if (!span_bytes || !spans || span_bytes > max - address) return false;
        return spans == 1 ||
               (stride >= span_bytes && stride <= (max - address - span_bytes) / (spans - 1));
    }

    bool operator==(const GpuAccess& other) const {
        return route == other.route && address == other.address && span_bytes == other.span_bytes &&
               spans == other.spans && stride == other.stride && cache == other.cache;
    }
};

// GPU 侧按 L2 缺失提交。供数侧将行片段路由到对应的资源。
class GpuReplaySupply final : public gpu_replay::Supply {
public:
    using Observer = Memory::Observer;
    using ReadDone = std::function<void(double, bool, std::vector<ReplicaLocation>)>;
    using LocalWrite = std::function<void(Address, Address)>;
    using Store = std::function<void(Address, Address, Done)>;

    GpuReplaySupply(Config config, ReadDevice* device, Route weight_route, Address a_bytes,
                    Address b_bytes, Observer observer, Address c_bytes = 0, bool phased_core = false)
        : memory(config, device, observer), prefetch_(memory), local_limit(config.hbm_local_bytes), weight_route(weight_route),
          a_bytes(a_bytes), b_bytes(b_bytes), c_bytes(c_bytes ? c_bytes : a_bytes),
          trace(std::move(observer)), phased_core_(phased_core) {
        if (device && b_bytes) memory.register_source(0, b_bytes);
    }

    static Time ticks(double ns) {
        const auto fs = std::round(static_cast<long double>(ns) * fs_per_ns);
        if (!(fs >= 0 && fs < no_deadline)) throw std::invalid_argument("Invalid GPU event time");
        return static_cast<Time>(fs);
    }

    double now() const override { return ns(memory.now()); }
    Time now_fs() const { return memory.now(); }
    bool phased_core() const { return phased_core_; }
    bool schedule_or_join(std::uint64_t& previous,std::function<void()> arbitrate) {
        return memory.schedule_or_join(previous,std::move(arbitrate));
    }
    bool enter_idle_arbitration() { return memory.enter_idle_arbitration(); }
    bool quiet_through(Time through) const { return memory.quiet_through(through); }
    void schedule_fs(Time time, EventPhase phase, std::function<void()> event) {
        memory.schedule(time, phase, std::move(event));
    }

    void emit(const TraceEvent& event) const { if (trace) trace(event); }

    void read_fill(Route route, ReadSpan range, Memory::ReadFragment ready, std::vector<ReadSpan> valid_ranges = {},
                   RequestIdentity identity = {}) {
        if (valid_ranges.empty() && memory.queue_fill(route, range, ready)) return;
        auto replica = std::make_shared<std::optional<ReplicaLocation>>();
        memory.submit({route, AccessOperation::read, range.address, range.address, range.bytes, identity, std::move(valid_ranges),
                       ReadEndpoint::l2_fill},
            [replica](const AddressFragment& fragment, Time) { *replica = fragment.replica; },
            [range, ready = std::move(ready), replica](Time at, RequestStatus status) {
                ready(range, at, status == RequestStatus::completed, *replica);
            });
    }

    bool tracing() const { return bool(trace); }
    void schedule_l2_return(Time at, Route route, ReadSpan span, Memory::Done done) {
        memory.schedule_l2_return(at,route,span.address,span.bytes,std::move(done));
    }

    void return_l2(Route route, Address address, Address bytes, Event ready) {
        memory.return_from_l2(route, address, bytes, [ready = std::move(ready)](Time at, bool ok) {
            if (!ok) throw std::runtime_error("L2 return failed");
            ready(ns(at));
        });
    }
    void set_hbm_gpu_return_rate(double bytes_per_ns) { memory.set_hbm_gpu_return_rate(bytes_per_ns); }

    void schedule(double time, Event event) override {
        // A callback's double timestamp can round below its exact tick on a long timeline.
        const auto at = time == now() ? now_fs() : ticks(time);
        memory.schedule(at, [this, event = std::move(event)] {
            event(ns(memory.now()));
        });
    }

    void run_until(const std::function<bool()>& completed) override {
        memory.run_until(completed);
    }

    void drain() { memory.run(); }
    void drain_gpu(const std::function<bool()>& retired) { memory.drain_gpu(retired); }
    void release_source_page(Address page) { memory.release_source_page(page); }
    void advance_to(Time time) { memory.run(time); }
    void advance_by(Time duration) {
        if (duration >= no_deadline - now_fs()) throw std::overflow_error("GPU event time overflow");
        advance_to(now_fs() + duration);
    }

    void prepare_weights(unsigned pages, double lead_ns) {
        if (weight_route != Route::staged || pages > b_bytes / page_bytes)
            throw std::invalid_argument("Invalid staged weight preparation range");
        for (unsigned index = 0; index < pages; ++index) {
            memory.prepare_staged(static_cast<Address>(index) * page_bytes, [](Time, bool ok) {
                if (!ok) throw std::runtime_error("Staged weight preparation failed");
            });
        }
        if (lead_ns > 0) memory.run(ticks(lead_ns));
    }

    PrefetchScheduler& prefetch_scheduler() { return prefetch_; }

    void select_launch(unsigned index) { local_base = b_bytes + (a_bytes + c_bytes) * index; }

    void select_weight(Address base, Route route) {
        weight_base = base;
        selected_route = route;
    }

    void select_weight(Address base, bool remote) {
        select_weight(base, remote ? weight_route : Route::hbm);
    }

    Address address_of(const gpu_replay::Access& access) const {
        using gpu_replay::Tensor;
        if (access.tensor == Tensor::a) return local_base + access.offset;
        if (access.tensor == Tensor::c) return local_base + a_bytes + access.offset;
        return weight_base + access.offset;
    }

    GpuAccess access_of(const gpu_replay::Access& access) const {
        const auto route = access.tensor == gpu_replay::Tensor::b ? selected_route : Route::hbm;
        return {route, address_of(access), access.bytes_per_row, access.rows, access.rows > 1 ? access.stride : 0};
    }

    std::optional<ReplicaLocation> ready_replica(Route route, Address source_page) const {
        return memory.ready_replica(route, source_page);
    }

    void set_replica_evicted(Memory::ReplicaEvicted callback) {
        memory.set_replica_evicted(std::move(callback));
    }

    void set_local_write(LocalWrite callback) { local_write = std::move(callback); }
    void writeback_page(Address source,Address target,Memory::Done done) {
        memory.writeback_page(source,target,std::move(done));
    }
    void register_source(Address base, Address bytes) { memory.register_source(base, bytes); }

    void read_access(GpuAccess access, ReadDone done) {
        if (!access.valid() || !done) {
            throw std::invalid_argument("Invalid GPU read spans");
        }
        std::vector<ReadSpan> ranges;
        ranges.reserve(access.spans);
        for (unsigned row = 0; row < access.spans; ++row)
            ranges.push_back({access.address + access.stride * row, access.span_bytes});
        if (phased_core_ && access.cache == CachePolicy::bypass &&
            (access.route == Route::hbm || access.spans == 1)) {
            const auto base = ranges.front().address;
            const auto extent = ranges.back().address + ranges.back().bytes - base;
            if (access.spans == 1 || access.stride == access.span_bytes) ranges.clear();
            else for (auto& range : ranges) range.address -= base;
            memory.submit({access.route, AccessOperation::read, base, base, extent, access.identity, std::move(ranges)},
                          [](const AddressFragment&, Time) {},
                          [done = std::move(done)](Time at, RequestStatus status) {
                              done(ns(at), status == RequestStatus::completed, {});
                          });
            return;
        }
        read_ranges(access.route, std::move(ranges), std::move(done));
    }

    void read_ranges(Route route, std::vector<ReadSpan> ranges, ReadDone done) {
        memory.read_ranges(route, std::move(ranges),
            [done = std::move(done)](Time at, bool ok, auto locations) { done(ns(at), ok, std::move(locations)); });
    }

    void read_fragments(Route route, std::vector<ReadSpan> ranges, Memory::ReadFragment ready) {
        memory.read_ranges(route, std::move(ranges), {}, std::move(ready));
    }

    void read_local(Address address, Address bytes, Done done) {
        read_range(Route::hbm, address, bytes, std::move(done));
    }

    void read_selected_weight(Address address, Address bytes, Done done) {
        read_range(selected_route, address, bytes, std::move(done));
    }

    void write_local(Address address, Address bytes, Done done) {
        if (gpu_store) {
            if (!bytes || address >= local_limit || bytes > local_limit - address || !done)
                throw std::invalid_argument("Invalid GPU L2 store");
            gpu_store(address, bytes, std::move(done));
            return;
        }
        memory.write_local(address, bytes, [this, address, bytes, done = std::move(done)](Time at, bool ok) {
            if (ok && local_write) local_write(address, bytes);
            done(ns(at), ok);
        });
    }

    void set_gpu_store(Store store) { gpu_store = std::move(store); }
    void write_l2_sector(Address address, Memory::Done done = {}) {
        memory.write_l2_sector(address, std::move(done));
    }

    void read(const gpu_replay::Access& access, Done done) override {
        const auto request = access_of(access);
        if (trace) trace({memory.now(), "gpu_read_submit", request.route, request.address, request.bytes(), access.id});
        read_access(request, [this, request, id = access.id, done = std::move(done)](double at, bool ok, auto) {
            if (trace) trace({ticks(at), "gpu_read_complete", request.route, request.address, request.bytes(), id});
            done(at, ok);
        });
    }

    void write(const gpu_replay::Access& access, Done done) override {
        if (access.tensor != gpu_replay::Tensor::c) throw std::logic_error("GPU write must target C");
        submit_write(access, std::move(done));
    }

    const Counters& counters() const { return memory.counters(); }

private:
    static double ns(Time time) { return static_cast<double>(time) / fs_per_ns; }

    void read_range(Route route, Address address, Address bytes, Done done) {
        read_access({route, address, bytes, 1, 0, CachePolicy::bypass},
                    [done = std::move(done)](double at, bool ok, auto) { done(at, ok); });
    }

    void submit_write(const gpu_replay::Access& access, Done done) {
        const auto route = Route::hbm;
        const auto first = address_of(access);
        const auto count = access.rows;
        const Address total_bytes = static_cast<Address>(count) * access.bytes_per_row;
        if (trace) trace({memory.now(), "gpu_write_submit", route, first, total_bytes, access.id});
        struct Join {
            unsigned remaining;
            bool ok;
            Done done;
        };
        auto join = std::make_shared<Join>(Join{count, true, std::move(done)});
        const auto finish = [this, join, access, route, first, total_bytes](double time, bool ok) {
            join->ok &= ok;
            if (--join->remaining != 0) return;
            if (trace) trace({ticks(time), "gpu_write_complete", route, first, total_bytes, access.id});
            join->done(time, join->ok);
        };
        for (unsigned row = 0; row < count; ++row) {
            const Address address = first + static_cast<Address>(row) * access.stride;
            write_local(address, access.bytes_per_row, finish);
        }
    }

    Memory memory;
    PrefetchScheduler prefetch_;
    Address local_limit;
    Route weight_route;
    Address a_bytes;
    Address b_bytes;
    Address c_bytes;
    Address local_base = b_bytes;
    Address weight_base = 0;
    Route selected_route = weight_route;
    Observer trace;
    LocalWrite local_write;
    Store gpu_store;
    bool phased_core_;
};

}  // namespace hbf_hybrid
