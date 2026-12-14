#include "gpu_cta.hpp"
#include "systemc_device.hpp"

#include <fstream>
#include <systemc>
#include <string_view>

using namespace hbf_hybrid;

namespace {

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

Config config() {
    Config cfg{};
    cfg.hbm = {32, 7};
    cfg.sram = {256, 0};
    cfg.gpu_return = {32, 0, 1};
    cfg.hbm_local_bytes = 16 * page_bytes;
    cfg.hbm_capacity = cfg.hbm_local_bytes + page_bytes;
    cfg.rx_capacity = page_bytes;
    cfg.lhb_capacity = page_bytes;
    cfg.sram_capacity = 2 * page_bytes;
    cfg.device_credits = 2;
    cfg.address_receive_bytes = 2 * page_bytes;
    cfg.sdk_accept_before_eviction = true;
    return cfg;
}

void competing_returns(const Memory::Observer& trace) {
    unsigned active = 0;
    unsigned wire_transfers = 0;
    bool filled = false, returned = false, bypass = false;
    Memory m(config(), nullptr, [&](const auto& event) {
        trace(event);
        const std::string_view kind(event.event);
        if (kind == "gpu_return_start") check(++active == 1, "Shared return port granted overlapping service");
        if (kind == "gpu_return_end") {
            check(active-- == 1, "An unstarted return completed");
            ++wire_transfers;
        }
    });
    m.submit({Route::hbm, AccessOperation::read, 0x1000, 64, 32, {}, {}, ReadEndpoint::l2_fill},
             [&](const AddressFragment&, Time) {
                 check(!filled && wire_transfers <= 1, "Fill already traversed GPU return");
                 filled = true;
                 m.return_from_l2(Route::hbm, 0x1000, 32, [&](Time, bool ok) { returned = ok; });
             }, [](Time, RequestStatus status) {
                 check(status == RequestStatus::completed, "L2 fill request failed");
             });
    m.submit({Route::hbm, AccessOperation::read, 0x1080, 128, 32}, [&](const auto&, Time) { bypass = true; },
             [](Time, RequestStatus status) { check(status == RequestStatus::completed, "Bypass failed"); });
    m.run();
    check(filled && returned && bypass && !active && wire_transfers == 2 &&
          m.counters().hbm_local_read == 64 && m.counters().gpu_return == 64,
          "Fill and GPU return accounting overlap");
}

void policies(const Memory::Observer& trace) {
    GpuReplaySupply supply(config(), nullptr, Route::hbm, 1, 1, trace, 0, true);
    GpuL2 cache(64, 1, 64, supply, false, false, true, {}, 0, false, {std::nullopt, false, 1});
    GpuCacheStats stats{};
    auto read = [&](Address address, CachePolicy policy) {
        bool done = false;
        cache.read({Route::hbm, address, 32, 1, 0, policy}, false, stats, [&](double) { done = true; });
        supply.run_until([&] { return done; });
    };
    read(0, CachePolicy::lookup_only);
    check(cache.resident_bytes() == 0, "Lookup-only miss allocated");
    read(32, CachePolicy::cached);
    read(64, CachePolicy::streaming);
    read(96, CachePolicy::cached);
    const auto before = supply.counters().hbm_local_read;
    read(32, CachePolicy::lookup_only);
    check(supply.counters().hbm_local_read == before, "Streaming line evicted the regular line first");
    read(32, CachePolicy::bypass);
    check(supply.counters().hbm_local_read == before + 32 && stats.bypass_bytes == 32,
          "Bypass used cached data");
    unsigned done = 0;
    cache.read({Route::hbm, 128, 32}, false, stats, [&](double) { ++done; });
    cache.read({Route::hbm, 128, 32, 1, 0, CachePolicy::lookup_only}, false, stats, [&](double) { ++done; });
    cache.read({Route::hbm, 192, 32}, false, stats, [&](double) { ++done; });
    const auto cold = supply.counters().hbm_local_read;
    supply.drain();
    check(done == 3 && cache.peak_fills() == 1 && stats.merged >= 32 &&
          supply.counters().hbm_local_read == cold + 64,
          "A full fill window did not merge or resume waiting work");
}

void reader_backpressure(const Memory::Observer& trace) {
    auto cfg = config();
    cfg.hbm.propagation = 100 * fs_per_ns;
    GpuReplaySupply supply(cfg, nullptr, Route::hbm, 1, 1, trace, 0, true);
    GpuL2 cache(page_bytes, 1, 256, supply, false, false, true, {}, 0, false,
                {std::nullopt, false, 1, 2});
    cache.prime({Route::hbm, 64, 32});
    GpuCacheStats stats{};
    std::array<Time, 5> end{};
    const std::array<Address, 5> addresses{0, 0, 0, 32, 64};
    for (unsigned i = 0; i < addresses.size(); ++i)
        cache.read({Route::hbm, addresses[i], 32}, false, stats, [&, i](double) {
            end[i] = supply.now_fs();
            trace({end[i], "l2_reader_ready", Route::hbm, addresses[i], 32, i});
        });
    supply.drain();
    check(cache.peak_fills() == 1 && cache.peak_fill_readers() == 2 && cache.reader_retries() == 1,
          "L2 accepted more readers than allowed or did not retry a blocked read");
    check(end[4] && end[4] < end[0] && end[0] <= end[2] && end[0] < end[3],
          "A full fill queue blocked an independent hot hit or violated fill readiness");
    check(stats.request_sectors == 5 && stats.lookup_miss_sectors == 3 && stats.merged == 32 &&
          supply.counters().hbm_local_read == 64 && supply.counters().gpu_return == 160,
          "L2 retry changed the logical or physical byte ledger");
}

void descriptor_backpressure(const Memory::Observer& trace) {
    auto cfg = config();
    cfg.hbm.propagation = 20 * fs_per_ns;
    GpuReplaySupply supply(cfg, nullptr, Route::hbm, 1, 1, trace, 0, true);
    GpuL2 cache(page_bytes, 1, 256, supply, false, false, true, {}, 0, false,
                {std::nullopt, false, 1, 2, 1});
    // A single sector has two noncontiguous missing masks.
    cache.prime({Route::hbm, 8, 8});
    cache.prime({Route::hbm, 24, 8});
    cache.prime({Route::hbm, 512, 32});
    GpuCacheStats stats{};
    Time full = 0, hot = 0;
    cache.read({Route::hbm, 0, 32, 4, 64}, false, stats, [&](double) {
        full = supply.now_fs();
        trace({full, "l2_large_read_done", Route::hbm, 0, 128, 0});
    });
    cache.read({Route::hbm, 512, 32}, false, stats, [&](double) {
        hot = supply.now_fs();
        trace({hot, "l2_hot_done", Route::hbm, 512, 32, 0});
    });
    supply.drain();
    check(hot && hot < full && cache.peak_descriptors() == 1 && !cache.descriptors_in_use() &&
          cache.descriptor_retries() == 3 && stats.request_sectors == 5 && stats.new_hbm_sectors == 4 &&
          supply.counters().hbm_local_read == 112 && supply.counters().gpu_return == 160,
          "L2 did not retain and resume a partially accepted descriptor");
}

void targeted_descriptor_wake(const Memory::Observer& trace) {
    auto cfg = config();
    cfg.hbm.propagation = 80 * fs_per_ns;
    GpuReplaySupply supply(cfg, nullptr, Route::hbm, 1, 1, trace, 0, true);
    GpuL2 cache(page_bytes, 1, 256, supply, false, false, true, {}, 0, false,
                {std::nullopt, false, 1, 2, 1});
    GpuCacheStats stats{};
    constexpr unsigned total = 32;
    std::array<Time, total> end{};
    const auto read = [&](unsigned id, Address address) {
        cache.read({Route::hbm, address, 32}, false, stats, [&, id, address](double) {
            end[id] = supply.now_fs();
            trace({end[id], "l2_targeted_done", Route::hbm, address, 32, id});
        });
    };
    read(0, 0);
    read(1, 64);
    read(2, 128);
    read(3, 64);  // Can join fill 1 while unrelated fill 2 is still queued.
    read(4, 192); // Becomes warm while the only descriptor is still occupied.
    for (unsigned id = 5; id < total; ++id) read(id, id * 64);
    supply.schedule_fs(5 * fs_per_ns, EventPhase::notify, [&] { cache.prime({Route::hbm, 192, 32}); });
    supply.drain();
    check(end[4] && end[4] < end[0] && end[0] < end[1] && end[1] <= end[3] && end[3] < end[2],
          "Targeted wake did not advance a hit or merge ahead of unrelated misses");
    check(std::is_sorted(end.begin() + 5, end.end()) && end.back() > end[2] &&
          cache.peak_descriptors() == 1 && !cache.descriptors_in_use() &&
          cache.descriptor_retries() == total - 1 && cache.descriptor_credit_wakes() == total - 3 &&
          cache.descriptor_address_wakes() == 2 && supply.counters().hbm_local_read == (total - 2) * 32,
          "A descriptor release broadcast to unrelated waiters or changed useful bytes");
}

void targeted_reader_wake(const Memory::Observer& trace) {
    auto cfg = config();
    cfg.hbm.propagation = 40 * fs_per_ns;
    GpuReplaySupply supply(cfg, nullptr, Route::hbm, 1, 1, trace, 0, true);
    GpuL2 cache(page_bytes, 1, 256, supply, false, false, true, {}, 0, false,
                {std::nullopt, false, 1, 2, 1});
    GpuCacheStats stats{};
    const auto cancel = cache.read_tracked({Route::hbm, 0, 32}, stats, [](Time, RequestStatus status) {
        check(status == RequestStatus::cancelled, "A detached reader unexpectedly completed");
    });
    unsigned completed = 0;
    for (unsigned n = 0; n < 5; ++n)
        cache.read({Route::hbm, 0, 32}, false, stats, [&](double) { ++completed; });
    supply.schedule_fs(5 * fs_per_ns, EventPhase::notify, [&] {
        check(cache.cancel_read(cancel), "Could not free one reader slot");
    });
    supply.drain();
    check(completed == 5 && cache.reader_retries() == 4 && stats.merged == 64 &&
          supply.counters().hbm_local_read == 32 && supply.counters().gpu_return == 5 * 32,
          "Freeing one active reader slot woke excess waiters");
}

void partial_l2_delivery(const Memory::Observer& trace) {
    auto cfg = config();
    cfg.hbm.propagation = 40 * fs_per_ns;
    Time hot_return = 0, cold_fill = 0;
    GpuReplaySupply supply(cfg, nullptr, Route::hbm, 1, 1, [&](const TraceEvent& event) {
        trace(event);
        const std::string_view kind(event.event);
        if (kind == "l2_receiver_accept" && event.address == 0) hot_return = event.time;
        if (kind == "address_l2_fill") cold_fill = event.time;
    }, 0, true);
    GpuL2Geometry geometry{2, 16, 0x122000};
    geometry.a100_slices = true;
    GpuL2 cache(40ULL << 20, 1, 800, supply, false, false, true, geometry, 0, false,
                {std::nullopt, true, 1, 2, 1});
    cache.prime({Route::hbm, 0, 32});
    GpuCacheStats stats{};
    Time done = 0;
    cache.read({Route::hbm, 0, 32, 2, 64}, false, stats, [&](double) { done = supply.now_fs(); });
    supply.drain();
    check(hot_return && hot_return < cold_fill && cold_fill < done && !cache.descriptors_in_use() &&
          supply.counters().hbm_local_read == 32 && supply.counters().gpu_return == 64,
          "Ready portion of one L2 access waited for its cold portion");
}

void cancelled_readers(const Memory::Observer& trace) {
    auto cfg = config();
    cfg.hbm.propagation = 20 * fs_per_ns;
    GpuReplaySupply supply(cfg, nullptr, Route::hbm, 1, 1, trace, 0, true);
    GpuL2 cache(page_bytes, 1, 256, supply, false, false, true, {}, 0, false,
                {std::nullopt, false, 1, 2, 2});
    GpuCacheStats stats{};
    std::array<std::optional<RequestStatus>, 4> status{};
    std::array<Time, 4> terminal{};
    const auto submit = [&](unsigned i, Address address) {
        return cache.read_tracked({Route::hbm, address, 32}, stats, [&, i, address](Time at, RequestStatus result) {
            check(!status[i], "L2 published multiple terminals");
            status[i] = result;
            terminal[i] = at;
            trace({at, "l2_receipt_terminal", Route::hbm, address, unsigned(result), i});
        });
    };
    const auto first = submit(0, 0);
    submit(1, 0);
    const auto queued = submit(2, 64);
    const auto blocked = submit(3, 128);
    const Time cancel_at = 5 * fs_per_ns;
    supply.schedule_fs(cancel_at, EventPhase::notify, [&] {
        check(cache.cancel_read(blocked) && cache.cancel_read(queued) && cache.cancel_read(first) &&
              !cache.cancel_read(first), "Cancel must clear a receipt exactly once");
    });
    supply.drain();
    check(status[0] == RequestStatus::cancelled && status[1] == RequestStatus::completed &&
          status[2] == RequestStatus::cancelled && status[3] == RequestStatus::cancelled &&
          terminal[0] == cancel_at && terminal[2] == cancel_at && terminal[3] == cancel_at &&
          cache.peak_descriptors() == 2 && cache.descriptor_retries() >= 1 &&
          !cache.descriptors_in_use() && supply.counters().hbm_local_read == 32 && supply.counters().gpu_return == 32,
          "Cancellation affected live readers or admitted a cancelled fill");

    // The final reader leaves after the physical read was accepted. Its
    // terminal awaits fill drain, and no data is delivered to the consumer.
    const auto last = cache.read_tracked({Route::hbm, 96, 32}, stats, [&](Time at, RequestStatus result) {
        status[0] = result;
        terminal[0] = at;
        trace({at, "l2_orphan_drained", Route::hbm, 96, 32, 0});
    });
    const auto later = supply.now_fs() + cancel_at;
    supply.schedule_fs(later, EventPhase::notify, [&] { check(cache.cancel_read(last), "In-flight cancel failed"); });
    supply.drain();
    check(status[0] == RequestStatus::cancelled && terminal[0] > later && !cache.descriptors_in_use() &&
          supply.counters().hbm_local_read == 64 && supply.counters().gpu_return == 32,
          "In-flight cancellation did not drain exactly once");
    bool retried = false;
    cache.read({Route::hbm, 96, 32}, false, stats, [&](double) { retried = true; });
    supply.drain();
    check(retried && supply.counters().hbm_local_read == 96, "An orphan fill incorrectly warmed the L2");
}

void cancellation_at_completion(const Memory::Observer& trace) {
    auto cfg = config();
    cfg.hbm.propagation = 20 * fs_per_ns;
    GpuReplaySupply supply(cfg, nullptr, Route::hbm, 1, 1, trace, 0, true);
    GpuL2 cache(page_bytes, 1, 256, supply, false, false, true, {}, 0, false,
                {std::nullopt, false, 1, 1, 1});
    GpuCacheStats stats{};
    unsigned terminals = 0;
    const auto id = cache.read_tracked({Route::hbm, 0, 32}, stats, [&](Time at, RequestStatus status) {
        check(status == RequestStatus::cancelled && at == 22 * fs_per_ns, "Unexpected same-tick terminal");
        ++terminals;
    });
    supply.schedule_fs(22 * fs_per_ns, EventPhase::notify, [&] { check(cache.cancel_read(id), "Same-tick cancel lost"); });
    supply.drain();
    check(terminals == 1 && !cache.resident_bytes() && !cache.descriptors_in_use() && !supply.counters().gpu_return,
          "Same-tick cancellation exposed data or leaked a descriptor");
}

void hbm_quantum(const Memory::Observer& trace, std::string_view mode) {
    auto cfg = config();
    cfg.hbm = {64, 7 * fs_per_ns};
    cfg.gpu_return = {};
    cfg.address_fragment_bytes = page_bytes;
    const auto turnaround = 8 * fs_per_ns;
    if (mode == "hbm-reference") {
        cfg.hbm_topology = HbmTopologyConfig{1, 256, 2, 2, 2, fs_per_ns, turnaround, turnaround, {}, true};
        cfg.hbm_topology->credit_until_completion = true;
    } else {
        cfg.hbm_channels = HbmChannelConfig{2, 256, turnaround, turnaround,
                                           mode == "hbm-quantum" ? Address{256} : Address{0}, 1};
    }
    Memory m(cfg, nullptr, trace);
    std::array<Time, 4> end{};
    const auto submit = [&](unsigned id, AccessOperation op, Address address, Address bytes) {
        m.submit({Route::hbm, op, address, address, bytes}, [](const auto&, Time) {},
                 [&, id, address, bytes](Time t, RequestStatus status) {
                     check(status == RequestStatus::completed, "Mixed HBM request failed");
                     end[id] = t;
                     trace({t, "hbm_fixture_done", Route::hbm, address, bytes, id});
                 });
    };
    submit(0, AccessOperation::read, 0, page_bytes);
    m.schedule(2 * fs_per_ns, [&] {
        submit(1, AccessOperation::read, 4 * page_bytes, 32);
        submit(2, AccessOperation::read, 4 * page_bytes + 256, 32);
        submit(3, AccessOperation::write, 5 * page_bytes, 64);
    });
    m.run();
    const auto& c = m.counters();
    check(std::all_of(end.begin(), end.end(), [](Time at) { return at != 0; }) &&
          c.hbm_local_read == page_bytes + 64 && c.hbm_local_write == 64,
          "Mixed HBM ledger or completion mismatch");
    if (mode != "hbm-reference")
        check(c.peak_fast_hbm_read_queue == 1 && c.peak_fast_hbm_write_queue == 1,
              "Fast HBM exceeded a one-entry directional queue");
    if (mode == "hbm-quantum")
        check(end[1] < end[0] && end[2] < end[0] && end[3] < end[0] && c.fast_hbm_direction_switches == 2,
              "Fast HBM did not yield its long read to both short reads and the write");
}

void slice_byte_credits(const Memory::Observer& trace) {
    // 64 B is in flight. A 128 B head blocks the next 64 B read. Cancelling
    // the head must release the descriptor and admit that read immediately.
    auto cfg=config();
    cfg.hbm.propagation=40*fs_per_ns;
    GpuReplaySupply supply(cfg,nullptr,Route::hbm,1,1,trace,0,true);
    GpuL2SliceTiming limits{std::nullopt,false,4,2,4};
    limits.fill_bytes_per_slice=128;
    GpuL2 cache(page_bytes,1,256,supply,false,false,true,{},0,false,limits);
    GpuCacheStats stats{};
    unsigned completed=0,cancelled=0;
    auto done=[&](double){ ++completed; };
    cache.read({Route::hbm,0,64},false,stats,done);
    auto id=cache.read_tracked({Route::hbm,128,128},stats,[&](Time,RequestStatus s) {
        check(s==RequestStatus::cancelled,"Cancelled fill reached HBM"); ++cancelled;
    });
    cache.read({Route::hbm,256,64},false,stats,done);
    supply.schedule_fs(5*fs_per_ns,EventPhase::notify,[&] {
        check(cache.peak_fills()==1 && cache.peak_fill_bytes()==64 &&
              cache.descriptors_in_use()==3,"Slice byte cap or FIFO bypassed");
        check(cache.cancel_read(id),"Could not cancel blocked head");
        check(cache.peak_fills()==2 && cache.peak_fill_bytes()==128,"Freed space was not reused");
    });
    supply.drain();
    check(cancelled==1 && completed==2 && !cache.descriptors_in_use() &&
          supply.counters().hbm_local_read==128,"Fill space leaked after cancellation");
    cache.read({Route::hbm,128,128},false,stats,done);
    supply.drain();
    check(completed==3 && supply.counters().hbm_local_read==256,"Fill bytes not reusable");
}

void cross_slice(const Memory::Observer& trace) {
    GpuReplaySupply supply(config(), nullptr, Route::hbm, 1, 1, trace, 0, true);
    GpuL2Geometry geometry{2, 16, 0x122000};
    geometry.a100_slices = true;
    GpuL2 cache(40ULL << 20, 1, 800, supply, false, false, true,
                geometry, 0, false, {std::nullopt, true, 1});
    GpuCacheStats stats{};
    unsigned delivered = 0;
    const auto done = [&](double) { ++delivered; };
    cache.read({Route::hbm, 0, 32}, false, stats, done, 1, 0);
    cache.read({Route::hbm, 0, 32}, false, stats, done, 1, 1);
    supply.drain();
    check(delivered == 2 && cache.peak_fills() == 1 && stats.merged == 32 &&
          supply.counters().hbm_local_read == 32 && supply.counters().gpu_return == 64,
          "Cross-slice lookup confused fill and consumer return bytes");
}

void compare_hbm_backends(const Memory::Observer& trace) {
    // Match logical work and service boundaries. A bundle of virtual channels
    // is an approximation to individually dispatched 32 B bursts.
    for (const auto detailed : {false, true}) {
        auto cfg = config();
        cfg.address_receive_bytes = page_bytes;
        cfg.gpu_return = {};
        if (detailed) {
            cfg.hbm_topology = HbmTopologyConfig{1, 256, 2, 2, 2, 1, 3, 3, {}, true};
            cfg.hbm_topology->credit_until_completion = true;
        } else {
            cfg.hbm_channels = HbmChannelConfig{2, 256, 3, 3};
        }
        Memory m(cfg, nullptr, trace);
        bool complete = false, short_done = false, visible = false;
        const auto read = [&](Address address, Address bytes, bool& end) {
            m.submit({Route::hbm, AccessOperation::read, address, address, bytes},
                     [](auto&, Time) {}, [&](Time, RequestStatus status) { end = status == RequestStatus::completed; });
        };
        read(0, 512, complete);
        m.schedule(2, [&] {
            read(256, 32, short_done);
            m.submit({Route::hbm, AccessOperation::write, 0, 0, 64}, [](auto&, Time) {},
                     [&](Time, RequestStatus status) { visible = status == RequestStatus::completed; });
        });
        m.run();
        const auto& counters = m.counters();
        check(complete && short_done && visible && counters.hbm_local_read == 544 &&
              counters.hbm_local_write == 64 && counters.gpu_return == 544, "HBM backend lost traffic or completion");
        if (detailed) check(counters.peak_hbm_read_queue <= 2 && counters.peak_hbm_write_queue <= 2,
                            "Reference HBM issued more than its finite queue");
    }
}

class BusyDevice final : public ReadDevice {
public:
    Address capacity() const override { return 4 * page_bytes; }
    Submit submit(std::uint64_t id, Address page, Time now) override {
        if (page && reject_next) return Submit::rejected;
        if (page && !blocked && busy_once) {
            blocked = true;
            ready_ = add_time(now, 10 * fs_per_ns);
            return Submit::busy;
        }
        completion = DeviceCompletion{id, add_time(now, 4), !(page && fail_next)};
        return Submit::accepted;
    }
    std::optional<Time> retry_at() override { return ready_; }
    std::vector<DeviceCompletion> advance(Time limit) override {
        if (ready_ && *ready_ <= limit) ready_.reset();
        if (!completion || completion->time > limit) return {};
        const auto result = *completion;
        completion.reset();
        return {result};
    }
    bool reject_next = false;
    bool fail_next = false;
    bool busy_once = true;

private:
    bool blocked = false;
    std::optional<Time> ready_;
    std::optional<DeviceCompletion> completion;
};

void l2_failed_fill(const Memory::Observer& trace) {
    auto cfg = config();
    cfg.device_credits = 1;
    BusyDevice device;
    device.busy_once = false;
    device.fail_next = true;
    GpuReplaySupply supply(cfg, &device, Route::direct, 1, 2 * page_bytes, trace, 0, true);
    GpuL2 cache(page_bytes, 1, 256, supply, false, false, true, {}, 0, false,
                {std::nullopt, false, 1, 2});
    GpuCacheStats stats{};
    unsigned done = 0;
    unsigned failed = 0;
    for (unsigned i = 0; i < 3; ++i)
        cache.read({Route::direct, page_bytes, 32}, false, stats, [&](double) { ++done; }, 1, -1, true,
                   [&](double) {
                       ++failed;
                       check(cache.resident_bytes() == 0, "Failed fill published stale data");
                       device.fail_next = false;
                   });
    supply.drain();
    check(done == 1 && failed == 2 && cache.reader_retries() == 1 && cache.peak_fill_readers() == 2 &&
          supply.counters().hbf_submitted == 2 && supply.counters().gpu_return == 32,
          "L2 failed fill did not release its waiters and retry the uncommitted read");
}

void cancelled_sdk_fill(const Memory::Observer& trace) {
    auto cfg = config();
    BusyDevice device;
    device.busy_once = false;
    GpuReplaySupply* active_supply = nullptr;
    GpuL2* active_cache = nullptr;
    std::uint64_t read = 0;
    Time accepted = 0, terminal = 0;
    auto observer = [&](const TraceEvent& event) {
        trace(event);
        if (std::string_view(event.event) != "sdk_accept") return;
        accepted = event.time;
        active_supply->schedule_fs(event.time + 1, EventPhase::notify, [&] {
            check(active_cache->cancel_read(read), "Could not cancel L2 reader of accepted SDK request");
        });
    };
    GpuReplaySupply supply(cfg, &device, Route::direct, 1, page_bytes, observer, 0, true);
    GpuL2 cache(page_bytes, 1, 256, supply, false, false, true, {}, 0, false,
                {std::nullopt, false, 1, 1, 1});
    active_supply = &supply;
    active_cache = &cache;
    GpuCacheStats stats{};
    read = cache.read_tracked({Route::direct, 0, 32}, stats, [&](Time at, RequestStatus status) {
        check(status == RequestStatus::cancelled && !terminal, "Invalid SDK reader termination");
        terminal = at;
    });
    supply.drain();
    const auto& counters = supply.counters();
    check(accepted && terminal > accepted && counters.hbf_submitted == 1 && counters.hbf_read_bytes == page_bytes &&
          !counters.gpu_return && !cache.resident_bytes() && !cache.descriptors_in_use(),
          "Accepted SDK work did not drain without publishing to cancelled L2 consumer");
}

void actual_sdk_cancel(const Memory::Observer& trace, Route route) {
    SystemCDevice device;
    auto cfg = config();
    cfg.device_credits = 1;
    cfg.hbf_return = PortTiming{128, 9 * fs_per_ns, 1};
    GpuReplaySupply* active_supply = nullptr;
    GpuL2* active_cache = nullptr;
    std::uint64_t read = 0;
    Time accepted = 0, cancelled = 0, completed = 0, terminal = 0;
    unsigned accepted_count = 0, completed_count = 0;
    const auto observer = [&](const TraceEvent& event) {
        trace(event);
        const std::string_view kind(event.event);
        if (kind == "sdk_accept" && ++accepted_count == 1) {
            accepted = event.time;
            active_supply->schedule_fs(event.time + 1, EventPhase::notify, [&] {
                check(active_cache->cancel_read(read), "Real SDK consumer cancellation failed");
                cancelled = active_supply->now_fs();
                trace({cancelled, "l2_cancel_after_sdk_accept", route, 0, 32, read});
            });
        }
        if (kind == "sdk_complete" && ++completed_count == 1) completed = event.time;
    };
    GpuReplaySupply supply(cfg, &device, route, 1, 2 * page_bytes, observer, 0, true);
    GpuL2 cache(page_bytes, 1, 256, supply, false, false, true, {}, 0, false, {std::nullopt, false, 1, 1, 1});
    active_supply = &supply;
    active_cache = &cache;
    GpuCacheStats stats{};
    read = cache.read_tracked({route, 0, 32}, stats, [&](Time at, RequestStatus status) {
        check(status == RequestStatus::cancelled && !terminal, "Unexpected real SDK consumer terminal");
        terminal = at;
        trace({at, "l2_cancel_terminal", route, 0, 32, read});
    });
    supply.drain();
    check(accepted && cancelled > accepted && completed > cancelled && terminal >= completed &&
          accepted_count == 1 && completed_count == 1 && !cache.resident_bytes() &&
          !cache.descriptors_in_use() && !supply.counters().gpu_return,
          "Accepted SDK request did not drain cleanly");
    bool next_done = false;
    cache.read({route, page_bytes, 32}, false, stats, [&](double) { next_done = true; });
    supply.drain();
    const auto& c = supply.counters();
    check(next_done && accepted_count == 2 && completed_count == 2 && !cache.descriptors_in_use() &&
          c.hbf_read_bytes == 2 * page_bytes && c.gpu_return == 32,
          "SDK, destination or L2 credit remained occupied after drain");
}

void busy_replica(const Memory::Observer& trace) {
    BusyDevice device;
    Memory m(config(), &device, trace);
    m.register_source(0, 2 * page_bytes);
    unsigned completed = 0;
    auto read = [&](Address page) {
        m.submit({Route::direct, AccessOperation::read, page, page, 32, {}, {}, ReadEndpoint::l2_fill},
                 [](const auto&, Time) {}, [&](Time, RequestStatus status) {
                     check(status == RequestStatus::completed, "Direct replica read failed");
                     ++completed;
                 });
    };
    read(0);
    m.run();
    auto ready = m.ready_replica(Route::direct, 0);
    check(bool(ready), "Initial page was not published");
    read(page_bytes);
    m.schedule(add_time(m.now(), fs_per_ns), [&] {
        const auto old = m.ready_replica(Route::direct, 0);
        check(old && old->generation == ready->generation, "Busy prematurely evicted the previous valid page");
        read(0);
    });
    m.run();
    check(completed == 3 && m.counters().sdk_busy == 1 && m.counters().hbf_submitted == 2 &&
          m.counters().lhb_evictions == 1 && m.ready_replica(Route::direct, page_bytes),
          "Busy retry failed to preserve and then replace a victim");
}

void hybrid_failure(const Memory::Observer& trace) {
    BusyDevice device;
    device.busy_once = false;
    Memory m(config(), &device, trace);
    m.register_source(0, 2 * page_bytes);
    unsigned completed = 0, failed = 0;
    const auto read = [&](Address page) {
        m.submit({Route::staged, AccessOperation::read, page, page, 32, {}, {}, ReadEndpoint::l2_fill},
                 [](const auto&, Time) {},
                 [&](Time, RequestStatus status) {
                     if (status == RequestStatus::completed) ++completed;
                     else if (status == RequestStatus::failed) ++failed;
                     else throw std::runtime_error("Unexpected cancellation");
                 });
    };
    read(0);
    m.run();
    const auto old = m.ready_replica(Route::staged, 0);
    check(bool(old), "Missing initial staged replica");

    device.reject_next = true;
    read(page_bytes);
    m.run();
    const auto retained = m.ready_replica(Route::staged, 0);
    check(failed == 1 && retained && retained->generation == old->generation &&
          !m.counters().hbm_evictions, "Rejected SDK read consumed the previous replica");
    device.reject_next = false;

    device.fail_next = true;
    read(page_bytes);
    m.run();
    check(failed == 2 && !m.ready_replica(Route::staged, page_bytes) &&
          m.counters().hbm_evictions == 1, "Failed fetch was published");
    device.fail_next = false;
    read(page_bytes);
    m.run();
    check(completed == 2 && m.counters().hbf_submitted == 3 &&
          m.counters().rx_write == 2 * page_bytes && m.ready_replica(Route::staged, page_bytes),
          "Retry after a failed SDK completion could not reuse RX and the replica slot");
}

void ctas(const Memory::Observer& trace) {
    unsigned active = 0, nodes = 0, grants = 0;
    Time start = 0;
    GpuReplaySupply supply(config(), nullptr, Route::hbm, 1, 1, [&](const auto& event) {
        trace(event);
        const std::string_view kind(event.event);
        if (kind == "cta_tensor_start") {
            check(++active == 1, "Two CTAs occupied the same SM Tensor service");
            start = event.time;
        }
        if (kind == "cta_tensor_cycles") {
            check(event.bytes == 16, "Eight HMMA instructions need sixteen SM cycles");
            ++grants;
        }
        if (kind == "cta_tensor_end")
            check(active-- == 1 && event.time - start == 16 * fs_per_ns, "Tensor grant exceeded its FLOP budget");
        if (kind == "cta_retire") ++nodes;
    }, 0, true);
    GpuL2 cache(16 * page_bytes, 1, 256, supply);
    GpuCacheStats stats{};
    DecodeCtaReplay replay(supply, cache, stats,
        {Route::hbm, 0, 128}, {Route::hbm, 1024, 512}, {Route::hbm, 8192, 8},
        {4, 64, 2, 16, 2, 1, 2, 2, 1, 8, 1'000'000'000});
    check(replay.run() == 8 && nodes == 4 && grants == 8 && !active, "CTA/Split-K case failed to drain");
    supply.drain();
    check(supply.counters().hbm_local_write == 16, "Both K partitions did not publish outputs");
}

void staged_hbm_competition(const Memory::Observer& trace) {
    BusyDevice device;
    device.busy_once = false;
    auto cfg = config();
    cfg.hbm = {64, 7 * fs_per_ns};
    cfg.hbm_channels = HbmChannelConfig{2, 256, 8 * fs_per_ns, 8 * fs_per_ns, 256, 2};
    cfg.gpu_return = {};
    Time staged_visible = 0, rx_release = 0;
    Memory memory(cfg, &device, [&](const TraceEvent& event) {
        trace(event);
        const std::string_view kind(event.event);
        if (kind == "hbm_replica_ready") staged_visible = event.time;
        if (kind == "rx_released") rx_release = event.time;
    });
    memory.register_source(0, page_bytes);
    std::array<Time, 3> end{};
    const auto read = [&](unsigned id, Route route, Address address, Address bytes) {
        memory.submit({route, AccessOperation::read, address, address, bytes, {}, {}, ReadEndpoint::l2_fill},
                      [](const auto&, Time) {}, [&, id, route, address, bytes](Time at, RequestStatus status) {
                          check(status == RequestStatus::completed, "HBM/Staged competition did not drain");
                          end[id] = at;
                          trace({at, "hbm_staged_fixture_done", route, address, bytes, id});
                      });
    };
    read(0, Route::hbm, 0, page_bytes);
    read(1, Route::staged, 0, 32);
    memory.schedule(18 * fs_per_ns, [&] { read(2, Route::hbm, 8 * page_bytes, 32); });
    memory.run();
    const auto& c = memory.counters();
    check(end[2] && end[2] < end[0] && staged_visible && rx_release == staged_visible && staged_visible < end[1],
          "HBM/Staged service, visibility or RX release order is invalid");
    check(c.hbm_local_read == page_bytes + 32 && c.hbm_replica_write == page_bytes &&
          c.hbm_replica_read == 32 && c.hbf_submitted == 1 && c.fast_hbm_direction_switches > 0 &&
          c.peak_rx_bytes == page_bytes, "HBM/Staged traffic or RX accounting failed");
}

void matched_hbm(const Memory::Observer& trace) {
    for (const bool staged : {false, true}) {
        std::array<Time, 4> baseline{};
        Address baseline_grants = 0;
        for (const auto maximum : {1U, 8U}) {
            auto cfg = config();
            cfg.hbm = {64, 7 * fs_per_ns};
            cfg.gpu_return = {};
            cfg.hbm_topology = HbmTopologyConfig{1, 256, 16, 16, 4, fs_per_ns, 8 * fs_per_ns,
                                                 8 * fs_per_ns, {{0, 4 * page_bytes, 0, 1}}, false};
            cfg.hbm_topology->credit_until_completion = true;
            cfg.hbm_topology->max_contiguous_bursts = maximum;
            BusyDevice device;
            device.busy_once = false;
            Memory memory(cfg, staged ? &device : nullptr, trace);
            if (staged) memory.register_source(0, page_bytes);
            std::array<Time, 4> end{};
            const auto access = [&](unsigned id, Route route, AccessOperation op, Address address, Address bytes) {
                memory.submit({route, op, address, address, bytes, {}, {}, ReadEndpoint::l2_fill},
                              [](const auto&, Time) {}, [&, id](Time at, RequestStatus status) {
                                  check(status == RequestStatus::completed, "Matched HBM request did not complete");
                                  end[id] = at;
                              });
            };
            access(0, Route::hbm, AccessOperation::read, 0, 4 * page_bytes);
            const auto inject = [&] {
                access(1, Route::hbm, AccessOperation::read, page_bytes, 32);
                access(2, Route::hbm, AccessOperation::read, 8 * page_bytes + 256, 32);
                access(3, staged ? Route::staged : Route::hbm,
                       staged ? AccessOperation::read : AccessOperation::write, staged ? 0 : 2 * page_bytes, 64);
            };
            // Also test an external submission at a finite simulation boundary.
            memory.run(3 * fs_per_ns);
            inject();
            memory.run();
            const auto& c = memory.counters();
            check(c.hbm_local_read == 4 * page_bytes + 64 &&
                  c.hbm_local_write == (staged ? 0 : 64) && c.hbm_replica_write == (staged ? page_bytes : 0),
                  "Matched HBM moved the wrong bytes");
            if (maximum == 1) {
                baseline = end;
                baseline_grants = c.hbm_topology_grants;
            } else {
                check(end == baseline && c.hbm_topology_grants < baseline_grants, "HBM aggregation changed completion");
            }
            for (unsigned i = 0; i < end.size(); ++i)
                trace({end[i], staged ? "hbm_match_staged_done" : "hbm_match_mixed_done",
                       Route::hbm, i, maximum, i});
            trace({memory.now(), staged ? "hbm_match_staged_grants" : "hbm_match_mixed_grants",
                   Route::hbm, maximum, c.hbm_topology_grants, c.hbm_read_bursts + c.hbm_write_bursts});
        }
    }
}

void hbm_matched_sweep(const Memory::Observer& trace) {
    constexpr unsigned requests = 16;
    for (unsigned depth : {1U, 4U, 16U}) {
        for (unsigned writes : {0U, 1U, 3U}) {
            std::array<Time, requests> baseline{};
            Address expected_reads = 0, expected_writes = 0;
            for (unsigned maximum : {1U, 8U}) {
                auto cfg = config();
                cfg.hbm = {64, 7 * fs_per_ns};
                cfg.gpu_return = {};
                cfg.hbm_topology = HbmTopologyConfig{2, 256, depth, depth, 3, fs_per_ns,
                    4 * fs_per_ns, 8 * fs_per_ns, {{0, 8192, 0, 1}}, false};
                cfg.hbm_topology->credit_until_completion = true;
                cfg.hbm_topology->max_contiguous_bursts = maximum;
                Memory memory(cfg, nullptr);
                std::array<Time, requests> completion{};
                for (unsigned n = 0; n < requests; ++n) {
                    const auto when = Time(n < 2 ? 0 : 3 * n + (n % 4) * 10) * fs_per_ns;
                    memory.schedule(when, [&, n] {
                        const auto op = n && n % 4 < writes ? AccessOperation::write : AccessOperation::read;
                        const Address offset = n == 0 ? 0 : (n * 2137) % (12 * page_bytes);
                        const Address bytes = n < 2 ? 8192 : n % 3 == 0 ? 29 : n % 3 == 1 ? 96 : 513;
                        memory.submit({Route::hbm, op, offset, offset, bytes, {}, {}, ReadEndpoint::l2_fill},
                                      [](const auto&, Time) {}, [&, n](Time at, RequestStatus status) {
                                          check(status == RequestStatus::completed, "HBM sweep request failed to drain");
                                          completion[n] = at;
                                      });
                    });
                }
                memory.run();
                const auto& c = memory.counters();
                if (maximum == 1) {
                    baseline = completion;
                    expected_reads = c.hbm_read_bursts;
                    expected_writes = c.hbm_write_bursts;
                } else {
                    check(completion == baseline && c.hbm_read_bursts == expected_reads &&
                          c.hbm_write_bursts == expected_writes, "Conservative HBM aggregation changed a sweep result");
                }
                trace({memory.now(), "hbm_matched_sweep_end", Route::hbm, depth * 100 + writes,
                       c.hbm_topology_grants, maximum});
            }
        }
    }
}

void fixed_operand_service(const Memory::Observer& trace) {
    Time first_issue = 0, last_issue = 0;
    for (const bool shared : {false, true}) {
        Time earliest = no_deadline, latest = 0;
        unsigned outstanding = 0, tensors = 0;
        GpuReplaySupply supply(config(), nullptr, Route::hbm, 1, 1, [&](const TraceEvent& event) {
            trace(event);
            const std::string_view kind(event.event);
            if (kind == "cta_panel_issue") {
                earliest = std::min(earliest, event.time);
                latest = std::max(latest, event.time);
            }
            if (kind == "cta_tensor_start") {
                check(++outstanding == 1, "Tensor overlapped itself");
                ++tensors;
            }
            if (kind == "cta_tensor_end") check(outstanding-- == 1, "Unmatched Tensor completion");
        }, 0, true);
        GpuL2 cache(16 * page_bytes, 1, 256, supply);
        GpuCacheStats stats{};
        DecodeCtaGeometry shape{4, 64, 2, 16, 2, 1, 2, 2, 1, 8, 1'000'000'000};
        if (shared) {
            shape.warp_issue = 4;
            shape.instruction_work.fill({16, 16, 256, 128});
        }
        DecodeCtaReplay replay(supply, cache, stats,
            {Route::hbm, 0, 128}, {Route::hbm, 1024, 512}, {Route::hbm, 8192, 8}, shape,
            [&](GpuAccess, bool weight, gpu_replay::Supply::Event ready) {
                supply.schedule(supply.now() + (weight ? 20 : 10), std::move(ready));
            });
        check(replay.run() == 8 && tensors == 8 && !outstanding, "Fixed-supply CTA run did not drain");
        if (shared) {
            check(earliest > first_issue && latest > last_issue, "Finite issue service did not change the read schedule");
        } else {
            first_issue = earliest;
            last_issue = latest;
        }
        trace({supply.now_fs(), "cta_fixed_done", Route::hbm, shared, latest - earliest, 0});
    }
}

void captured_gemm(const Memory::Observer& trace, std::string_view mode) {
    const bool gate = mode.find("gate") != mode.npos;
    const bool fixed = mode.find("fixed") != mode.npos;
    const bool enhanced = mode.find("shared") != mode.npos;
    auto cfg = config();
    cfg.hbm = {1766, 191 * fs_per_ns};
    cfg.hbm_channels = HbmChannelConfig{8, 256, 8 * fs_per_ns, 8 * fs_per_ns, 256, 32};
    cfg.hbm_local_bytes = cfg.hbm_capacity = 256ULL << 20;
    cfg.address_receive_bytes = 4ULL << 20;
    cfg.gpu_return = {};
    GpuReplaySupply supply(cfg, nullptr, Route::hbm, 1, 1, [&](const auto& event) {
        if (std::string_view(event.event).substr(0, 4) == "cta_") trace(event);
    }, 0, true);
    GpuL2Geometry geometry{2, 16, 0x122000};
    geometry.a100_slices = true;
    GpuL2 cache(40ULL << 20, 202.8027688, 4688.119317, supply, true, false, true,
                geometry, 161.0 * 1000 / 1260, false, {std::nullopt, true, 32, 16, 64});
    GpuCacheStats stats{};
    DecodeCtaGeometry shape{gate ? 24576U : 4096U, gate ? 4096U : 12288U, gate ? 128U : 64U,
                           gate ? 32U : 64U, gate ? 2U : 1U, 108, gate ? 2U : 1U, 2, 1, 128, 1'260'000'000};
    if (enhanced) {
        shape.warp_issue = 4;
        shape.instruction_work = gate ? std::array{gate_up_first_work, gate_up_second_work}
                                      : std::array{down_work, down_work};
    }
    DecodeCtaReplay::OperandRead source;
    if (fixed) {
        source = [&](GpuAccess, bool weight, gpu_replay::Supply::Event ready) {
            supply.schedule(supply.now() + (weight ? 250 : 200), std::move(ready));
        };
    }
    DecodeCtaReplay replay(supply, cache, stats, {Route::hbm, 0, Address(shape.inner) * 2},
        {Route::hbm, 1 << 20, Address(shape.columns) * shape.inner * 2},
        {Route::hbm, 224 << 20, Address(shape.columns) * 2}, shape, std::move(source));
    check(replay.run() == (gate ? 24576U : 12288U), "Captured GEMM panel ledger differs");
    if (!fixed)
        check(supply.counters().hbm_local_read == Address(shape.columns) * shape.inner * 2 + stats.misses - stats.bypass_bytes,
              "Captured GEMM physical HBM read is inconsistent");
    trace({supply.now_fs(), "cta_capture_done", Route::hbm, fixed, supply.counters().hbm_local_read, enhanced});
}

void sdk_routes(const Memory::Observer& trace) {
    SystemCDevice sdk;
    auto cfg = config();
    cfg.hbf_return = PortTiming{128, 9, 1};
    GpuReplaySupply supply(cfg, &sdk, Route::direct, 1, 2 * page_bytes, trace, 0, true);
    GpuL2 cache(4096, 1, 256, supply);
    GpuCacheStats stats{};
    unsigned count = 0;
    for (const auto route : {Route::hbm, Route::staged, Route::direct})
        cache.read({route, 64, 32}, false, stats, [&](double) { ++count; });
    supply.drain();
    const auto& c = supply.counters();
    check(count == 3 && c.hbf_submitted == 1 && c.hbf_read_bytes == page_bytes &&
          c.rx_write == page_bytes && c.rx_read == page_bytes && c.hbm_replica_write == page_bytes &&
          c.hbm_replica_read == 32 && c.lhb_write == page_bytes && c.lhb_read == 32 &&
          c.hbm_local_read == 32 && c.gpu_return == 96,
          "Physical byte accounting differs across the three routes");
}

}  // namespace

int sc_main(int argc, char** argv) {
    check(argc == 3, "Expected case and output CSV");
    std::ofstream file(argv[2]);
    check(bool(file), "Cannot open trace");
    file << "time_fs,round,phase,event,route,address_or_sm,bytes_or_work,id\n";
    Memory::Observer trace = [&](const TraceEvent& row) {
        file << row.time << ',' << row.round << ',' << unsigned(row.phase) << ',' << row.event << ',' <<
                unsigned(row.route) << ',' << row.address << ',' << row.bytes << ',' << row.request_id << '\n';
    };
    const std::string_view mode(argv[1]);
    if (mode == "return") competing_returns(trace);
    else if (mode == "l2") policies(trace);
    else if (mode == "l2-readers") reader_backpressure(trace);
    else if (mode == "l2-descriptors") descriptor_backpressure(trace);
    else if (mode == "l2-target-descriptor") targeted_descriptor_wake(trace);
    else if (mode == "l2-target-reader") targeted_reader_wake(trace);
    else if (mode == "l2-partial") partial_l2_delivery(trace);
    else if (mode == "l2-cancel") cancelled_readers(trace);
    else if (mode == "l2-cancel-race") cancellation_at_completion(trace);
    else if (mode == "l2-cancel-sdk") cancelled_sdk_fill(trace);
    else if (mode == "l2-cancel-real-staged") actual_sdk_cancel(trace, Route::staged);
    else if (mode == "l2-cancel-real-direct") actual_sdk_cancel(trace, Route::direct);
    else if (mode == "hbm-matched") matched_hbm(trace);
    else if (mode == "hbm-matched-sweep") hbm_matched_sweep(trace);
    else if (mode == "hbm-quantum" || mode == "hbm-reference" || mode == "hbm-whole") hbm_quantum(trace, mode);
    else if (mode == "slices") cross_slice(trace);
    else if (mode == "l2-fill-bytes") slice_byte_credits(trace);
    else if (mode == "hbm") compare_hbm_backends(trace);
    else if (mode == "l2-failure") l2_failed_fill(trace);
    else if (mode == "busy") busy_replica(trace);
    else if (mode == "failure") hybrid_failure(trace);
    else if (mode == "cta") ctas(trace);
    else if (mode == "cta-fixed") fixed_operand_service(trace);
    else if (mode.substr(0, 12) == "cta-capture-") captured_gemm(trace, mode);
    else if (mode == "sdk") sdk_routes(trace);
    else if (mode == "hbm-staged") staged_hbm_competition(trace);
    else throw std::invalid_argument("Unknown case");
    return 0;
}
