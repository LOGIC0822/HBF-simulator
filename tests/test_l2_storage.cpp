#include "gpu_l2.hpp"

#include <iostream>
#include <random>
#include <string>
#include <tuple>
#include <stdexcept>

using namespace hbf_hybrid;

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Config config() {
    Config result{};
    result.hbm = {32, 20 * fs_per_ns};
    result.sram = {32, 0};
    result.hbm_capacity = result.hbm_local_bytes = 32 * page_bytes;
    return result;
}

void cross_line(std::optional<GpuL2Geometry> geometry) {
    GpuReplaySupply supply(config(), nullptr, Route::hbm, 0, 0, {});
    GpuL2 cache(4 * page_bytes, 1, 32, supply, false, false, true, geometry);
    GpuCacheStats traffic{};
    unsigned reads = 0;
    const auto done = [&](double) { ++reads; };
    cache.read({Route::hbm, 112, 48}, false, traffic, done);
    cache.read({Route::hbm, 112, 16}, false, traffic, done);
    cache.read({Route::hbm, 144, 16}, false, traffic, done);
    supply.drain();
    check(reads == 3 && traffic.misses == 48 && traffic.merged == 32,
          "A cross-line fill failed to merge independent consumers");
    supply.write_local(120, 8, [](double, bool ok) { check(ok, "GPU write failed"); });
    supply.drain();
    const auto before = supply.counters().hbm_local_read;
    cache.read({Route::hbm, 112, 48}, false, traffic, done);
    supply.drain();
    check(supply.counters().hbm_local_read - before == 8 && traffic.hit == 40 && reads == 4,
          "A partial write invalidated the wrong sector bytes");
    cache.discard_packet({Route::hbm, 112, 48});
    check(cache.resident_bytes() == 0, "The empty line left resident sectors");
    cache.read({Route::hbm, 128, 16}, false, traffic, done);
    supply.drain();
    check(traffic.misses == 72 && reads == 5, "Reading after line deletion used a stale entry");
}

void tag_storage_equivalence() {
    using Mask = GpuL2Tags::Mask;
    using Entry = std::tuple<std::string, Route, Address, Mask, unsigned, unsigned, std::size_t>;
    const auto replay = [](bool compact) {
        GpuL2Geometry geometry{2, 16, 0x2000};
        geometry.compact_tags = compact;
        GpuL2Tags tags(4 * page_bytes, geometry);
        std::vector<Entry> log;
        tags.observe([&](auto... fields) { log.emplace_back(fields...); });
        const auto evict = [&](Route route, Address address, Mask mask) {
            log.emplace_back("lost", route, address, mask, 0, 0, 0);
        };
        std::mt19937 rng(173);
        for (unsigned i = 0; i < 10000; ++i) {
            const Route route = Route(rng() % 3);
            const Address address = (rng() % 256) * 128 + (rng() % 4) * 32;
            const Mask mask = 1u << (rng() % 32);
            const unsigned bank = rng() % 2;
            const auto dirty = [](Route, Address a, Mask m) { return (a & 256) && (m & 31); };
            const bool wb = tags.needs_writeback(route, address, bank, dirty);
            log.emplace_back("writeback", route, address, mask, bank, wb, 0);
            if (i % 7 == 0) tags.fill_once(route, address, 128-address%128, bank, evict);
            else tags.fill(route, address, mask, i%3 ? -1 : int(bank), evict, i%5 == 0);
            const auto peer = tags.peer_hit_mask(route, address, mask, bank);
            if (peer && i%2) tags.publish_peer_hit(route, address, peer, bank, evict);
            if (i%17 == 0) tags.protect(route, address);
            if (i%11 == 0) tags.discard(route, address, ~Mask{0});
        }
        return log;
    };
    check(replay(true) == replay(false), "Compact tag storage changed a cache transition");
}

void compact_block() {
    GpuReplaySupply supply(config(), nullptr, Route::hbm, 0, 0, {});
    GpuL2 cache(2 * page_bytes, 1, 32, supply, false, true, true);
    cache.prime({Route::hbm, 0, page_bytes});
    cache.discard_packet({Route::hbm, 120, 16});
    check(cache.resident_bytes() == page_bytes, "Partial discard released an occupied sector");
    GpuCacheStats traffic{};
    cache.read({Route::hbm, 112, 32}, false, traffic, [](double) {});
    supply.drain();
    check(traffic.hit == 16 && traffic.misses == 16,
          "Expanded compact page did not preserve the adjacent bytes");
    cache.set_capacity_bytes(page_bytes);
    cache.prime({Route::hbm, page_bytes, page_bytes});
    check(cache.resident_bytes() == page_bytes, "Compact page replacement changed the capacity");
    cache.read({Route::hbm, 128, 32}, false, traffic, [](double) {});
    supply.drain();
    check(traffic.misses == 48, "Evicted compact page unexpectedly hit");
}

void write_back(std::optional<GpuL2Geometry> geometry) {
    auto settings = config();
    settings.hbm_topology = HbmTopologyConfig{1, 256, 2, 2, 2, fs_per_ns, 2 * fs_per_ns, 2 * fs_per_ns,
                                              {}, true};
    Time write_end = 0, read_start = 0;
    GpuReplaySupply supply(settings, nullptr, Route::hbm, 0, 0, [&](const TraceEvent& event) {
        const std::string_view name(event.event);
        if (name == "hbm_pseudo_write_end") write_end = event.time;
        if (name == "hbm_pseudo_read_start") read_start = event.time;
    });
    GpuL2 cache(128, 1, 32, supply, true, false, true, geometry, 0, true);
    auto written = [](double, bool ok) { check(ok, "GPU store failed"); };
    supply.write_local(0, 32, written);
    supply.write_local(8, 8, written);
    supply.drain();
    GpuCacheStats traffic{};
    cache.read({Route::hbm, 0, 32}, false, traffic, [](double) {});
    supply.drain();
    check(cache.stored_bytes() == 40 && cache.dirty_sectors() == 1 && traffic.hit == 32 &&
          !traffic.misses && !supply.counters().hbm_local_write, "A resident store escaped to HBM");
    cache.prime({Route::hbm, 128, 128});
    check(!cache.dirty_sectors() && supply.counters().hbm_local_write == 32,
          "Dirty eviction failed to coalesce stores into one sector");
    cache.read({Route::hbm, 0, 32}, false, traffic, [](double) {});
    supply.drain();
    check(traffic.misses == 32 && write_end && read_start >= write_end + settings.hbm.propagation,
          "A refill raced ahead of a pending dirty writeback");
    const auto& counts = supply.counters();
    check(counts.hbm_l2_writeback_submitted_bytes == 32 && counts.hbm_l2_writeback_completed_bytes == 32 &&
          counts.hbm_l2_writeback_read_deferrals == 1 && counts.peak_hbm_l2_writeback_in_flight_bytes == 32,
          "Dirty writeback counters lost an event");
}

void independent_read_fragments() {
    auto settings = config();
    settings.hbm_topology = HbmTopologyConfig{2, 256, 2, 2, 2, fs_per_ns, 2 * fs_per_ns, 2 * fs_per_ns,
                                              {}, true};
    Time write_end = 0, dependent_start = 0, independent_start = no_deadline;
    Memory memory(settings, nullptr, [&](const TraceEvent& event) {
        const std::string_view name(event.event);
        if (name == "hbm_pseudo_write_end") write_end = event.time;
        if (name == "hbm_pseudo_read_start") {
            if (event.address == 0) dependent_start = event.time;
            else if (event.address == 512) independent_start = event.time;
        }
    });
    memory.write_l2_sector(0);
    unsigned callbacks = 0;
    memory.read_ranges(Route::hbm, {{0, 32}, {512, 32}}, [&](Time, bool ok, auto) {
        check(ok, "The merged read failed");
        ++callbacks;
    });
    memory.run();
    check(callbacks == 1 && write_end && independent_start < write_end &&
          dependent_start >= write_end + settings.hbm.propagation &&
          memory.counters().hbm_l2_writeback_read_deferrals == 1 && memory.counters().hbm_local_read == 64,
          "A dirty sector delayed an unrelated read fragment");
}

GpuL2Geometry slice_geometry() {
    GpuL2Geometry geometry{2, 16, 0x122000};
    geometry.a100_slices = true;
    return geometry;
}

// Distinct full keys can have identical low address bits and fingerprints.
// All sixteen ways must be searched, with the same victim as the list LRU.
void colliding_tag_keys() {
    auto geo=slice_geometry();
    geo.compact_tags=true;
    geo.replication=GpuL2Replication::peer_hits;
    GpuL2Tags tags(40ULL << 20,geo);
    constexpr Address stride=25ULL << 40;
    std::vector<std::pair<Route,Address>> lost;
    const auto evict=[&](Route route,Address addr,auto mask) {
        check(mask==1,"Unexpected sector mask in collision test");
        lost.emplace_back(route,addr);
    };
    for (unsigned i=0;i<16;++i) {
        auto address=(i/2)*stride;
        check(tags.set(address,0)==tags.set(0,0),"Collision addresses mapped to distinct sets");
        tags.fill(i%2 ? Route::direct : Route::hbm,address,1,-1,evict);
    }
    check(tags.peer_hit_mask(Route::hbm,0,1,0)==0,"Lost first matching way");
    tags.fill(Route::hbm,8*stride,1,-1,evict);
    check(lost==std::vector<std::pair<Route,Address>>{{Route::direct,0}},
          "A colliding address or route changed the LRU victim");
    tags.discard(Route::hbm,0,1);
    tags.fill(Route::hbm,9*stride,1,-1,evict);
    check(lost.size()==1 && !tags.peer_hit_mask(Route::hbm,9*stride,1,0),
          "Reusing a discarded way changed the tag comparison");
}

void row_lifetime() {
    // Compare unobserved delivery with the original observed callback path.
    // Small receiver slots split each row. The last callback posts a new read.
    const auto run=[](bool observe) {
        auto cfg=config();
        cfg.batch_service=true;
        cfg.address_receive_bytes=32;
        cfg.gpu_return={16,3*fs_per_ns,1};
        auto geo=slice_geometry();
        geo.compact_tags=true;
        geo.replication=GpuL2Replication::peer_hits;
        Memory::Observer trace;
        if (observe) trace=[](const TraceEvent&) {};
        GpuReplaySupply supply(cfg,nullptr,Route::hbm,0,0,trace,0,true);
        GpuL2 cache(40ULL<<20,1,5760,supply,false,false,true,geo,7,false,{{},true,1,2,1});
        cache.declare_whole_lines(Route::hbm,0,4*page_bytes);
        const GpuAccess rows{Route::hbm,0,128,16,256};
        GpuCacheStats stats{};
        std::vector<std::pair<unsigned,Time>> log;
        std::function<void(unsigned)> issue;
        issue=[&](unsigned i) {
            cache.read(rows,false,stats,[&,i](double) {
                log.emplace_back(i,supply.now_fs());
                if (i<5) issue(i+2);
            },1,(i/2)%2);
        };
        issue(0);
        issue(1);
        supply.run_until([&] { return !log.empty(); });
        check(log.size()==1,"Partial run crossed a packet boundary");
        supply.drain();
        check(log.size()==7 && cache.deliveries_drained() && stats.hit && stats.merged &&
              supply.counters().gpu_return==7*rows.bytes(),"Packet lifetime or return byte mismatch");
        if (!observe) check(cache.delivery_rows()>cache.delivery_packets(),
                            "No return callback sharing exercised");
        return log;
    };
    check(run(false)==run(true),"Shared row callbacks changed completion order or time");
}

void slice_merge_window() {
    GpuReplaySupply supply(config(), nullptr, Route::hbm, 0, 0, {});
    GpuL2 cache(40ULL << 20, 1, 32, supply, false, false, true, slice_geometry(), 0, false, {{4}, false});
    GpuCacheStats traffic{};
    unsigned done = 0;
    const auto read = [&](int partition) {
        cache.read({Route::hbm, 0, 32}, false, traffic, [&](double) { ++done; }, 1, partition);
    };
    read(0);
    supply.schedule(2, [&](double) { read(1); });  // Early arrivals can share across slices.
    supply.schedule(8, [&](double) { read(0); });  // Same-slice merge still applies.
    supply.schedule(8, [&](double) { read(1); });  // Late arrival in the other slice starts a fill.
    supply.schedule(9, [&](double) { read(1); });  // It can share that slice's newer fill.
    supply.drain();
    check(done == 5 && traffic.request_sectors == 5 && traffic.lookup_miss_sectors == 5 &&
          traffic.new_hbm_sectors == 2 && traffic.merged == 96 &&
          supply.counters().hbm_local_read == 64 && cache.late_cross_slice_refills() == 1,
          "Slice merge lost an early/shared fill or counted a false fresh read");
}

void slice_return_queues() {
    const auto geometry = slice_geometry();
    const GpuL2Tags tags(40ULL << 20, geometry);
    check(tags.slice(0, 0) == tags.slice(128, 0) && tags.slice(0, 0) != tags.slice(256, 0) &&
          tags.slice(0, 0) != tags.slice(0, 1), "Slice address mapping violates the documented stripe");
    GpuReplaySupply supply(config(), nullptr, Route::hbm, 0, 0, {});
    GpuL2 cache(40ULL << 20, 1, 80, supply, false, false, true, geometry, 0, false, {{}, true});
    cache.prime({Route::hbm, 0, 288});
    GpuCacheStats traffic{};
    std::array<double, 3> completion{};
    for (unsigned i = 0; i < completion.size(); ++i)
        cache.read({Route::hbm, i * 128, 32}, false, traffic,
                   [&, i](double at) { completion[i] = at; }, 1, 0);
    supply.drain();
    check(completion == std::array<double, 3>{33, 65, 33} && traffic.hit == 96 &&
          !supply.counters().hbm_local_read && cache.max_slice_return_service_bytes() == 64 &&
          cache.slice_return_wait_ns() == 32, "Slice return streams did not share and overlap as expected");
}

void peer_copy_visibility(bool sliced) {
    GpuReplaySupply supply(config(), nullptr, Route::hbm, 0, 0, {});
    GpuL2 cache(40ULL << 20, 1, 80, supply, false, false, true, slice_geometry(), 100, false, {{}, sliced});
    cache.set_replication(GpuL2Replication::peer_hits);
    cache.prime({Route::hbm, 0, 32});
    GpuCacheStats traffic{};
    std::array<double, 3> completion{};
    const auto read = [&](unsigned index) {
        cache.read({Route::hbm, 0, 32}, false, traffic,
                   [&, index](double at) { completion[index] = at; }, 1, 1);
    };
    read(0);
    const double service = sliced ? 32 : 0.4;
    supply.schedule(2, [&](double) { read(1); });
    supply.schedule(101 + service, [&](double) { read(2); });
    supply.drain();
    check(completion[0] == 101 + service && completion[1] >= 103 + service &&
          completion[2] < 103 + 2 * service && traffic.remote_hit_sectors == 2 && traffic.hit == 96 &&
          !supply.counters().hbm_local_read,
          "A peer copy was visible before data delivery or unavailable after it");
}

void partial_peer_copy_invalidation() {
    GpuReplaySupply supply(config(), nullptr, Route::hbm, 0, 0, {});
    GpuL2 cache(40ULL << 20, 1, 80, supply, false, false, true, slice_geometry(), 100, false, {{}, true});
    cache.set_replication(GpuL2Replication::peer_hits);
    cache.prime({Route::hbm, 0, 32});
    GpuCacheStats old_read{}, preserved{}, replaced{};
    double old_done = 0;
    cache.read({Route::hbm, 0, 32}, false, old_read, [&](double at) { old_done = at; }, 1, 1);
    supply.schedule(10, [&](double) {
        cache.discard(0, 16);
        cache.prime({Route::hbm, 0, 16});
    });
    supply.schedule(134, [&](double) {
        cache.read({Route::hbm, 16, 16}, false, preserved, [](double) {}, 1, 1);
        cache.read({Route::hbm, 0, 16}, false, replaced, [](double) {}, 1, 1);
    });
    supply.drain();
    check(old_done == 133 && preserved.hit == 16 && preserved.remote_hit_sectors == 0 &&
          replaced.hit == 16 && replaced.remote_hit_sectors == 1 && !supply.counters().hbm_local_read,
          "A delayed peer response reinstalled overwritten bytes or discarded unrelated bytes");
}

void mixed_slice_return() {
    auto settings = config();
    settings.hbm.propagation = 100 * fs_per_ns;
    GpuReplaySupply supply(settings, nullptr, Route::hbm, 0, 0, {});
    GpuL2 cache(40ULL << 20, 1, 80, supply, false, false, true, slice_geometry(), 0, false, {{}, true});
    cache.prime({Route::hbm, 0, 160});
    GpuCacheStats traffic{};
    double mixed = 0, later_hit = 0, merged = 0;
    cache.read({Route::hbm, 0, 32, 2, 256}, false, traffic, [&](double at) { mixed = at; }, 1, 0);
    supply.schedule(2, [&](double) {
        cache.read({Route::hbm, 256, 16}, false, traffic, [&](double at) { merged = at; }, 1, 0);
    });
    supply.schedule(104, [&](double) {
        cache.read({Route::hbm, 128, 32}, false, traffic, [&](double at) { later_hit = at; }, 1, 0);
    });
    supply.drain();
    // Two 32-byte hits on the first Slice. The second serves 32+16 bytes from one fill.
    check(mixed == 134 && merged == 150 && later_hit == 137 &&
          traffic.hit == 64 && traffic.misses == 32 && traffic.merged == 16 &&
          supply.counters().hbm_local_read == 32 && cache.max_slice_return_service_bytes() == 64,
          "A slow fill blocked an unrelated Slice or charged a merged reader for extra bytes");
}

void same_tick_precision(Time origin) {
    GpuReplaySupply supply(config(), nullptr, Route::hbm, 0, 0, {});
    supply.advance_to(origin);
    std::vector<Time> observed;
    supply.schedule(supply.now(), [&](double now) {
        observed.push_back(supply.now_fs());
        supply.schedule(now, [&](double) { observed.push_back(supply.now_fs()); });
    });
    supply.drain();
    supply.advance_by(25 * fs_per_ns);
    supply.schedule(supply.now(), [&](double) { observed.push_back(supply.now_fs()); });
    supply.drain();
    check(observed == std::vector<Time>{origin, origin, origin + 25 * fs_per_ns},
          "Same-tick callbacks moved after translating the simulation clock");
    try {
        supply.schedule(supply.now() - 1, [](double) {});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("A past event was accepted");
}

}  // namespace

int main() {
    cross_line({});
    cross_line(GpuL2Geometry{2, 2, 128});
    tag_storage_equivalence();
    colliding_tag_keys();
    row_lifetime();
    compact_block();
    write_back({});
    write_back(GpuL2Geometry{1, 1, 0});
    independent_read_fragments();
    slice_merge_window();
    slice_return_queues();
    peer_copy_visibility(false);
    peer_copy_visibility(true);
    partial_peer_copy_invalidation();
    mixed_slice_return();
    same_tick_precision(fs_per_ns);
    same_tick_precision((Time{1} << 53) + 1);
    std::cout << "L2 storage, writeback, slice merge and return, peer publication and clock checks passed\n";
}
