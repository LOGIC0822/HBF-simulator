#include "gpu_l2.hpp"

#include <iostream>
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

}  // namespace

int main() {
    cross_line({});
    cross_line(GpuL2Geometry{2, 2, 128});
    compact_block();
    write_back({});
    write_back(GpuL2Geometry{1, 1, 0});
    independent_read_fragments();
    std::cout << "cross-line fill, compact-page eviction and dirty-sector writeback passed\n";
}
