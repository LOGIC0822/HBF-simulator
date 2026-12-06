#include "systemc_device.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include <systemc>

using namespace hbf_hybrid;

namespace {

constexpr auto ns = fs_per_ns;
constexpr Address source = page_bytes;
constexpr Address target = 2 * page_bytes;
constexpr Address payload = 64;
constexpr Address offset = 17;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Config setup() {
    Config config{};
    config.hbm = {32, 11 * ns};
    config.gpu_return = {64, 3 * ns};
    config.sram = {4096, 0};
    config.hbm_local_bytes = target;
    config.hbm_capacity = target + page_bytes;
    config.rx_capacity = config.sram_capacity = page_bytes;
    config.device_credits = 1;
    config.hbm_topology = HbmTopologyConfig{2, 256, 1, 2, 2, 2 * ns, 9 * ns, 7 * ns,
                                           {{target, target + page_bytes, 0, 1}}, true};
    return config;
}

using Burst = std::tuple<Address, Address, std::uint64_t>;

int cross_windows(bool interleave) {
    auto config = setup();
    config.hbm_capacity = config.hbm_local_bytes = 128 * 1024;
    config.hbm_topology->page_interleave = interleave;
    config.hbm_topology->windows = {{512, 1024, 2, 1}, {1536, 2048, 1, 2}};
    std::vector<Burst> actual, expected;
    Memory memory(config, nullptr, [&](const TraceEvent& event) {
        if (std::string_view(event.event) == "hbm_pseudo_read_start")
            actual.emplace_back(event.address, event.bytes, event.request_id);
    });
    constexpr Address begin = 241;
    const Address end = interleave ? 65 * 1024 + 13 : 2699;
    for (Address at = begin; at < end;) {
        const Address bytes = std::min<Address>(32 - at % 32, end - at);
        const auto lane = at >= 512 && at < 1024 ? 2 :
                          at >= 1536 && at < 2048 ? 1 + (at - 1536) / 256 % 2 :
                          (at / 256 + (interleave ? at / page_bytes + at / 65536 : 0)) % 4;
        expected.emplace_back(at, bytes, lane);
        at += bytes;
    }
    unsigned callbacks = 0;
    memory.read(Route::hbm, begin, end - begin, [&](Time, bool ok) {
        check(ok, "A mapped span failed");
        ++callbacks;
    });
    memory.run();
    std::sort(actual.begin(), actual.end());
    check(actual == expected && callbacks == 1 && memory.counters().hbm_local_read == end - begin,
          "Cross-window burst mapping or completion failed");
    std::cout << "map passed with " << actual.size() << " bursts\n";
    return 0;
}

int credits() {
    for (unsigned depth : {1u, 2u}) {
        auto config = setup();
        config.hbm_topology->credit_until_completion = true;
        config.hbm_topology->effective_read_service = true;
        config.hbm_topology->read_queue_bursts = depth;
        std::vector<Time> issue_times;
        Memory memory(config, nullptr, [&](const TraceEvent& event) {
            const std::string_view name(event.event);
            check(name != "gpu_return_start", "HBM service charged an extra GPU return transfer");
            if (name == "hbm_pseudo_read_start") issue_times.push_back(event.time);
        });
        Time completion = 0;
        memory.read(Route::hbm, 0, 128, [&](Time at, bool ok) {
            check(ok && !completion, "HBM read completed more than once");
            completion = at;
        });
        memory.run();
        const std::vector<Time> expected = depth == 1 ? std::vector<Time>{0, 15 * ns, 30 * ns, 45 * ns}
                                                      : std::vector<Time>{0, 4 * ns, 15 * ns, 19 * ns};
        check(issue_times == expected && completion == expected.back() + 15 * ns,
              "HBM did not wait for completion credits");
        const auto& counts = memory.counters();
        check(counts.hbm_local_read == 128 && counts.gpu_return == 128 && counts.hbm_read_bursts == 4 &&
              counts.hbm_credit_wait_intervals != 0, "Credit variant changed read accounting");
        std::cout << "credits," << depth << ',' << completion / ns << ',' << counts.hbm_credit_wait_intervals << '\n';
    }
    return 0;
}

struct Interval {
    Time start = 0, end = 0;
};

}  // namespace

int sc_main(int argc, char** argv) {
    check(argc == 2 || argc == 3, "Expected scenario and optional event CSV");
    const std::string_view mode(argv[1]);
    if (mode == "map" || mode == "page-map") return cross_windows(mode == "page-map");
    if (mode == "credits") return credits();
    const bool solo = mode == "solo";
    const bool write_data_completion = mode == "write-data-completion";
    const bool same = mode == "same" || write_data_completion;
    const bool peer = mode == "peer";
    const bool independent = mode == "independent";
    const bool fairness = mode == "fairness";
    const bool multi = mode == "multi";
    check(solo || same || peer || independent || fairness || multi, "Unknown HBM test");
    const Address local = multi ? 768 : independent ? 512 : peer ? 256 : 0;
    const Address local_bytes = fairness ? 128 : payload;
    const auto local_lane = local / 256;
    auto config = setup();
    config.hbm_topology->write_data_completion = write_data_completion;
    if (multi) config.hbm_topology->windows.front().pseudo_channels = 3;
    SystemCDevice device;
    std::ofstream trace;
    if (argc == 3) {
        trace.open(argv[2]);
        check(bool(trace), "Cannot write trace");
        trace << "time_fs,event,pseudo_channel_or_id,route,address,bytes\n";
    }
    Memory* engine = nullptr;
    Time issue = 0, gpu_done = 0, replica_ready = 0, sdk_done = 0, rx_release = 0;
    std::vector<Interval> reads, writes;
    std::array<Time, 4> last_data_end{};
    std::array<Time, 2> next_command{};
    unsigned gpu_callbacks = 0, staged_callbacks = 0, staged_reads = 0;
    const auto fire_gpu_read = [&](Time at) {
        issue = at;
        engine->schedule(at, [&] {
            engine->read(Route::hbm, local, local_bytes, [&](Time done, bool ok) {
                check(ok, "GPU read failed");
                gpu_done = done;
                ++gpu_callbacks;
            });
        });
    };

    Memory memory(config, &device, [&](const TraceEvent& event) {
        const std::string_view name(event.event);
        if (trace) trace << event.time << ',' << name << ',' << event.request_id << ','
                         << static_cast<unsigned>(event.route) << ',' << event.address << ',' << event.bytes << '\n';
        if (name == "sdk_complete") sdk_done = event.time;
        if (name == "hbm_replica_ready") replica_ready = event.time;
        if (name == "rx_released") rx_release = event.time;
        if (name != "hbm_pseudo_write_start" && name != "hbm_pseudo_read_start") return;

        const auto lane = event.request_id;
        check(event.time >= last_data_end.at(lane), "Two data bursts overlap on the same pseudo-channel");
        last_data_end[lane] = event.time + 4 * ns;
        check(event.time >= next_command.at(lane / 2), "Shared command slot was double used");
        next_command[lane / 2] = event.time + config.hbm_topology->command_interval;
        const Interval use{event.time, last_data_end[lane]};
        if (name == "hbm_pseudo_write_start") {
            check(!replica_ready && event.route == Route::staged && event.replica &&
                  event.replica->target_page == target && event.time > sdk_done &&
                  event.address >= target && event.address < target + page_bytes &&
                  lane == ((event.address - target) / 256) % (multi ? 3 : 1),
                  "Staged write was incorrectly placed");
            if (!multi) check(event.address == target + 32 * writes.size(), "One lane reordered staged bursts");
            check(!engine->ready_replica(Route::staged, source), "Replica became readable while writing");
            writes.push_back(use);
            if (writes.size() == 1) fire_gpu_read(event.time + ns / 2);
        } else if (event.route == Route::hbm) {
            check(lane == local_lane && event.address == local + 32 * reads.size(), "GPU read was incorrectly placed");
            reads.push_back(use);
        } else {
            check(event.time >= replica_ready && replica_ready && lane == 0 &&
                  event.address == target + (staged_reads == 0 ? offset : staged_reads * 32),
                  "Staged readback was early or used the wrong address");
            ++staged_reads;
        }
    });
    engine = &memory;
    if (solo) fire_gpu_read(ns / 2);
    else {
        memory.register_source(source, page_bytes);
        memory.read(Route::staged, source + offset, payload, [&](Time at, bool ok) {
            check(ok && at > replica_ready, "Staged data did not reach its consumer");
            ++staged_callbacks;
        });
    }
    memory.run();
    const auto& c = memory.counters();
    check(gpu_callbacks == 1 && reads.size() == local_bytes / 32 &&
          c.hbm_local_read == local_bytes && c.peak_hbm_read_queue == 1 &&
          c.hbm_read_bursts == reads.size() + (solo ? 0 : 3), "GPU read accounting failed");
    Time overlap = 0;
    for (const auto& r : reads) {
        auto covered = r.start;
        for (const auto& w : writes) {
            const auto start = std::max(covered, w.start), end = std::min(r.end, w.end);
            if (end > start) {
                overlap += end - start;
                covered = end;
            }
        }
    }
    check(c.hbm_gpu_read_overlaps_staged_fs == overlap && c.hbm_gpu_read_wire_fs == reads.size() * 4 * ns,
          "Summary did not match the observed data-bus overlap");
    if (!solo) {
        check(staged_callbacks == 1 && sdk_done && c.hbf_read_bytes == page_bytes && c.hbm_replica_write == page_bytes &&
              c.hbm_replica_read == payload && writes.size() == page_bytes / 32 &&
              c.hbm_staged_write_bursts == writes.size() && c.peak_hbm_write_queue == 2 &&
              c.hbm_upstream_wait_bursts >= writes.size() - (multi ? 6 : 2), "Staged queue or byte accounting failed");
        const auto write_tail = write_data_completion ? 0 : config.hbm.propagation;
        check(replica_ready == writes.back().end + write_tail && rx_release == replica_ready,
              "Replica did not wait for the last wire transfer");
    }
    const auto wait = reads.front().start - issue;
    if (same || fairness) {
        check(reads.front().start == writes.front().end + config.hbm_topology->write_to_read &&
              reads.back().end < writes.back().end && !overlap, "Read did not preempt a page at a burst boundary");
    }
    if (fairness) check(writes[1].start >= reads[1].end && writes[1].end <= reads[2].start,
                        "A long read exceeded the configured read batch");
    if (peer) check(wait == 3 * ns / 2 && overlap, "Peer missed command contention or data overlap");
    if (multi) check(overlap == c.hbm_gpu_read_wire_fs, "Overlapping writes lost data-bus overlap");
    if (independent) check(!wait && overlap && gpu_done - issue == 23 * ns, "Independent controller stalled GPU read");
    if (solo) check(!wait && gpu_done - issue == 23 * ns, "Read-only completion differed");
    std::cout << mode << ',' << double(wait) / ns << ',' << double(gpu_done - issue) / ns << ','
              << double(overlap) / ns << ',' << c.hbm_read_bursts << ',' << c.hbm_write_bursts << ','
              << c.hbm_upstream_wait_bursts << '\n';
    return 0;
}
