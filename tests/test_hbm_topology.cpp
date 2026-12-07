#include "systemc_device.hpp"
#include "hbm_topology.hpp"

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

int refresh_window() {
    auto config = setup();
    config.hbm_topology->column_timing = HbmColumnTiming{5 * ns, 3 * ns};
    config.hbm_topology->device_data_completion = true;
    config.hbm_topology->refresh_window = HbmRefreshWindow{100 * ns, 20 * ns};
    std::vector<std::pair<Address, Time>> starts;
    Memory memory(config, nullptr, [&](const TraceEvent& event) {
        if (std::string_view(event.event) == "hbm_pseudo_read_start")
            starts.emplace_back(event.address, event.time);
    });
    unsigned completed = 0;
    const auto read = [&](Address address) {
        memory.read(Route::hbm, address, 32, [&](Time, bool ok) {
            check(ok, "HBM refresh lost a read");
            ++completed;
        });
    };
    read(0);
    read(256);
    read(512);
    memory.schedule(96 * ns, [&] { read(32); });
    memory.run();
    const std::vector<std::pair<Address, Time>> expected{
        {512, 5 * ns}, {0, 25 * ns}, {256, 27 * ns}, {32, 125 * ns}
    };
    check(starts == expected && completed == 4 && memory.counters().hbm_local_read == 128,
          "Refresh must block a physical channel and every burst must clear before its next refresh");
    std::cout << "refresh-window passed\n";
    return 0;
}

int merged_read_ranges() {
    for (const auto& spans : {std::vector<ReadSpan>{{0, 64}, {32, 96}, {128, 32}},
                              std::vector<ReadSpan>{{128, 32}, {0, 64}, {32, 96}}}) {
        Memory memory(setup(), nullptr);
        unsigned callbacks = 0;
        memory.read_ranges(Route::hbm, spans, [&](Time, bool ok, auto locations) {
            check(ok && locations.empty() && callbacks == 1, "Merged read completion came before its fragment");
            ++callbacks;
        }, [&](ReadSpan span, Time, bool ok, auto location) {
            check(ok && !location && span.address == 0 && span.bytes == 160,
                  "Merged read did not report the union of overlapping and adjacent ranges");
            ++callbacks;
        });
        memory.run();
        const auto& c = memory.counters();
        check(callbacks == 2 && c.read_batches == 1 && c.read_input_spans == 3 &&
              c.read_segments == 1 && c.hbm_local_read == 160, "Merged read accounting failed");
    }
    std::cout << "merged-read-ranges passed\n";
    return 0;
}

int data_accounting() {
    const auto simulate = [](bool tracing) {
        auto config = setup();
        auto controller = *config.hbm_topology;
        controller.trace_bursts = tracing;
        controller.column_timing = HbmColumnTiming{5 * ns, 3 * ns};
        controller.device_data_completion = true;
        config.hbm_topology.reset();
        Memory clock(config, nullptr);
        Time now = 0;
        Counters counters{};
        HbmTopology topology(controller, config.hbm, now, counters, [&](Time at, auto action) {
            clock.schedule(at, [&, at, action = std::move(action)] {
                now = at;
                action();
            });
        }, [](const TraceEvent&) {});

        std::array<Time, 3> finished{};
        topology.enqueue(HbmDirection::write, Route::staged, 0, 128, [&] { finished[0] = now; }, {}, {}, false);
        topology.enqueue(HbmDirection::read, Route::hbm, 256, 128, [&] { finished[1] = now; }, {}, {}, true);
        topology.enqueue(HbmDirection::read, Route::hbm, 512, 128, [&] { finished[2] = now; }, {}, {}, true);
        clock.run();
        check(finished[0] && finished[1] && finished[2] && counters.hbm_read_bursts == 8 &&
              counters.hbm_write_bursts == 4 && counters.hbm_staged_write_bursts == 4 &&
              counters.hbm_gpu_read_wire_fs == 32 * ns && counters.hbm_gpu_read_overlaps_staged_fs > 0,
              "Trace mode hid a burst, completion or data overlap");
        return std::make_tuple(finished, counters.hbm_gpu_read_wire_fs, counters.hbm_gpu_read_overlaps_staged_fs);
    };
    check(simulate(false) == simulate(true), "Suppressing trace events changed timestamps or overlap accounting");
    std::cout << "data-accounting passed\n";
    return 0;
}

int event_order() {
    Memory memory(setup(), nullptr);
    std::vector<unsigned> seen;
    const auto mark = [&](Time at, unsigned value) {
        memory.schedule(at, [&, value] { seen.push_back(value); });
    };
    mark(20 * ns, 4);
    mark(5 * ns, 1);
    mark(Time{1} << 63, 6);
    memory.schedule(5 * ns, [&] {
        seen.push_back(2);
        mark(memory.now(), 3);
        mark(20 * ns, 5);
    });
    memory.run(4 * ns);
    mark(4 * ns, 0);
    memory.run(5 * ns);
    check(seen == std::vector<unsigned>{0, 1, 2, 3}, "Deadline or time-tie ordering changed");
    memory.run();
    check(seen == std::vector<unsigned>{0, 1, 2, 3, 4, 5, 6}, "Future events were reordered");
    std::cout << "event order, equal timestamps and run deadline passed\n";
    return 0;
}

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

int column_timing(bool device_completion) {
    auto config = setup();
    config.hbm_topology->column_timing = HbmColumnTiming{5 * ns, 3 * ns};
    config.hbm_topology->effective_read_service = !device_completion;
    config.hbm_topology->write_data_completion = !device_completion;
    config.hbm_topology->device_data_completion = device_completion;
    if (device_completion) config.hbm.propagation = 191 * ns;
    std::vector<Time> read_columns, write_columns, read_data, write_data, gpu_returns;
    Memory memory(config, nullptr, [&](const TraceEvent& event) {
        const std::string_view name(event.event);
        if (name == "hbm_column_read") read_columns.push_back(event.time);
        else if (name == "hbm_column_write") write_columns.push_back(event.time);
        else if (name == "hbm_pseudo_read_start") read_data.push_back(event.time);
        else if (name == "hbm_pseudo_write_start") write_data.push_back(event.time);
        else if (name == "gpu_return_start") gpu_returns.push_back(event.time);
    });
    Time read_done = 0, write_done = 0;
    memory.read(Route::hbm, 0, 64, [&](Time at, bool ok) {
        check(ok && !read_done, "Read finished twice");
        read_done = at;
    });
    memory.write_local(256, 32, [&](Time at, bool ok) {
        check(ok && !write_done, "Write finished twice");
        write_done = at;
    });
    memory.run();
    check(read_columns == std::vector<Time>{0, 4 * ns} && write_columns == std::vector<Time>{2 * ns},
          "Column commands did not share the expected slots");
    check(read_data == std::vector<Time>{5 * ns, 9 * ns} && write_data == std::vector<Time>{5 * ns},
          "Independent data buses did not overlap or a reserved lane overlapped itself");
    check(read_done == (device_completion ? 17 : 19) * ns && write_done == 9 * ns &&
          memory.counters().hbm_read_bursts == 2 &&
          memory.counters().hbm_write_bursts == 1, "Split column service changed completion or byte accounting");
    if (device_completion)
        check(gpu_returns == std::vector<Time>{13 * ns}, "GPU return did not start at the HBM device boundary");
    std::cout << (device_completion ? "device boundary excludes legacy delay from both directions\n"
                                    : "column timing preserves data resources and the read latency budget\n");
    return 0;
}

int column_turnaround() {
    auto config = setup();
    config.separate_hbm_gpu_return = false;
    auto& topology = *config.hbm_topology;
    topology.column_timing = HbmColumnTiming{5 * ns, 3 * ns};
    topology.device_data_completion = true;
    topology.column_command_turnaround = true;
    topology.read_batch_bursts = 1;
    topology.read_to_write = 4 * ns;
    topology.write_to_read = 7 * ns;
    std::vector<Time> columns, done;
    Memory memory(config, nullptr, [&](const TraceEvent& event) {
        const std::string_view name(event.event);
        if (name == "hbm_column_read" || name == "hbm_column_write") columns.push_back(event.time);
    });
    const auto record = [&](Time at, bool ok) {
        check(ok, "Column turnaround request failed");
        done.push_back(at);
    };
    memory.read(Route::hbm, 0, 32, record);
    memory.write_local(32, 32, record);
    memory.read(Route::hbm, 64, 32, record);
    memory.run();
    check(columns == std::vector<Time>{0, 6 * ns, 13 * ns} && done == std::vector<Time>{9 * ns, 13 * ns, 22 * ns} &&
          memory.counters().hbm_direction_switches == 2,
          "Turnaround must enforce both command spacing and nonoverlapping data transfers");
    std::cout << "column command spacing and data bus occupancy both enforced\n";
    return 0;
}

int data_bus_rate(bool per_pin) {
    auto config = setup();
    config.hbm.propagation = 0;
    config.separate_hbm_gpu_return = false;
    if (per_pin) config.hbm_topology->data_pin_gbps = 2;
    else config.hbm_topology->data_bus_gbps = 64;
    std::vector<Time> end_times;
    Memory memory(config, nullptr, [&](const TraceEvent& event) {
        if (std::string_view(event.event) == "hbm_pseudo_read_end") end_times.push_back(event.time);
    });
    Time finished = 0;
    memory.read(Route::hbm, 0, 128, [&](Time at, bool ok) {
        check(ok && !finished, "HBM read completed more than once");
        finished = at;
    });
    memory.run();
    check(end_times == std::vector<Time>{2 * ns, 4 * ns, 6 * ns, 8 * ns} && finished == 8 * ns &&
          memory.counters().hbm_local_read == 128 && memory.counters().hbm_read_bursts == 4,
          "HBM data-bus rate did not set the burst duration independently of effective service");
    std::cout << "data-bus rate sets the data-window duration\n";
    return 0;
}

int bank_timing(std::string_view mode) {
    auto config = setup();
    config.hbm_local_bytes = config.hbm_capacity = 32 * page_bytes;
    auto& topology = *config.hbm_topology;
    topology.windows.clear();
    topology.device_data_completion = true;
    topology.effective_read_service = true;
    topology.column_timing = HbmColumnTiming{5 * ns, 3 * ns};
    topology.bank_timing = HbmBankTiming{8, 256, 10 * ns, 13 * ns, 30 * ns, 6 * ns, 17 * ns,
                                         4 * ns, 6 * ns, 35 * ns, 2 * ns, 3 * ns};
    topology.bank_row_lookahead = mode == "bank-lookahead" || mode == "bank-lookahead-conflict" ||
                                  mode == "bank-lookahead-reopen";
    const bool write_recovery = mode == "bank-write-recovery" || mode == "bank-group-write-recovery";
    topology.bank_group_interleave = mode == "bank-group-interleave" || mode == "bank-group-write-recovery";
    if (topology.bank_row_lookahead) topology.read_queue_bursts = 3;
    if (mode == "bank-activation-window") topology.bank_timing->faw = 100 * ns;
    std::vector<Time> activations, precharges, done;
    Memory memory(config, nullptr, [&](const TraceEvent& event) {
        const std::string_view name(event.event);
        if (name == "hbm_bank_activate") activations.push_back(event.time);
        if (name == "hbm_bank_precharge") precharges.push_back(event.time);
    });
    const auto record = [&](Time at, bool ok) {
        check(ok, "Bank timing request failed");
        done.push_back(at);
    };
    if (write_recovery) {
        memory.write_local(0, 32, record);
        memory.schedule(13 * ns, [&] { memory.read(Route::hbm, 8192, 32, record); });
    } else {
        memory.read(Route::hbm, 0, 32, record);
        if (mode == "bank-activation-window") {
            for (Address bank = 1; bank < 5; ++bank) memory.read(Route::hbm, 1024 * bank, 32, record);
        } else {
            const Address second = mode == "bank-same-row" || mode == "bank-group-interleave" ? 32 :
                mode == "bank-different" || mode == "bank-lookahead" || mode == "bank-lookahead-reopen" ? 1024 : 8192;
            memory.read(Route::hbm, second, 32, record);
            if (mode == "bank-group-interleave") memory.read(Route::hbm, 64, 32, record);
            if (mode == "bank-lookahead-conflict") memory.read(Route::hbm, 1024, 32, record);
            if (mode == "bank-lookahead-reopen") memory.schedule(100 * ns, [&] {
                memory.read(Route::hbm, 8192, 32, record);
                memory.read(Route::hbm, 9216, 32, record);
            });
        }
    }
    memory.run();
    const auto& counts = memory.counters();
    check(counts.hbm_bank_activations == activations.size() && counts.hbm_bank_precharges == precharges.size(),
          "Bank counters did not match issued commands");
    if (mode == "bank-same-row")
        check(activations == std::vector<Time>{0} && precharges.empty() && counts.hbm_bank_row_hits == 1 &&
              done == std::vector<Time>{21 * ns, 25 * ns}, "An open row did not serve a row hit");
    else if (mode == "bank-different")
        check(activations == std::vector<Time>{0, 12 * ns} && precharges.empty() &&
              done == std::vector<Time>{21 * ns, 33 * ns}, "Different bank did not activate during earlier data service");
    else if (mode == "bank-group-interleave")
        check(activations == std::vector<Time>{0, 12 * ns} && precharges.empty() && counts.hbm_bank_row_hits == 1 &&
              done == std::vector<Time>{21 * ns, 33 * ns, 37 * ns},
              "Consecutive bursts must alternate groups and reuse the original row");
    else if (mode == "bank-lookahead")
        check(activations == std::vector<Time>{0, 8 * ns} && precharges.empty() &&
              done == std::vector<Time>{21 * ns, 29 * ns} && counts.hbm_bank_early_activations == 1,
              "Ready independent bank did not activate ahead of the head request");
    else if (mode == "bank-lookahead-conflict")
        check(activations == std::vector<Time>{0, 8 * ns, 45 * ns} && precharges == std::vector<Time>{32 * ns} &&
              done == std::vector<Time>{21 * ns, 66 * ns, 70 * ns} && counts.hbm_bank_early_activations == 1,
              "Lookahead bypassed a same-bank conflict or changed FIFO data order");
    else if (mode == "bank-lookahead-reopen")
        check(precharges == std::vector<Time>{100 * ns, 102 * ns} && counts.hbm_bank_early_precharges == 1 &&
              done == std::vector<Time>{21 * ns, 29 * ns, 134 * ns, 142 * ns},
              "Lookahead did not prepare the other bank without changing FIFO data order");
    else if (mode == "bank-row-conflict")
        check(activations == std::vector<Time>{0, 45 * ns} && precharges == std::vector<Time>{32 * ns} &&
              done == std::vector<Time>{21 * ns, 66 * ns}, "Conflicting row bypassed precharge or activation timing");
    else if (write_recovery)
        check(activations == std::vector<Time>{0, 49 * ns} && precharges == std::vector<Time>{36 * ns} &&
              done == std::vector<Time>{19 * ns, 70 * ns}, "Precharge bypassed write recovery");
    else
        check(activations.size() == 5 && activations[4] >= 102 * ns && precharges.empty() && done.size() == 5,
              "Fifth activation bypassed the activation window");
    std::cout << mode;
    for (const auto time : done) std::cout << ',' << double(time) / ns;
    std::cout << '\n';
    return 0;
}

int bank_stream(std::string_view mode) {
    constexpr Address bytes = 256 * 1024 * 1024;
    auto config = setup();
    config.hbm_local_bytes = config.hbm_capacity = bytes;
    config.separate_hbm_gpu_return = false;
    HbmTopologyConfig topology{40, 256, 64, 64, 16, 661376, 13889000, 6614000};
    topology.column_timing = HbmColumnTiming{14 * ns, 4 * ns};
    topology.device_data_completion = true;
    topology.data_pin_gbps = 3.024;
    if (mode == "refresh-stream")
        topology.refresh_window = HbmRefreshWindow{3900 * ns, 350 * ns};
    else if (mode != "bank-stream-control")
        topology.bank_timing = HbmBankTiming{32, 1024, 14 * ns, 14 * ns, 34 * ns, 6 * ns, 16 * ns,
                                             4 * ns, 6 * ns, 30 * ns, ns, 2 * ns};
    topology.bank_row_lookahead = mode == "bank-stream-lookahead" || mode == "bank-stream-interleave-lookahead";
    topology.bank_group_interleave = mode == "bank-stream-interleave" || mode == "bank-stream-interleave-lookahead";
    config.hbm_topology = topology;
    Memory memory(config, nullptr);
    Time finish = 0;
    memory.read(Route::hbm, 0, bytes, [&](Time at, bool ok) {
        check(ok && !finish, "Streaming read did not complete exactly once");
        finish = at;
    });
    memory.run();
    const auto& c = memory.counters();
    check(finish && c.hbm_read_bursts * 32 == bytes, "Streaming HBM burst accounting failed");
    std::cout << mode << ',' << bytes << ',' << double(finish) / ns << ',' << bytes / (double(finish) / ns)
              << ',' << c.hbm_bank_activations << ',' << c.hbm_bank_early_activations << ','
              << c.hbm_bank_early_precharges << '\n';
    return 0;
}

}  // namespace

int sc_main(int argc, char** argv) {
    check(argc == 2 || argc == 3, "Expected scenario and optional event CSV");
    const std::string_view mode(argv[1]);
    if (mode == "event-order") return event_order();
    if (mode == "refresh-window") return refresh_window();
    if (mode == "merged-read-ranges") return merged_read_ranges();
    if (mode == "data-accounting") return data_accounting();
    if (mode == "map" || mode == "page-map") return cross_windows(mode == "page-map");
    if (mode == "column-timing" || mode == "device-data-completion")
        return column_timing(mode == "device-data-completion");
    if (mode == "column-turnaround") return column_turnaround();
    if (mode == "data-bus-rate" || mode == "data-pin-rate") return data_bus_rate(mode == "data-pin-rate");
    if (mode == "bank-same-row" || mode == "bank-different" || mode == "bank-row-conflict" ||
        mode == "bank-write-recovery" || mode == "bank-activation-window" || mode == "bank-lookahead" ||
        mode == "bank-lookahead-conflict" || mode == "bank-lookahead-reopen" ||
        mode == "bank-group-interleave" || mode == "bank-group-write-recovery")
        return bank_timing(mode);
    if (mode == "refresh-stream" || mode == "bank-stream-control" || mode == "bank-stream-fifo" || mode == "bank-stream-lookahead" ||
        mode == "bank-stream-interleave" || mode == "bank-stream-interleave-lookahead")
        return bank_stream(mode);
    if (mode == "credits") return credits();
    const bool device_staged = mode.substr(0, 7) == "device-";
    const auto scenario = device_staged ? mode.substr(7) : mode;
    const bool solo = scenario == "solo";
    const bool column_staged = scenario == "column-same" || scenario == "column-peer" ||
                               scenario == "column-independent" || scenario == "column-multi";
    const bool write_data_completion = mode == "write-data-completion" || column_staged;
    const bool same = scenario == "same" || scenario == "write-data-completion" || scenario == "column-same";
    const bool peer = scenario == "peer" || scenario == "column-peer";
    const bool independent = scenario == "independent" || scenario == "column-independent";
    const bool fairness = scenario == "fairness";
    const bool multi = scenario == "multi" || scenario == "column-multi";
    check(solo || same || peer || independent || fairness || multi, "Unknown HBM test");
    check(!device_staged || column_staged, "The device completion test requires column timing");
    const Address local = multi ? 768 : independent ? 512 : peer ? 256 : 0;
    const Address local_bytes = fairness ? 128 : payload;
    const auto local_lane = local / 256;
    auto config = setup();
    config.hbm_topology->write_data_completion = write_data_completion && !device_staged;
    config.hbm_topology->device_data_completion = device_staged;
    if (device_staged) config.hbm.propagation = 191 * ns;
    if (column_staged) config.hbm_topology->column_timing = HbmColumnTiming{5 * ns, 3 * ns};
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
        const bool is_column = name == "hbm_column_write" || name == "hbm_column_read";
        const bool is_data = name == "hbm_pseudo_write_start" || name == "hbm_pseudo_read_start";
        if (column_staged ? is_column : is_data) {
            const auto channel = event.request_id / 2;
            check(event.time >= next_command.at(channel), "Shared command slot was double used");
            next_command[channel] = event.time + config.hbm_topology->command_interval;
        }
        if (!is_data) return;

        const auto lane = event.request_id;
        check(event.time >= last_data_end.at(lane), "Two data bursts overlap on the same pseudo-channel");
        last_data_end[lane] = event.time + 4 * ns;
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
    if (peer) check(wait == (column_staged ? 5 * ns : 3 * ns / 2) && overlap,
                    "Peer missed the expected command timing or data overlap");
    if (multi) check(overlap == c.hbm_gpu_read_wire_fs, "Overlapping writes lost data-bus overlap");
    if (independent) check(wait == (column_staged ? 5 * ns : 0) && overlap &&
                           gpu_done - issue == (device_staged ? 17 : 23) * ns,
                           "Independent controller stalled GPU read");
    if (solo) check(!wait && gpu_done - issue == 23 * ns, "Read-only completion differed");
    std::cout << mode << ',' << double(wait) / ns << ',' << double(gpu_done - issue) / ns << ','
              << double(overlap) / ns << ',' << c.hbm_read_bursts << ',' << c.hbm_write_bursts << ','
              << c.hbm_upstream_wait_bursts << '\n';
    return 0;
}
