#include "memory.hpp"
#include "systemc_device.hpp"

#include <algorithm>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <systemc>

using namespace hbf_hybrid;

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

const char* route_name(Route route) {
    if (route == Route::staged) return "staged";
    if (route == Route::direct) return "direct";
    return "hbm";
}

}  // namespace

int sc_main(int argc, char** argv) {
    check((argc == 10 || argc == 11), "Usage: read_probe ROUTE REQUEST_KIB APP_QD REQUEST_COUNT HBM_GBPS LAYOUT D2D_GBPS TRACE_OR_DASH MAX_READ_KIB [fifo|forward]");
    const std::string_view mode(argv[1]);
    check(mode == "prepare" || mode == "hbm" || mode == "staged" || mode == "direct" || mode == "mixed",
          "Unknown route");
    const Address payload = std::stoull(argv[2]) * 1024;
    const auto qd = std::stoull(argv[3]);
    const auto count = std::stoull(argv[4]);
    const double hbm = std::stod(argv[5]);
    const std::string_view layout(argv[6]);
    const double d2d = std::stod(argv[7]);
    const bool sparse = layout == "gap" || layout == "random";
    check(layout == "padded" || layout == "packed" || layout == "cross" || sparse, "Unknown address layout");
    check(!sparse || (payload == page_bytes && mode != "prepare"), "Sparse mode expects a 4 KiB data read");
    check(payload && payload <= 128*1024 && qd && count && hbm > 0, "Invalid workload");
    check(layout != "cross" || payload >= page_bytes, "Cross-page layout needs a page or more");
    check(mode != "prepare" || layout == "padded", "Calibration expects disjoint pages");
    const auto pages_per_request = (payload+page_bytes-1)/page_bytes;
    const auto stride = layout == "packed" ? payload : (pages_per_request+(layout == "cross" || sparse))*page_bytes;
    const auto bytes = count*stride;
    const auto expected_pages = sparse ? count : (bytes+page_bytes-1)/page_bytes;
    std::vector<Address> order(count);
    std::iota(order.begin(), order.end(), 0);
    if (layout == "random") {
        std::mt19937 rng(7403);
        std::shuffle(order.begin(), order.end(), rng);
    }
    const auto queue_pages = std::min<unsigned long long>(4096, qd*(pages_per_request+1));
    Config config{};
    config.hbm = {hbm, 191*fs_per_ns};
    config.sram = {3072, 4*fs_per_ns};
    // Each staged page goes through the same RX port twice, once in each direction.
    config.rx = PortTiming{3072, 4*fs_per_ns};
    config.hbm_capacity = hbm == 883 ? 40'000'000'000 : 80'000'000'000;
    config.hbm_local_bytes = mode == "hbm" ? bytes : 0;
    config.max_replica_bytes = std::max<Address>(page_bytes, queue_pages*2*page_bytes);
    config.lhb_capacity = config.rx_capacity = 2*queue_pages*page_bytes;
    config.sram_capacity = config.lhb_capacity + config.rx_capacity;
    config.device_credits = std::min<unsigned long long>(4096, qd*pages_per_request);
    const auto max_read_kib = std::stoull(argv[9]);
#ifndef HBF_BASELINE
    config.hbf_read_max_bytes = max_read_kib*1024;
    if (argc == 11) {
        const std::string_view policy(argv[10]);
        check(policy=="fifo" || policy=="forward", "Unknown RX policy");
        config.hbf_rx_forward_first = policy!="fifo";
    }
#else
    check(max_read_kib == 4, "Baseline always submits 4 KiB");
#endif
    if (d2d > 0) config.hbf_return = PortTiming{d2d, 20*fs_per_ns};

    std::ofstream trace;
    if (std::string_view(argv[8]) != "-") {
        trace.open(argv[8]);
        check(trace.is_open(), "Cannot open trace");
        trace << "time_fs,event,route,address,bytes,request_id,source_page,target_page,generation\n";
    }
    auto device = mode == "hbm" ? nullptr : std::make_unique<SystemCDevice>();
    Time sdk_end = 0, hbm_ready = 0, started = 0, last = 0;
    Address staged_published = 0, direct_published = 0, completed = 0;
    Memory memory(config, device.get(), [&](const TraceEvent& event) {
        const std::string_view name(event.event);
        if (name == "sdk_complete") sdk_end = std::max(sdk_end,event.time);
        if (name == "hbm_replica_ready") {
            hbm_ready = std::max(hbm_ready,event.time);
            staged_published += event.bytes;
        }
        if (name == "lhb_page_ready") direct_published += event.bytes;
        if (!trace.is_open()) return;
        trace << event.time << ',' << event.event << ',' << route_name(event.route) << ','
              << event.address << ',' << event.bytes << ',' << event.request_id;
        if (event.replica) {
            trace << ',' << event.replica->source_page << ',' << event.replica->target_page
                  << ',' << event.replica->generation;
        } else {
            trace << ",,,";
        }
        trace << '\n';
    });
    if (device) memory.register_source(0, bytes);
    std::function<void()> issue;
    const auto complete = [&](Time now, bool ok) {
        check(ok, "Read did not complete");
        ++completed;
        last = std::max(last, now);
        if (started < count) memory.schedule(now, issue);
    };
    issue = [&] {
        const auto index = order.at(started++);
        const Address address = index*stride + (layout == "cross" ? page_bytes/2 : 0);
        if (mode == "prepare") {
#ifdef HBF_BASELINE
            const auto left = std::make_shared<Address>(pages_per_request);
            for (Address i=0; i<pages_per_request; ++i)
                memory.prepare_staged(address+i*page_bytes, [&,left](Time now,bool ok) {
                    check(ok, "Read did not complete");
                    if (--*left == 0) complete(now, ok);
                });
#else
            memory.prepare_staged_pages(address, pages_per_request*page_bytes, complete);
#endif
        } else {
            Route route = Route::hbm;
            if (mode == "staged" || (mode == "mixed" && index % 2 == 0)) route = Route::staged;
            if (mode == "direct" || (mode == "mixed" && index % 2 == 1)) route = Route::direct;
            memory.read(route, address, payload, complete);
        }
    };
    for (Address i = 0; i < std::min(qd,count); ++i) issue();
    memory.run();
    const auto& c = memory.counters();
    check(completed == count && started == count && last > 0 && !c.sdk_failures, "Incomplete run");
    check(c.hbf_read_bytes == c.hbf_submitted*page_bytes, "SDK byte accounting mismatch");
    check(staged_published == c.hbm_replica_write && direct_published == c.lhb_write, "Publish byte accounting mismatch");
    if ((layout == "padded" || sparse) && (mode == "prepare" || mode == "staged" || mode == "direct"))
        check(c.hbf_read_bytes == expected_pages*page_bytes, "Expected untouched cold pages exactly once");
#ifdef HBF_BASELINE
    const auto transactions = c.hbf_submitted;
#else
    const auto transactions = c.hbf_sdk_read_requests;
#endif
    if (sparse) check(transactions == c.hbf_submitted, "Sparse pages were packed");
    std::cout << "mode,request_kib,app_qd,completed,hbm_gbps,layout,d2d_gbps,device_credit,peak_device_reads,"
                 "sdk_transactions,sdk_pages,sdk_bytes,useful_bytes,device_finish_fs,hbm_ready_fs,consumer_finish_fs,"
                 "hbm_replica_write,hbm_replica_read,lhb_write,lhb_read,rx_write,rx_read,peak_rx_bytes,sdk_busy\n"
              << mode << ',' << payload/1024 << ',' << qd << ',' << completed << ',' << hbm << ',' << layout << ','
              << d2d << ',' << config.device_credits << ',' << c.peak_device_reads << ',' << transactions << ',' << c.hbf_submitted
              << ',' << c.hbf_read_bytes << ',' << count*payload << ',' << sdk_end << ',' << hbm_ready << ','
              << last << ',' << c.hbm_replica_write << ',' << c.hbm_replica_read << ',' << c.lhb_write
              << ',' << c.lhb_read << ',' << c.rx_write << ',' << c.rx_read << ',' << c.peak_rx_bytes
              << ',' << c.sdk_busy << '\n';
    return 0;
}
