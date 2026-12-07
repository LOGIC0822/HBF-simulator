#include "systemc_device.hpp"

#include <algorithm>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <systemc>

using namespace hbf_hybrid;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

constexpr Address chunk = hbf_default_read_bytes;
using Range = std::pair<Address, Address>;

void verify_ranges(std::string_view mode, Config settings, SystemCDevice& device) {
    std::vector<Range> transactions;
    std::map<Address, Time> completed, published;
    std::set<Address> fragments;
    Time finished = 0;
    Memory memory(settings, &device, [&](const TraceEvent& event) {
        const std::string_view name(event.event);
        if (name == "sdk_read_transaction_accept") transactions.emplace_back(event.address, event.bytes);
        if (name == "sdk_complete")
            check(completed.emplace(event.address, event.time).second, "SDK page completed twice");
        if (name == "hbm_replica_ready" || name == "lhb_page_ready")
            check(published.emplace(event.replica.value().source_page, event.time).second, "Page was published twice");
    });
    std::vector<ReadSpan> spans;
    std::vector<Range> expected;
    Route route = Route::direct;
    if (mode == "contiguous" || mode == "cap-4") {
        route = Route::staged;
        spans = {{0, chunk}};
        if (mode == "contiguous") expected = {{0, chunk}};
        else for (Address page = 0; page < chunk; page += page_bytes) expected.emplace_back(page, page_bytes);
    } else if (mode == "sparse") {
        for (Address page = 0; page < chunk; page += 2*page_bytes) {
            spans.push_back({page, page_bytes});
            expected.emplace_back(page, page_bytes);
        }
        std::reverse(spans.begin(), spans.end());
    } else if (mode == "tail") {
        spans = {{0, 2*chunk+3*page_bytes}};
        expected = {{0, chunk}, {chunk, chunk}, {2*chunk, 3*page_bytes}};
    } else if (mode == "boundary") {
        spans = {{chunk-page_bytes, 3*page_bytes}};
        expected = {{chunk-page_bytes, page_bytes}, {chunk, 2*page_bytes}};
    } else if (mode == "unaligned") {
        spans = {{page_bytes/2, 3*page_bytes}};
        for (Address page = 0; page < 4*page_bytes; page += page_bytes) expected.emplace_back(page, page_bytes);
    } else {
        check(mode == "objects", "Unknown case");
        spans = {{0, chunk/2}, {chunk/2, chunk/2}};
        expected = {{0, chunk/2}, {chunk/2, chunk/2}};
    }
    if (mode == "objects") {
        memory.register_source(0, chunk/2);
        memory.register_source(chunk/2, chunk/2);
    } else {
        memory.register_source(0, 3*chunk);
    }
    memory.read_ranges(route, spans, [&](Time at, bool ok, auto locations) {
        check(ok && !finished && locations.size() == completed.size(), "Joined request completed incorrectly");
        finished = at;
    }, [&](ReadSpan actual, Time at, bool ok, auto where) {
        check(ok && where && fragments.insert(where->source_page).second, "Missing or duplicate page callback");
        check(published.at(where->source_page) <= at && actual.address >= where->source_page &&
              actual.address + actual.bytes <= where->source_page + page_bytes, "Invalid page fragment");
    });
    memory.run();
    Address bytes = 0;
    for (const auto& [base, size] : expected) {
        bytes += size;
        for (Address p = base; p < base+size; p += page_bytes)
            check(completed.at(p) <= published.at(p) && published.at(p) <= finished, "Early publish or missing callback");
    }
    const auto& c = memory.counters();
    check(transactions == expected && completed.size() == bytes/page_bytes && fragments.size() == completed.size() &&
          c.hbf_submitted == bytes/page_bytes && c.hbf_sdk_read_requests == expected.size() &&
          c.hbf_read_bytes == bytes && !c.sdk_failures, "Incorrect physical transaction or page accounting");
    std::cout << mode << " sdk_requests=" << c.hbf_sdk_read_requests << " pages=" << c.hbf_submitted
              << " completion_fs=" << finished << '\n';
}

void verify_cold_start(std::string_view mode, Config settings, SystemCDevice& device) {
    const bool spaced = mode == "cold-spaced";
    const bool enabled = mode == "cold-contiguous";
    settings.hbf_rx_prime = mode != "cold-disabled";
    std::vector<Range> accepted, expected;
    std::vector<Address> addresses = spaced ? std::vector<Address>{0, 2*chunk, 4*chunk}
                                            : std::vector<Address>{0, chunk, 2*chunk};
    unsigned callbacks = 0;
    const auto first_monitor = [&](const TraceEvent& e) {
        if (std::string_view(e.event) == "sdk_read_transaction_accept") {
            check(e.time == 0, "Cold submissions were delayed in simulated time");
            accepted.emplace_back(e.address,e.bytes);
        }
    };
    Memory memory(settings, &device, first_monitor);
    memory.register_source(0, 5*chunk);
    for (const auto address : addresses) {
        memory.prepare_staged_pages(address, chunk, [&](Time, bool ok) {
            check(ok, "Cold start lost a completion");
            ++callbacks;
        });
        if (enabled && address < 2*chunk) {
            expected.emplace_back(address, chunk/2);
            expected.emplace_back(address+chunk/2, chunk/2);
        } else {
            expected.emplace_back(address, chunk);
        }
    }
    memory.run();
    const auto& counts = memory.counters();
    check(callbacks == 3 && accepted == expected && counts.hbf_read_bytes == 3*chunk &&
          counts.hbm_replica_write == counts.rx_read && counts.rx_read == counts.rx_write &&
          counts.rx_write == 3*chunk && !counts.sdk_failures, "Cold start changed bytes or credit accounting");
    std::cout << mode << " sdk_requests=" << accepted.size() << " pages=" << counts.hbf_submitted << '\n';
}

void verify_mixed(Config settings, SystemCDevice& device) {
    settings.device_credits = 34;
    settings.rx_capacity = chunk;
    settings.tx_capacity = 2*page_bytes;
    settings.sram_capacity = settings.rx_capacity + settings.lhb_capacity +
                             (settings.tx_in_hbm ? 0 : settings.tx_capacity);
    unsigned active = 0, reads = 0, writes = 0, grouped = 0;
    bool overlap = false;
    std::set<std::uint64_t> write_ids;
    Memory memory(settings, &device, [&](const TraceEvent& event) {
        const std::string_view name(event.event);
        if (name == "sdk_accept" || name == "sdk_write_accept") {
            check(++active <= settings.device_credits, "Device page credit exceeded");
            if (name == "sdk_write_accept") {
                check(event.bytes == page_bytes && write_ids.insert(event.request_id).second, "Invalid write transaction");
                overlap |= active > write_ids.size();
            }
        }
        if (name == "sdk_complete" || name == "sdk_write_ack") {
            check(active > 0, "Released a nonexistent device credit");
            --active;
            if (name == "sdk_write_ack") check(write_ids.erase(event.request_id) == 1, "ACK did not match a write");
        }
        if (name == "sdk_read_transaction_accept" && event.bytes == chunk) ++grouped;
    });
    memory.register_source(0, 2*chunk);
    for (unsigned epoch = 0; epoch < 2; ++epoch) {
        const Address base = epoch*chunk;
        memory.prepare_staged_pages(base, chunk, [&](Time, bool ok) {
            check(ok, "Staged range did not finish");
            ++reads;
        });
        for (unsigned i = 0; i < 4; ++i) {
            memory.writeback_page(0, 16*chunk + (epoch*4+i)*page_bytes, [&](Time, bool ok) {
                check(ok, "Write did not ACK");
                ++writes;
            });
        }
        memory.run();
        check(!active && write_ids.empty() && reads == epoch+1 && writes == (epoch+1)*4, "Read/write credit leak");
    }
    const auto& c = memory.counters();
    check(overlap && grouped == 2 && c.hbf_read_bytes == 2*chunk && c.hbf_write_bytes == 8*page_bytes &&
          c.rx_read == 2*chunk && c.rx_write == 2*chunk && c.hbm_replica_write == 2*chunk &&
          c.tx_read == 8*page_bytes && c.tx_write == 8*page_bytes &&
          c.peak_tx_bytes == settings.tx_capacity && c.peak_rx_bytes == settings.rx_capacity && !c.sdk_failures,
          "Mixed read/write traffic or buffer accounting is inconsistent");
    std::cout << "mixed sdk_groups=" << grouped << " reads=" << reads << " writes=" << writes
              << " residual_credits=" << active << '\n';
}
}  // namespace

int sc_main(int argc, char** argv) {
    check(argc == 2, "Expected a read coalescing test case");
    const std::string_view mode(argv[1]);
    SystemCDevice device;
    Config settings{};
    settings.hbm = {1766, 191*fs_per_ns};
    settings.sram = {512, 4*fs_per_ns};
    settings.rx = PortTiming{3072, 4*fs_per_ns};
    settings.hbm_local_bytes = page_bytes;
    settings.hbm_capacity = 8*chunk;
    settings.lhb_capacity = settings.rx_capacity = 3*chunk;
    settings.sram_capacity = settings.lhb_capacity + settings.rx_capacity;
    settings.device_credits = 96;
    if (mode == "cap-4") settings.hbf_read_max_bytes = page_bytes;
    if (mode == "cold-contiguous" || mode == "cold-spaced" || mode == "cold-disabled") {
        verify_cold_start(mode, settings, device);
    } else if (mode == "mixed-sram" || mode == "mixed-hbm") {
        settings.tx_in_hbm = mode == "mixed-hbm";
        verify_mixed(settings, device);
    } else {
        verify_ranges(mode, settings, device);
    }
    return 0;
}
