#include "systemc_device.hpp"

#include <stdexcept>
#include <string_view>

#include <systemc>

using namespace hbf_hybrid;

namespace {

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

}  // namespace

int sc_main(int argc, char** argv) {
    const std::string_view controller = argc == 3 ? argv[2] : "";
    check(argc == 2 || (argc == 3 && (controller == "grouped" || controller == "topology")),
          "Expected sram, hbm or hbm-lhb and optional grouped or topology mode");
    const std::string_view placement(argv[1]);
    check(placement == "sram" || placement == "hbm" || placement == "hbm-lhb", "Unknown buffer placement");
    SystemCDevice device;
    Config c{};
    c.hbm = {1024, 190 * fs_per_ns};
    c.sram = {512, 4 * fs_per_ns};
    c.hbm_local_bytes = 2 * page_bytes;
    c.lhb_capacity = page_bytes;
    c.tx_capacity = page_bytes;
    c.lhb_in_hbm = placement == "hbm-lhb";
    c.tx_in_hbm = placement != "sram";
    c.rx_capacity = c.lhb_in_hbm ? 0 : page_bytes;
    const Address hbm_lhb_bytes = c.lhb_in_hbm ? c.lhb_capacity : 0;
    const Address hbm_tx_bytes = c.tx_in_hbm ? c.tx_capacity : 0;
    c.hbm_capacity = c.hbm_local_bytes + c.rx_capacity + hbm_lhb_bytes + hbm_tx_bytes;
    c.sram_capacity = c.lhb_capacity + c.rx_capacity + c.tx_capacity - hbm_lhb_bytes - hbm_tx_bytes;
    c.device_credits = 2;
    if (controller == "grouped") c.hbm_channels = HbmChannelConfig{4, 256, 13 * fs_per_ns, 7 * fs_per_ns};
    if (controller == "topology")
        c.hbm_topology = HbmTopologyConfig{2, 256, 4, 4, 4, 2 * fs_per_ns, 13 * fs_per_ns, 7 * fs_per_ns, {}, true};

    constexpr Address first_target = 128 * page_bytes;
    constexpr Address second_target = 129 * page_bytes;
    unsigned writes = 0, reads = 0;
    Time prior_ack = 0;
    Address hbm_service = 0, sram_service = 0;
    Memory m(c, &device, [&](const TraceEvent& event) {
        const std::string_view name(event.event);
        if (name == "hbm_bus_end" || name == "hbm_group_end" ||
            name == "hbm_pseudo_read_end" || name == "hbm_pseudo_write_end") hbm_service += event.bytes;
        if (name == "sram_port_end") sram_service += event.bytes;
    });
    m.register_source(0, page_bytes);
    m.read(Route::direct, 0, 64, [&](Time, bool ok) {
        check(ok, "Concurrent read failed");
        ++reads;
    });
    m.write_local(0, 2 * page_bytes, [&](Time, bool ok) {
        check(ok, "HBM source write failed");
        const auto ack = [&](Time t, bool success) {
            check(success && t > prior_ack, "Missing or unordered ACK with one TX slot");
            ++writes;
            prior_ack = t;
        };
        m.writeback_page(0, first_target, ack);
        m.writeback_page(page_bytes, second_target, ack);
        try {
            m.register_source(second_target, page_bytes);
            throw std::runtime_error("Pending destination was accepted as an immutable read source");
        } catch (const std::invalid_argument&) {
        }
    });
    m.run_until([&] { return reads == 1 && writes == 2; });

    const auto& count = m.counters();
    check(!count.hbm_gpu_read_wire_fs, "Buffer traffic was counted as a local GPU read");
    check(count.hbf_submitted == 1 && count.hbf_read_bytes == page_bytes &&
          count.hbf_write_submitted == 2 && count.hbf_write_bytes == 2 * page_bytes &&
          count.writeback_hbm_read == 2 * page_bytes && count.tx_write == 2 * page_bytes &&
          count.tx_read == 2 * page_bytes && count.peak_tx_bytes == page_bytes &&
          count.peak_device_reads == 1 && count.sdk_failures == 0,
          "Mixed read/write accounting is inconsistent");
    const Address tx_traffic = 4 * page_bytes;
    const Address lhb_traffic = page_bytes + 64;
    check(hbm_service == 4 * page_bytes + (c.tx_in_hbm ? tx_traffic : 0) + (c.lhb_in_hbm ? lhb_traffic : 0) &&
          sram_service == (c.tx_in_hbm ? 0 : tx_traffic) + (c.lhb_in_hbm ? 0 : lhb_traffic),
          "Traffic did not use the configured LHB and TX ports");

    m.register_source(first_target, page_bytes);
    bool reread = false;
    m.read(c.lhb_in_hbm ? Route::direct : Route::staged, first_target, 64, [&](Time, bool ok) { reread = ok; });
    m.run();
    check(reread, "Failed to read the newly registered HBF page through the SDK");
    try {
        m.writeback_page(0, first_target, [](Time, bool) {});
        throw std::runtime_error("Write was accepted over an immutable source");
    } catch (const std::invalid_argument&) {
    }
    return 0;
}
