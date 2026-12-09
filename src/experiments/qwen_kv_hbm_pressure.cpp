#include "memory.hpp"
#include "systemc_device.hpp"
#include <systemc>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using namespace hbf_hybrid;
constexpr Address mib = 1ull << 20;
constexpr Address buffer_bytes = 8 * mib;
constexpr Address tx_bytes = 64 * 1024;
constexpr unsigned tx_slots = tx_bytes / page_bytes;
constexpr unsigned cold_reads = 512 - tx_slots;
constexpr Address local_chunk = 256 * 1024;
constexpr Address pressure_base = 4ull << 30;
constexpr Address pressure_span = 1ull << 30;
constexpr unsigned pressure_depth = 64;
constexpr Time warmup_fs = 16'000 * fs_per_ns;
constexpr double hbm_rate = 1935, sram_rate = 2048;

void require(bool ok, const char* context) {
    if (!ok) throw std::runtime_error(context);
}

Config make_config(bool in_hbm) {
    Config c{};
    c.hbm = {hbm_rate, 190 * fs_per_ns};
    c.gpu_return = {hbm_rate, 0};
    c.sram = {sram_rate, 4 * fs_per_ns};
    c.hbm_capacity = 80'000'000'000;
    c.hbm_local_bytes = 8ull << 30;
    c.lhb_capacity = buffer_bytes - tx_bytes;
    c.tx_capacity = tx_bytes;
    c.lhb_in_hbm = c.tx_in_hbm = in_hbm;
    c.sram_capacity = in_hbm ? 0 : buffer_bytes;
    c.device_credits = cold_reads + tx_slots;
    c.max_replica_bytes = 0;
    return c;
}

void set_sram_layout(Config& config, char** values) {
    const auto capacity = [](std::string_view value) {
        Address bytes;
        const auto end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, bytes);
        require(result.ec == std::errc{} && result.ptr == end && bytes % page_bytes == 0,
                "SRAM capacities must be nonnegative byte counts aligned to 4 KiB");
        return bytes;
    };
    const auto rate = [](const std::string& value) {
        std::size_t used;
        const auto gbps = std::stod(value, &used);
        require(used == value.size() && std::isfinite(gbps) && gbps >= 0, "Invalid SRAM port bandwidth");
        return gbps;
    };
    config.sram_capacity = capacity(values[0]);
    config.lhb_capacity = capacity(values[1]);
    config.tx_capacity = capacity(values[2]);
    config.rx_capacity = capacity(values[3]);
    config.sram.bytes_per_ns = rate(values[4]);
    const auto write = rate(values[5]);
    if (write > 0) config.sram_write = PortTiming{write, config.sram.propagation};
}

class ReadStream {
public:
    ReadStream(Memory& memory, Route route, Address bytes, Address chunk, unsigned depth, Address base = 0)
        : memory_(memory), route_(route), bytes_(bytes), chunk_(chunk), base_(base), depth_(depth) {}

    void start() {
        for (unsigned i = 0; i < depth_; ++i) issue();
    }

    bool done() const { return finished_ == bytes_; }
    Time end_fs = 0;

private:
    void issue() {
        if (issued_ == bytes_) return;
        const Address offset = issued_;
        const Address bytes = std::min(chunk_, bytes_ - issued_);
        issued_ += bytes;
        memory_.read(route_, base_ + offset, bytes, [this, bytes](Time now, bool ok) {
            require(ok, "Reference read failed");
            finished_ += bytes;
            end_fs = now;
            issue();
        });
    }

    Memory& memory_;
    Route route_;
    Address bytes_, chunk_, base_, issued_ = 0, finished_ = 0;
    unsigned depth_;
};

class WriteStream {
public:
    WriteStream(Memory& memory, Address bytes, unsigned depth) :
        memory_(memory), pages_(bytes / page_bytes), depth_(depth) {}
    void start() {
        for (unsigned i = 0; i < depth_; ++i) issue();
    }
    bool done() const { return acks == pages_; }
    Address acks = 0;
    Time ack_1_fs = 0, ack_8m_fs = 0, ack_32m_fs = 0, last_ack_fs = 0;

private:
    void issue() {
        if (next_ == pages_) return;
        const Address page = next_++ * page_bytes;
        memory_.writeback_page(page, page, [this](Time now, bool ok) {
            require(ok, "Reference writeback failed");
            ++acks;
            if (acks == 1) ack_1_fs = now;
            if (acks == 8 * mib / page_bytes) ack_8m_fs = now;
            if (acks == 32 * mib / page_bytes) ack_32m_fs = now;
            last_ack_fs = now;
            issue();
        });
    }

    Memory& memory_;
    Address pages_, next_ = 0;
    unsigned depth_;
};

class Pressure {
public:
    Pressure(Memory& memory, unsigned load) : memory_(memory),
        interval_(load ? (local_chunk * fs_per_ns + load - 1) / load : 0) {}

    void start() {
        if (interval_) offer();
    }

    Address offered = 0, issued = 0, completed = 0, peak_backlog = 0;

private:
    void offer() {
        ++offered;
        pump();
        peak_backlog = std::max(peak_backlog, offered - issued);
        memory_.schedule(memory_.now() + interval_, [this] { offer(); });
    }

    void pump() {
        while (issued < offered && issued - completed < pressure_depth) {
            const Address offset = (issued++ * local_chunk) % pressure_span;
            memory_.read(Route::hbm, pressure_base + offset, local_chunk, [this](Time, bool ok) {
                require(ok, "Independent HBM read failed");
                ++completed;
                pump();
            });
        }
    }

    Memory& memory_;
    Time interval_;
};

class LocalAppend {
public:
    LocalAppend(Memory& memory, Address bytes) : memory_(memory), total_(bytes) {}
    void start() {
        for (unsigned i = 0; i < 16; ++i) issue();
    }
    bool done() const { return completed_ == total_; }

private:
    void issue() {
        if (next_ == total_) return;
        const Address address = (2ull << 30) + next_;
        const Address size = std::min(local_chunk, total_ - next_);
        next_ += size;
        memory_.write_local(address, size, [this, size](Time, bool ok) {
            require(ok, "Local KV append failed");
            completed_ += size;
            issue();
        });
    }

    Memory& memory_;
    Address total_, next_ = 0, completed_ = 0;
};

void run(const std::string& kind, const Config& config, Address hot, Address cold, unsigned load) {
    SystemCDevice device;
    require(device.capacity() == 512'000'000'000, "Unexpected HBF stack capacity");
    Memory memory(config, &device);
    const auto wall_start = std::chrono::steady_clock::now();
    const Address spill_bytes = (kind == "spill" || kind == "roundtrip") ? cold : 0;
    const auto write_depth = std::min<Address>(config.device_credits, config.tx_capacity / page_bytes);
    require(!spill_bytes || write_depth, "HBF writeback requires at least one TX page");
    WriteStream writer(memory, spill_bytes, static_cast<unsigned>(write_depth));
    if (spill_bytes) {
        bool ready = false;
        memory.write_local(0, spill_bytes, [&](Time, bool ok) { ready = ok; });
        memory.run_until([&] { return ready; });
    }

    Pressure pressure(memory, load);
    pressure.start();
    if (load) memory.run(memory.now() + warmup_fs);
    const Address offered_start = pressure.offered, completed_start = pressure.completed;
    const auto window_start = memory.now();
    writer.start();
    memory.run_until([&] { return writer.done(); });
    require(memory.counters().hbf_write_bytes == spill_bytes && writer.acks * page_bytes == spill_bytes,
            "HBF writeback byte count mismatch");
    const auto read_start = memory.now();

    const Address hot_bytes = kind == "spill" ? 0 : hot;
    const Address cold_bytes = kind == "attention" || kind == "roundtrip" ? cold : 0;
    const Address append_bytes = kind == "append" ? cold : 0;
    const Address cold_base = cold_bytes > (2ull << 30) ? device.capacity() - cold_bytes : 0;
    if (cold_bytes) memory.register_source(cold_base, cold_bytes);
    ReadStream local(memory, Route::hbm, hot_bytes, local_chunk, 32);
    ReadStream remote(memory, Route::direct, cold_bytes, page_bytes, cold_reads, cold_base);
    LocalAppend append(memory, append_bytes);
    local.start();
    remote.start();
    append.start();
    memory.run_until([&] { return local.done() && remote.done() && append.done(); });
    const auto finish = memory.now();

    const auto& c = memory.counters();
    const Address press_issued_bytes = pressure.issued * local_chunk;
    require(c.sdk_failures == 0 && c.hbm_local_read == press_issued_bytes + hot_bytes &&
            c.hbf_read_bytes == cold_bytes && c.lhb_write == cold_bytes && c.lhb_read == cold_bytes &&
            c.hbm_local_write == spill_bytes + append_bytes &&
            c.writeback_hbm_read == spill_bytes && c.tx_write == spill_bytes && c.tx_read == spill_bytes &&
            c.gpu_return >= pressure.completed * local_chunk + hot_bytes + cold_bytes &&
            c.gpu_return <= press_issued_bytes + hot_bytes + cold_bytes,
            "Native HBM, HBF, buffer or GPU return traffic mismatch");
    const auto wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start);
    std::cout << std::setprecision(12)
              << "{\"kind\":\"" << kind << "\",\"hot_bytes\":" << hot_bytes << ",\"cold_bytes\":" << cold_bytes
              << ",\"append_bytes\":" << append_bytes << ",\"spill_bytes\":" << spill_bytes
              << ",\"duration_fs\":" << finish - window_start << ",\"read_fs\":" << finish - read_start
              << ",\"hot_arrives_fs\":" << (hot_bytes ? local.end_fs - read_start : 0)
              << ",\"cold_arrives_fs\":" << (cold_bytes ? remote.end_fs - read_start : 0)
              << ",\"ack_first_fs\":" << (spill_bytes ? writer.ack_1_fs - window_start : 0)
              << ",\"ack_8m_fs\":" << (spill_bytes >= 8 * mib ? writer.ack_8m_fs - window_start : 0)
              << ",\"ack_32m_fs\":" << (spill_bytes >= 32 * mib ? writer.ack_32m_fs - window_start : 0)
              << ",\"ack_last_fs\":" << (spill_bytes ? writer.last_ack_fs - window_start : 0)
              << ",\"write_acks\":" << writer.acks
              << ",\"pressure_offered_bytes\":" << (pressure.offered-offered_start)*local_chunk
              << ",\"pressure_completed_bytes\":" << (pressure.completed-completed_start)*local_chunk
              << ",\"pressure_pending_at_end\":" << pressure.offered - pressure.completed
              << ",\"pressure_peak_host_backlog\":" << pressure.peak_backlog
              << ",\"sdk_failures\":" << c.sdk_failures
              << ",\"sram_capacity_bytes\":" << config.sram_capacity
              << ",\"lhb_capacity_bytes\":" << config.lhb_capacity
              << ",\"tx_capacity_bytes\":" << config.tx_capacity
              << ",\"rx_capacity_bytes\":" << config.rx_capacity
              << ",\"sram_ports\":\"" << (config.sram_write ? "1r1w" : "shared") << "\""
              << ",\"sim_only_s\":" << wall.count() << "}\n";
}

}  // namespace

int sc_main(int argc, char** argv) {
    try {
        require(argc == 6 || (argc == 13 && std::string_view(argv[6]) == "--sram-layout"),
                "Expected phase, buffer, HBM bytes, phase bytes, pressure GB/s and optionally "
                "--sram-layout SRAM_B LHB_B TX_B RX_B READ_GBPS WRITE_GBPS");
        const std::string kind = argv[1], medium = argv[2];
        require(kind == "attention" || kind == "append" || kind == "spill" || kind == "roundtrip", "Unknown native sample type");
        require(medium == "hbm" || medium == "sram", "Unknown buffer type");
        const Address hot = std::stoull(argv[3]), cold = std::stoull(argv[4]);
        require(hot <= (2ull << 30) && cold <= (kind == "attention" ? (16ull << 30) : (2ull << 30)) && cold % page_bytes == 0,
                "Invalid byte count");
        const auto load = std::stoul(argv[5]);
        require(load < hbm_rate, "Pressure exceeds the HBM port rate");
        auto config = make_config(medium == "hbm");
        if (argc == 13) {
            require(medium == "sram", "--sram-layout configures the SRAM buffer");
            set_sram_layout(config, argv + 7);
        }
        run(kind, config, hot, cold, static_cast<unsigned>(load));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
