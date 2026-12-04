#pragma once

#include <cstdint>
#include <functional>
#include <vector>

namespace hbf::writeback {

inline constexpr std::uint64_t page_bytes = 4096;

enum class TxMedium { sram, hbm };

struct Page {
    // Source page is metadata. The HBM port model charges bytes without bank mapping.
    std::uint64_t source_page;
    std::uint64_t target_page;
    unsigned valid_bytes;
};

struct Config {
    std::uint64_t tx_pages;
    std::uint64_t device_credits;
    TxMedium medium = TxMedium::sram;
    std::uint64_t hbm_bytes_per_ns = 1935;
};

struct Completion {
    std::uint64_t page_id;
    std::uint64_t reserve_fs;
    std::uint64_t submit_fs;
    std::uint64_t ack_fs;
    std::uint64_t tx_occupancy_at_ack;
};

struct Stats {
    std::uint64_t valid_bytes = 0;
    std::uint64_t wire_bytes = 0;
    std::uint64_t peak_tx_pages = 0;
    std::uint64_t busy_retries = 0;
    std::uint64_t completion_fs = 0;
    std::uint64_t hbm_traffic_bytes = 0;
    std::uint64_t sram_traffic_bytes = 0;
};

using CompletionObserver = std::function<void(const Completion&)>;

// Owns the SDK device and the SystemC clock. Run once in a fresh SystemC process.
Stats run(const Config& config, const std::vector<Page>& pages,
          const CompletionObserver& on_completion = {});

}  // namespace hbf::writeback
