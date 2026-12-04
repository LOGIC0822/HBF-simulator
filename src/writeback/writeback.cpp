#include "writeback.hpp"

#include <ssn_hbf.hpp>
#include <systemc>

#include <algorithm>
#include <deque>
#include <queue>
#include <stdexcept>

namespace hbf::writeback {
namespace {

using Tick = std::uint64_t;
constexpr Tick fs_per_ns = 1000000;
constexpr Tick hbm_propagation = 190 * fs_per_ns;
constexpr Tick sram_service = page_bytes * fs_per_ns / 512;

enum class Stage { hbm_read_done, tx_write_done, tx_read_done };

struct Event {
    Tick at;
    std::uint64_t id;
    Stage stage;

    bool operator>(const Event& other) const { return at > other.at; }
};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void settle() {
    for (unsigned count = 0; sc_core::sc_pending_activity_at_current_time(); ++count) {
        require(count < 10000, "SystemC did not settle");
        sc_core::sc_start(sc_core::SC_ZERO_TIME);
    }
}

}  // namespace

Stats run(const Config& config, const std::vector<Page>& pages,
          const CompletionObserver& on_completion) {
    require(config.tx_pages && config.device_credits && config.hbm_bytes_per_ns,
            "TX pages, device credits, and HBM bandwidth must be positive");
    require(!pages.empty(), "Empty workload");

    sc_core::sc_set_time_resolution(1, sc_core::SC_FS);
    ssn::hbf::device device("hbf");
    sc_core::sc_start(sc_core::SC_ZERO_TIME);
    settle();

    Stats stats;
    const auto capacity_pages = device.capacity_bytes() / page_bytes;
    for (const auto& page : pages) {
        require(page.target_page < capacity_pages, "HBF target page exceeds device capacity");
        require(page.valid_bytes && page.valid_bytes <= page_bytes, "Invalid valid_bytes");
        stats.valid_bytes += page.valid_bytes;
    }

    const bool in_hbm = config.medium == TxMedium::hbm;
    const Tick hbm_service = 1 + (page_bytes * fs_per_ns - 1) / config.hbm_bytes_per_ns;
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> preparing;
    std::deque<std::uint64_t> ready;
    std::vector<Tick> reserved(pages.size()), submitted(pages.size());
    std::vector<ssn::hbf::completion> completions;
    Tick hbm_free = 0, sram_free = 0;
    std::uint64_t next = 0, done = 0, active = 0, accepted = 0;

    while (done < pages.size()) {
        settle();
        const Tick now = ssn::hbf::now_fs();
        completions.clear();
        device.poll(completions);
        for (const auto& completion : completions) {
            require(completion.operation == ssn::hbf::op::write && completion.status_code == 0 &&
                    completion.transferred_bytes == page_bytes && completion.req_id < pages.size(),
                    "Device write failed");
            const auto id = completion.req_id;
            if (on_completion) {
                on_completion({id, reserved[id], submitted[id], completion.completion_ts_fs, active});
            }
            --active;
            ++done;
        }

        while (next < pages.size() && active < config.tx_pages && active < config.device_credits) {
            const auto id = next++;
            reserved[id] = now;
            ++active;
            stats.peak_tx_pages = std::max(stats.peak_tx_pages, active);
            hbm_free = std::max(hbm_free, now) + hbm_service;
            preparing.push({hbm_free + hbm_propagation, id, Stage::hbm_read_done});
        }

        while (!preparing.empty() && preparing.top().at <= now) {
            const auto event = preparing.top();
            preparing.pop();
            if (event.stage == Stage::tx_read_done) {
                ready.push_back(event.id);
                continue;
            }
            auto& tx_free = in_hbm ? hbm_free : sram_free;
            tx_free = std::max(tx_free, now) + (in_hbm ? hbm_service : sram_service);
            const auto stage = event.stage == Stage::hbm_read_done ? Stage::tx_write_done : Stage::tx_read_done;
            preparing.push({tx_free + (in_hbm ? hbm_propagation : 0), event.id, stage});
        }

        while (!ready.empty()) {
            const auto id = ready.front();
            const auto address = pages[id].target_page * page_bytes;
            const auto status = device.submit(id, ssn::hbf::op::write, address, page_bytes);
            if (status == ssn::hbf::submit_result::busy_backpressure) {
                ++stats.busy_retries;
                break;
            }
            require(status == ssn::hbf::submit_result::accepted, "SDK rejected write");
            submitted[id] = now;
            ++accepted;
            ready.pop_front();
        }
        if (done == pages.size()) break;
        if (sc_core::sc_pending_activity_at_current_time()) {
            settle();
            continue;
        }
        Tick next_time = preparing.empty() ? UINT64_MAX : preparing.top().at;
        if (sc_core::sc_pending_activity_at_future_time()) {
            next_time = std::min(next_time, now + static_cast<Tick>(sc_core::sc_time_to_pending_activity().value()));
        }
        require(next_time != UINT64_MAX && next_time > now, "No event can make progress");
        sc_core::sc_start(sc_core::sc_time::from_value(next_time - now), sc_core::SC_RUN_TO_TIME);
    }

    require(accepted == pages.size() && active == 0 && device.outstanding() == 0,
            "Write accounting mismatch");
    stats.wire_bytes = pages.size() * page_bytes;
    stats.completion_fs = ssn::hbf::now_fs();
    stats.hbm_traffic_bytes = stats.wire_bytes * (in_hbm ? 3 : 1);
    stats.sram_traffic_bytes = stats.wire_bytes * (in_hbm ? 0 : 2);
    return stats;
}

}  // namespace hbf::writeback
