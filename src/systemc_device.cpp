#include "systemc_device.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

#include <ssn_hbf.hpp>

namespace hbf_hybrid {
namespace {

void settle() {
    // 处理当前时刻的全部零时延事件，再读取设备状态。
    for (int i = 0; sc_core::sc_pending_activity_at_current_time(); ++i) {
        if (i == 10000) throw std::runtime_error("Partner SDK did not settle at the current tick");
        sc_core::sc_start(sc_core::SC_ZERO_TIME);
    }
}

}  // namespace

class SystemCDevice::Impl {
public:
    Impl() {
        sc_core::sc_set_time_resolution(1, sc_core::SC_FS);
        device = std::make_unique<ssn::hbf::device>("hbf");
        sc_core::sc_start(sc_core::SC_ZERO_TIME);
        settle();
    }

    std::unique_ptr<ssn::hbf::device> device;
    std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> batches;
};

SystemCDevice::SystemCDevice() : impl_(std::make_unique<Impl>()) {}
SystemCDevice::~SystemCDevice() = default;

Address SystemCDevice::capacity() const { return impl_->device->capacity_bytes(); }

Submit SystemCDevice::submit(std::uint64_t id, Address page, Time now) {
    return submit_request(id, page, page_bytes, now, false);
}

std::size_t SystemCDevice::max_read_pages() const {
    return impl_->device->info().max_request_bytes / page_bytes;
}

Submit SystemCDevice::submit_read_pages(const std::vector<std::uint64_t>& ids, Address base, Time now) {
    const auto window = max_read_pages();
    if (!window || base % page_bytes || ids.empty() ||
        ids.size() > window - (base/page_bytes) % window) return Submit::rejected;
    const auto status = submit_request(ids.front(), base, ids.size()*page_bytes, now, false);
    if (status == Submit::accepted && ids.size() > 1) impl_->batches.emplace(ids.front(), ids);
    return status;
}

Submit SystemCDevice::submit_write(std::uint64_t id, Address page, Time now) {
    return submit_request(id, page, page_bytes, now, true);
}

Submit SystemCDevice::submit_request(std::uint64_t id, Address base, Address bytes, Time now, bool write) {
    if (now < ssn::hbf::now_fs()) throw std::logic_error("Partner SDK clock is ahead of the host");
    if (now > impl_->device->info().time_horizon_fs) return Submit::rejected;
    if (now > ssn::hbf::now_fs() && !advance(now).empty()) {
        throw std::logic_error("Undispatched partner SDK completion before a host submission");
    }
    using ssn::hbf::submit_result;
    const auto operation = write ? ssn::hbf::op::write : ssn::hbf::op::read;
    const auto status = impl_->device->submit(id, operation, base, bytes);
    if (status == submit_result::accepted) return Submit::accepted;
    if (status == submit_result::busy_backpressure) return Submit::busy;
    return Submit::rejected;
}

std::optional<Time> SystemCDevice::retry_at() {
    using namespace sc_core;
    const auto now = ssn::hbf::now_fs();
    if (sc_pending_activity_at_current_time()) {
        settle();
        return now;
    }
    const auto horizon = impl_->device->info().time_horizon_fs;
    if (now >= horizon || !sc_pending_activity_at_future_time()) return {};
    const auto delta = sc_time_to_pending_activity().value();
    if (delta > horizon - now) return {};
    return now + delta;
}

std::vector<DeviceCompletion> SystemCDevice::advance(Time deadline) {
    using namespace sc_core;
    auto& device = *impl_->device;
    deadline = std::min(deadline, device.info().time_horizon_fs);
    for (;;) {
        settle();
        const auto now = ssn::hbf::now_fs();
        if (deadline < now) throw std::logic_error("Partner SDK cannot move backwards");
        std::vector<ssn::hbf::completion> result;
        device.poll(result);
        if (!result.empty()) {
            std::vector<DeviceCompletion> completions;
            completions.reserve(result.size());
            for (const auto& c : result) {
                const auto batch = impl_->batches.extract(c.req_id);
                const auto pages = batch.empty() ? 1 : batch.mapped().size();
                const auto bytes = pages*page_bytes;
                if ((c.operation != ssn::hbf::op::read && c.operation != ssn::hbf::op::write) ||
                    (!batch.empty() && c.operation != ssn::hbf::op::read) ||
                    c.requested_bytes != bytes ||
                    c.completion_ts_fs != now) {
                    throw std::logic_error("Invalid partner SDK page completion");
                }
                const bool ok = c.status_code == 0 && c.transferred_bytes == bytes &&
                                c.burst_count == pages;
                if (batch.empty()) {
                    completions.push_back({c.req_id, c.completion_ts_fs, ok});
                } else {
                    for (const auto id : batch.mapped()) completions.push_back({id, c.completion_ts_fs, ok});
                }
            }
            return completions;
        }
        if (now == deadline) return {};
        // 按库内活动步进，以便在最早的完成时刻返回。
        auto delta = sc_time::from_value(deadline - now);
        if (sc_pending_activity_at_future_time()) {
            delta = std::min(delta, sc_time_to_pending_activity());
        } else if (device.outstanding()) {
            throw std::logic_error("Outstanding partner SDK request has no timed event");
        }
        sc_start(delta, SC_RUN_TO_TIME);
    }
}

}  // namespace hbf_hybrid
