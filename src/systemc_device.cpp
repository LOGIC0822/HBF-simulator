#include "systemc_device.hpp"

#include <algorithm>
#include <stdexcept>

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
};

SystemCDevice::SystemCDevice() : impl_(std::make_unique<Impl>()) {}
SystemCDevice::~SystemCDevice() = default;

Address SystemCDevice::capacity() const { return impl_->device->capacity_bytes(); }
Time SystemCDevice::submission_cutoff() const { return impl_->device->info().time_horizon_fs; }

Submit SystemCDevice::submit(std::uint64_t id, Address page, Time now) {
    return submit_page(id, page, now, false);
}

Submit SystemCDevice::submit_write(std::uint64_t id, Address page, Time now) {
    return submit_page(id, page, now, true);
}

Submit SystemCDevice::submit_page(std::uint64_t id, Address page, Time now, bool write) {
    const auto current = sc_core::sc_time_stamp().value();
    if (now < current) throw std::logic_error("Partner SDK clock is ahead of the host");
    if (now >= submission_cutoff()) return Submit::rejected;
    if (now > current && !advance(now).empty()) {
        throw std::logic_error("Undispatched partner SDK completion before a host submission");
    }
    using ssn::hbf::submit_result;
    const auto operation = write ? ssn::hbf::op::write : ssn::hbf::op::read;
    const auto status = impl_->device->submit(id, operation, page, page_bytes);
    if (status == submit_result::accepted) return Submit::accepted;
    if (status == submit_result::busy_backpressure) return Submit::busy;
    return Submit::rejected;
}

std::optional<Time> SystemCDevice::retry_at() {
    using namespace sc_core;
    const auto now = sc_time_stamp().value();
    const auto threshold = submission_cutoff();
    if (now >= threshold || sc_pending_activity_at_current_time()) return now;
    if (!sc_pending_activity_at_future_time()) return {};
    const auto delta = sc_time_to_pending_activity().value();
    return now + std::min(delta, threshold - now);
}

std::vector<DeviceCompletion> SystemCDevice::advance(Time deadline) {
    using namespace sc_core;
    auto& device = *impl_->device;
    for (;;) {
        settle();
        const auto now = sc_time_stamp().value();
        if (deadline < now) throw std::logic_error("Partner SDK cannot move backwards");
        std::vector<ssn::hbf::completion> result;
        device.poll(result);
        if (!result.empty()) {
            std::vector<DeviceCompletion> completions;
            completions.reserve(result.size());
            for (const auto& c : result) {
                if ((c.operation != ssn::hbf::op::read && c.operation != ssn::hbf::op::write) ||
                    c.requested_bytes != page_bytes ||
                    c.completion_ts_fs != now) {
                    throw std::logic_error("Invalid partner SDK page completion");
                }
                completions.push_back({c.req_id, c.completion_ts_fs,
                                       c.status_code == 0 && c.transferred_bytes == page_bytes &&
                                           c.burst_count == 1});
            }
            return completions;
        }
        if (now == deadline) return {};
        // The submission cutoff does not clip the integer completion clock.
        const bool pending = sc_pending_activity_at_future_time();
        if (!pending && device.outstanding()) {
            throw std::logic_error("Outstanding partner SDK request has no timed event");
        }
        if (!pending && deadline == no_deadline) return {};
        const auto until_deadline = deadline == no_deadline ? no_deadline - 1 - now : deadline - now;
        const auto delta = pending ? std::min(until_deadline, sc_time_to_pending_activity().value())
                                   : until_deadline;
        if (!delta || (deadline == no_deadline && sc_time_to_pending_activity().value() > until_deadline))
            throw std::overflow_error("Partner SDK activity exceeds the simulated time range");
        sc_start(sc_time::from_value(delta), SC_RUN_TO_TIME);
    }
}

}  // namespace hbf_hybrid
