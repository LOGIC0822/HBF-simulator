#pragma once

#include "memory.hpp"

namespace hbf_hybrid {

// 适配器在整个 SystemC 进程中持有合作方设备实例。
class SystemCDevice final : public ReadDevice {
public:
    SystemCDevice();
    ~SystemCDevice() override;
    Address capacity() const override;
    Submit submit(std::uint64_t id, Address page, Time now) override;
    std::size_t max_read_pages() const override;
    Submit submit_read_pages(const std::vector<std::uint64_t>& ids, Address base, Time now) override;
    Submit submit_write(std::uint64_t id, Address page, Time now) override;
    std::optional<Time> retry_at() override;
    std::vector<DeviceCompletion> advance(Time deadline) override;

private:
    Submit submit_request(std::uint64_t id, Address base, Address bytes, Time now, bool write);
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hbf_hybrid
