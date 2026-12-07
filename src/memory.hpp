#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace hbf_hybrid {

using Time = std::uint64_t;  // femtoseconds
using Address = std::uint64_t;
constexpr Time fs_per_ns = 1'000'000;
constexpr Address page_bytes = 4096;
constexpr Address hbf_default_read_bytes = 128 * 1024;
constexpr Address l2_sector_bytes = 32;
constexpr Time no_deadline = std::numeric_limits<Time>::max();

enum class Route { hbm, staged, direct };
enum class Submit { accepted, busy, rejected };
enum class Prefetch { issued, present, blocked };

struct DeviceCompletion {
    std::uint64_t id;
    Time time;
    bool ok;
};

class ReadDevice {
public:
    virtual ~ReadDevice() = default;
    virtual Address capacity() const = 0;
    virtual Submit submit(std::uint64_t id, Address page, Time now) = 0;
    virtual std::size_t max_read_pages() const { return 1; }
    // IDs correspond to consecutive pages starting at base. A successful call
    // produces one completion per ID. Credits are still reserved per page.
    virtual Submit submit_read_pages(const std::vector<std::uint64_t>& ids, Address base, Time now) {
        return ids.size() == 1 ? submit(ids.front(), base, now) : Submit::rejected;
    }
    virtual Submit submit_write(std::uint64_t, Address, Time) { return Submit::rejected; }
    // A buffered device can regain capacity after its last host completion.
    virtual std::optional<Time> retry_at() { return {}; }
    // 推进到最早的设备完成时刻，最多推进到外层指定的截止时刻。
    virtual std::vector<DeviceCompletion> advance(Time deadline) = 0;
};

struct PortTiming {
    double bytes_per_ns;
    Time propagation;
    std::uint32_t max_in_flight = 0;  // Zero leaves propagation pipelined without a credit limit.
};

struct HbmChannelConfig {
    unsigned groups;
    Address stripe_bytes;
    Time read_to_write;
    Time write_to_read;
};

struct HbmAddressWindow {
    Address begin, end;
    unsigned first_pseudo_channel, pseudo_channels;
};

struct HbmTopologyConfig {
    unsigned channels;
    Address stripe_bytes;
    unsigned read_queue_bursts, write_queue_bursts, read_batch_bursts;
    Time command_interval, read_to_write, write_to_read;
    std::vector<HbmAddressWindow> windows{};
    bool trace_bursts = false;
    bool page_interleave = false;
    bool credit_until_completion = false;
    bool effective_read_service = false;
    bool write_data_completion = false;
};

struct Config {
    PortTiming hbm;
    PortTiming sram;
    // 回传端口留空时仍统计字节，额外时延为零。
    PortTiming gpu_return{};
    Address hbm_capacity;
    Address hbm_local_bytes;
    Address lhb_capacity;
    Address rx_capacity;
    Address sram_capacity;
    std::uint32_t device_credits;
    // 映射空间可以包含 HBF 对象的地址空洞，HBM 只为本地对象保留容量。
    std::optional<Address> hbm_local_reserved{};
    Address max_replica_bytes = std::numeric_limits<Address>::max();
    // RX shares the SRAM port unless the target has a separate RX port.
    std::optional<PortTiming> rx{};
    // Optional transfer outside the SDK, before either destination is filled.
    std::optional<PortTiming> hbf_return{};
    // HBM 副本地址窗独立于本地逻辑地址；默认从本地窗口末尾对齐后开始。
    std::optional<Address> hbm_replica_base{};
    Address tx_capacity = 0;
    bool tx_in_hbm = false;
    std::optional<HbmChannelConfig> hbm_channels{};
    std::optional<HbmTopologyConfig> hbm_topology{};
    Address hbf_read_max_bytes = hbf_default_read_bytes;
    // Drain a completed grouped read on the dedicated RX port before refilling it.
    bool hbf_rx_forward_first = true;
    // Fill the RX pipeline with shorter packets when two full cold read windows are already queued.
    bool hbf_rx_prime = true;
};

struct Counters {
    std::uint64_t hbf_submitted = 0;
    std::uint64_t hbf_sdk_read_requests = 0;
    std::uint64_t hbf_read_bytes = 0;
    std::uint64_t hbm_local_read = 0;
    std::uint64_t hbm_local_write = 0;
    Address hbm_l2_writeback_submitted_bytes = 0;
    Address hbm_l2_writeback_completed_bytes = 0;
    std::uint64_t hbm_l2_writeback_read_deferrals = 0;
    Address peak_hbm_l2_writeback_in_flight_bytes = 0;
    std::uint64_t hbm_replica_read = 0;
    std::uint64_t hbm_replica_write = 0;
    std::uint64_t rx_write = 0;
    std::uint64_t rx_read = 0;
    std::uint64_t lhb_write = 0;
    std::uint64_t lhb_read = 0;
    std::uint64_t gpu_return = 0;
    std::uint64_t page_merges = 0;
    std::uint64_t lhb_evictions = 0;
    std::uint64_t hbm_evictions = 0;
    std::uint64_t capacity_stalls = 0;
    std::uint64_t sdk_busy = 0;
    std::uint64_t sdk_failures = 0;
    std::uint32_t peak_device_reads = 0;
    Address peak_rx_bytes = 0;
    Address peak_lhb_bytes = 0;
    Address peak_replica_bytes = 0;
    std::uint64_t prefetch_issued = 0;
    std::uint64_t prefetch_ready = 0;
    std::uint64_t prefetch_hit = 0;
    std::uint64_t prefetch_late = 0;
    std::uint64_t prefetch_evicted_unused = 0;
    std::uint64_t prefetch_failed = 0;
    std::uint64_t pending_page_admissions = 0;
    std::uint64_t pending_page_merges = 0;
    std::size_t peak_pending_pages = 0;
    std::uint64_t read_batches = 0;
    std::uint64_t read_input_spans = 0;
    std::uint64_t read_segments = 0;
    std::uint64_t port_transfers = 0;
    std::uint64_t port_events = 0;
    std::uint64_t hbm_read_bursts = 0, hbm_write_bursts = 0, hbm_staged_write_bursts = 0;
    std::uint64_t hbm_upstream_wait_bursts = 0, hbm_direction_switches = 0;
    unsigned peak_hbm_read_queue = 0, peak_hbm_write_queue = 0;
    std::uint64_t hbm_credit_wait_intervals = 0;
    Time hbm_gpu_read_wire_fs = 0, hbm_gpu_read_overlaps_staged_fs = 0;
    std::uint64_t hbf_write_submitted = 0;
    std::uint64_t hbf_write_bytes = 0;
    std::uint64_t writeback_hbm_read = 0;
    std::uint64_t tx_write = 0;
    std::uint64_t tx_read = 0;
    Address peak_tx_bytes = 0;
};

struct ReplicaLocation {
    Route route;  // staged 的目标是 HBM，direct 的目标是 LHB。
    Address source_page;
    Address target_page;
    std::uint64_t generation;  // 同一目标槽位回收重用时，代号更新。
};

struct ReadSpan {
    Address address;
    Address bytes;
};

struct TraceEvent {
    Time time;
    const char* event;
    Route route;
    Address address;
    Address bytes;
    std::uint64_t request_id;
    std::optional<ReplicaLocation> replica{};
};

class Memory {
public:
    using Done = std::function<void(Time, bool)>;
    using ReadDone = std::function<void(Time, bool, std::vector<ReplicaLocation>)>;
    using ReadFragment = std::function<void(ReadSpan, Time, bool, std::optional<ReplicaLocation>)>;
    using Observer = std::function<void(const TraceEvent&)>;
    using ReplicaEvicted = std::function<void(ReplicaLocation)>;

    Memory(Config config, ReadDevice* device, Observer observe = {});
    ~Memory();
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;

    // HBF 源在本次运行中按整页保留，消费者只能读取登记的有效范围。
    void register_source(Address page_aligned_base, Address valid_bytes);
    // 本地路径使用 HBM 地址，staged 和 direct 使用已登记的 HBF 源地址。
    void read(Route route, Address address, Address bytes, Done done);
    // 同一个消费者的一批范围共用一次准入。返回实际提供数据的副本及代号。
    void read_ranges(Route route, std::vector<ReadSpan> ranges, ReadDone done, ReadFragment fragment = {});
    // 查询当前已发布的副本。结果描述查询时的映射，读取仍由 read 锁定副本。
    std::optional<ReplicaLocation> ready_replica(Route route, Address source_page) const;
    void set_replica_evicted(ReplicaEvicted callback);
    // 在资源释放、必需读完成本轮准入之后，唤醒可延后的访问。
    void set_resource_wakeup(std::function<void()> callback);
    // Effective return service for a profiled HBM-only kernel at a drained boundary.
    void set_hbm_gpu_return_rate(double bytes_per_ns);
    // 按不可变源页准备副本。回调时副本可读，且尚未产生 GPU 读取。
    void prepare_staged(Address page, Done ready);
    // Prepare an aligned contiguous range and notify after its last page is readable.
    void prepare_staged_pages(Address base, Address bytes, Done ready);
    // Place a contiguous range ahead of demand on the selected delivery path.
    void prefetch_pages(Route route, Address base, Address bytes, Done ready);
    // Release completed scratch replicas after the replay's last consumer.
    void discard_pages(Route route, Address base, Address bytes);
    // 只在有空闲资源时预取，不排入无界等待队列，也不因预取驱逐副本。
    Prefetch try_prefetch(Route route, Address page, Done ready);
    void write_local(Address address, Address bytes, Done done);
    // Retire one dirty GPU L2 sector to HBM. Subsequent overlapping local
    // reads wait for the write to become visible.
    void write_l2_sector(Address address);
    // Write one aligned HBM page to HBF. The caller prepares the source before
    // submission and keeps it stable through the callback at the device ACK.
    void writeback_page(Address hbm_source, Address hbf_target, Done done);
    void schedule(Time at, std::function<void()> action);
    void run(Time deadline = no_deadline);
    // 到达消费者完成点即停止，保留尚未处理的设备与外层事件。
    void run_until(const std::function<bool()>& completed);
    Time now() const;
    const Counters& counters() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hbf_hybrid
