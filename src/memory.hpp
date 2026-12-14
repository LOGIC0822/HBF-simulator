#pragma once

#include "sim_time.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace hbf_hybrid {

using Address = std::uint64_t;
constexpr Address page_bytes = 4096;
constexpr Address l2_sector_bytes = 32;
enum class EventPhase { publish, notify, arbitrate };

enum class Route { hbm, staged, direct };
enum class Submit { accepted, busy, rejected };
enum class Prefetch { issued, present, blocked };
enum class AccessOperation { read, write };
enum class ReadEndpoint { gpu_receiver, l2_fill };
enum class RequestStatus { completed, failed, cancelled };
enum class CreditResource { receiver_bytes, sdk_transactions, l2_fill_bytes };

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
    virtual Submit submit_write(std::uint64_t, Address, Time) { return Submit::rejected; }
    // Next opportunity to retry after Busy. Reading it does not advance the device.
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
    Address service_quantum_bytes = 0;  // Zero serves each grouped span in one grant.
    unsigned queue_entries_per_direction = 0;  // Zero preserves the legacy unlimited queue.
    // Permute stripes within aligned rows. This is an effective mapping,
    // not a claim about the physical address decoder on a particular GPU.
    bool xor_stripes = false;
    // Zero keeps age arbitration. Otherwise share the wire in bounded runs
    // while both directions have equally urgent requests.
    unsigned direction_run_grants = 0;
    unsigned group_of(Address stripe) const {
        if (groups<=1) return 0;
        if (!xor_stripes) return stripe % groups;
        for (unsigned shift = __builtin_ctz(groups); shift && shift < 64; shift *= 2)
            stripe ^= stripe >> shift;
        return stripe & (groups - 1);
    }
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
    unsigned max_contiguous_bursts = 1;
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
    // Bounded GPU receive window for the address request interface.
    Address address_receive_bytes = page_bytes;
    Address address_fragment_bytes = page_bytes;
    bool sdk_accept_before_eviction = false;
    Address address_l2_fill_bytes = 4ULL << 20;
    // Keep the direct path while placing its LHB slots in HBM.
    bool lhb_in_hbm = false;
    // With no separate write port, sram supplies both directions.
    std::optional<PortTiming> sram_write{};
    // Fixed-rate, demand-only replay. Coalesce bookkeeping, never data transfers.
    bool batch_service = false;
    bool speed_idle_sdk = false; // v5 only, recheck SDK work at every callback.
};

struct Counters {
    std::uint64_t hbf_submitted = 0;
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
    std::uint64_t hbm_topology_grants = 0;
    std::uint64_t hbm_upstream_wait_bursts = 0, hbm_direction_switches = 0;
    unsigned peak_hbm_read_queue = 0, peak_hbm_write_queue = 0;
    unsigned peak_fast_hbm_read_queue = 0, peak_fast_hbm_write_queue = 0;
    Address fast_hbm_queue_stalls = 0, fast_hbm_service_grants = 0, fast_hbm_direction_switches = 0;
    std::uint64_t hbm_credit_wait_intervals = 0;
    Time hbm_gpu_read_wire_fs = 0, hbm_gpu_read_overlaps_staged_fs = 0;
    std::uint64_t hbf_write_submitted = 0;
    std::uint64_t hbf_write_bytes = 0;
    std::uint64_t sdk_mixed_admissions = 0, writeback_source_waits = 0;
    std::uint32_t peak_sdk_transactions = 0;
    std::uint64_t writeback_hbm_read = 0;
    std::uint64_t tx_write = 0;
    std::uint64_t tx_read = 0;
    Address peak_tx_bytes = 0;
    Address scheduled_events = 0, same_tick_events = 0, packed_fills = 0, reserved_returns = 0;
    Address return_runs = 0, max_return_run = 0;
    Address consecutive_returns = 0;  // Delivered between calendar polls.
    Address batched_slice_rows = 0, batched_hbm_grants = 0, batched_descriptor_wakes = 0;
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

struct RequestIdentity {
    std::uint64_t issuer = 0;
    std::uint64_t consumer = 0;
    std::uint64_t allocation = 0;
    std::uint64_t version = 0;
};

struct AddressRequest {
    Route route;
    AccessOperation operation;
    // Backend address is local HBM or the immutable HBF source mapping.
    Address logical_address;
    Address backend_address;
    Address bytes;
    RequestIdentity identity{};
    // Empty selects the whole range. Otherwise these are ordered, disjoint
    // effective byte ranges measured from the two base addresses.
    std::vector<ReadSpan> valid_ranges{};
    ReadEndpoint endpoint = ReadEndpoint::gpu_receiver;
};

struct AddressFragment {
    std::uint64_t request_id;
    std::uint64_t fragment_id;
    ReadSpan logical;
    ReadSpan backend;
    Address physical_address;
    RequestIdentity identity;
    std::optional<ReplicaLocation> replica{};
};

struct CreditTrace {
    CreditResource resource;
    std::uint64_t ticket;
    std::uint64_t occupied;
};

struct FragmentRef {
    std::uint64_t request_id;
    std::uint64_t fragment_id;
};

struct TraceEvent {
    Time time;
    const char* event;
    Route route;
    Address address;
    Address bytes;
    std::uint64_t request_id;
    std::optional<ReplicaLocation> replica{};
    std::optional<AddressFragment> fragment{};
    std::optional<CreditTrace> credit{};
    std::optional<FragmentRef> link{};
    unsigned round = 0;
    EventPhase phase = EventPhase::notify;
};

class Memory {
public:
    using Done = std::function<void(Time, bool)>;
    using ReadDone = std::function<void(Time, bool, std::vector<ReplicaLocation>)>;
    using ReadFragment = std::function<void(ReadSpan, Time, bool, std::optional<ReplicaLocation>)>;
    using AddressDelivery = std::function<void(const AddressFragment&, Time)>;
    using AddressDone = std::function<void(Time, RequestStatus)>;
    using Observer = std::function<void(const TraceEvent&)>;
    using ReplicaEvicted = std::function<void(ReplicaLocation)>;

    Memory(Config config, ReadDevice* device, Observer observe = {});
    ~Memory();
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;

    // HBF 源在本次运行中按整页保留，消费者只能读取登记的有效范围。
    void register_source(Address page_aligned_base, Address valid_bytes);
    // At a drained request boundary, revoke one page and both cached copies.
    void release_source_page(Address page);
    void drain_gpu(const std::function<bool()>& retired);
    // 本地路径使用 HBM 地址，staged 和 direct 使用已登记的 HBF 源地址。
    void read(Route route, Address address, Address bytes, Done done);
    // Delivery synchronously transfers the fragment into the consumer's
    // promised destination. Its return releases the receive window.
    std::uint64_t submit(AddressRequest request, AddressDelivery deliver, AddressDone done);
    // Stop issuing fragments and drain already accepted work before finishing.
    bool cancel(std::uint64_t request_id);
    // A filled cache line or hit competes with GPU bypass traffic on the same
    // physical port. The consumer already owns the destination for these bytes.
    void return_from_l2(Route route, Address address, Address bytes, Done done);
    // A slice with an already reserved service interval publishes at 'at'.
    void schedule_l2_return(Time at, Route route, Address address, Address bytes, Done done);
    // Single-fragment L2 fills need no externally cancellable handle.
    bool queue_fill(Route route, ReadSpan range, ReadFragment& ready);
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
    // 只在有空闲资源时预取，不排入无界等待队列，也不因预取驱逐副本。
    Prefetch try_prefetch(Route route, Address page, Done ready);
    void write_local(Address address, Address bytes, Done done);
    void replay_local_hbm_offer(AccessOperation operation, Address address, Address bytes, Done done);
    // Retire one dirty GPU L2 sector to HBM. Subsequent overlapping local
    // reads wait for the write to become visible.
    void write_l2_sector(Address address, Done done = {});
    // Write one aligned HBM page to HBF. The caller prepares the source before
    // submission and keeps it stable through the callback at the device ACK.
    void writeback_page(Address hbm_source, Address hbf_target, Done done);
    void schedule(Time at, std::function<void()> action);
    void schedule(Time at, EventPhase phase, std::function<void()> action);
    // Only the last action of a publish callback may enter arbitration inline.
    bool enter_idle_arbitration();
    // Use a private, initially zero token per producer. False means the
    // producer must append its work to the previous pending arbitration.
    bool schedule_or_join(std::uint64_t& previous,std::function<void()> arbitrate);
    bool quiet_through(Time through) const;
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
