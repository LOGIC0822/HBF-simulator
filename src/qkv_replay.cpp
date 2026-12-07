#include "attention_trace_replay.hpp"
#include "gpu_l2.hpp"
#include "hbm_topology.hpp"
#include "systemc_device.hpp"

#include <systemc>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace hbf_hybrid;
using gpu_replay::Access;
using gpu_replay::Tensor;

constexpr unsigned element_bytes = 2;
constexpr unsigned packet_rows = 16;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

unsigned ceil_div(unsigned n, unsigned d) { return (n + d - 1) / d; }

struct Layout {
    unsigned m, n, k, tm, tn, tk, slots, gx, gy, gz;
    std::vector<unsigned> dispatch;
    unsigned panels() const { return ceil_div(k, tk); }
    unsigned partition() const { return ceil_div(panels(), gz); }
    unsigned rows(unsigned y) const { return std::min(tm, m - y * tm); }
    unsigned cols(unsigned x) const { return std::min(tn, n - x * tn); }
    Address a_bytes() const { return static_cast<Address>(m) * k * element_bytes; }
    Address b_bytes() const { return static_cast<Address>(n) * k * element_bytes; }
    Address c_bytes() const { return static_cast<Address>(m) * n * element_bytes; }
    unsigned tile_id(unsigned rank) const { return dispatch.empty() ? rank : dispatch[rank]; }

    template<class Fn>
    void visit(Tensor tensor, unsigned x, unsigned y, unsigned panel, Fn emit) const {
        // A[M,K], B[N,K] and C[M,N] are dense row-major BF16 allocations.
        const bool output = tensor == Tensor::c;
        const bool weight = tensor == Tensor::b;
        const unsigned first_row = weight ? x * tn : y * tm;
        const unsigned total_rows = weight ? cols(x) : rows(y);
        const unsigned column = output ? x * tn : panel * tk;
        const unsigned valid = output ? cols(x) : std::min(tk, k - column);
        const unsigned stride = element_bytes * (output ? n : k);
        for (unsigned row = 0; row < total_rows; row += packet_rows) {
            emit(Access{0, tensor, static_cast<Address>(first_row + row) * stride + column * element_bytes,
                        valid * element_bytes, std::min(packet_rows, total_rows - row), stride});
        }
    }
};

void inspect(const Layout& layout) {
    std::cout << "tile_x,tile_y,split_z,k_panel,tensor,offset,rows,bytes_per_row,stride\n";
    for (const unsigned z : {0u, layout.gz - 1}) {
        const unsigned begin = z * layout.partition();
        const unsigned end = std::min(layout.panels(), begin + layout.partition());
        for (const unsigned panel : {begin, end - 1}) {
            const bool final = panel == end - 1 && z == layout.gz - 1;
            const unsigned x = final ? layout.gx - 1 : 0, y = final ? layout.gy - 1 : 0;
            for (const auto tensor : {Tensor::a, Tensor::b, Tensor::c}) {
                // Split-K output uses semaphore/accumulator traffic. Inspect its input slices only.
                if (tensor == Tensor::c && (!final || layout.gz != 1)) continue;
                layout.visit(tensor, x, y, panel, [&](Access access) {
                    std::cout << x << ',' << y << ',' << z << ',' << panel << ','
                              << "ABC"[static_cast<unsigned>(tensor)] << ',' << access.offset << ','
                              << access.rows << ',' << access.bytes_per_row << ',' << access.stride << '\n';
                });
            }
        }
        if (layout.gz == 1) break;
    }
}

struct Hardware {
    unsigned sms, threads, hmmas, ldmatrix;
    double sm_mhz, tensor_rate, shared_rate, warp_issue, barrier_rate;
    double l2_lookup, l2_rate, hbm_latency, hbm_rate;
};

struct CountersGpu : GpuCacheStats {
    Address activation = 0, weights = 0, output = 0;
};

Address size(const Access& access) { return static_cast<Address>(access.rows) * access.bytes_per_row; }

using Cache = GpuL2;

constexpr Address a100_l2_bytes = 40ULL << 20;
constexpr double a100_l2_peer_hit_cycles = 161.0;

GpuL2Geometry a100_l2_geometry() {
    GpuL2Geometry geometry{2, 16, 0x122000};
    geometry.replication = GpuL2Replication::peer_hits;
    return geometry;
}

GpuL2SliceTiming l2_slices(GpuL2Geometry* geometry, bool standard_geometry = true) {
    GpuL2SliceTiming timing;
    if (const char* mapping = std::getenv("V3_L2_SLICE_MAPPING")) {
        const std::string_view mode(mapping);
        require(mode == "off" || (mode == "xor" && geometry), "Expected V3_L2_SLICE_MAPPING=off or xor with explicit L2");
        if (geometry) geometry->a100_slices = mode == "xor";
    } else if (standard_geometry && geometry && !geometry->address_map &&
               !geometry->accelsim_a100 && !geometry->page_placement_seed) {
        geometry->a100_slices = true;
        timing.independent_return = true;
    }
    if (const char* window = std::getenv("V3_L2_SLICE_MERGE_NS")) {
        std::size_t consumed = 0;
        timing.cross_slice_merge_ns = std::stod(window, &consumed);
        require(consumed == std::string_view(window).size(), "Invalid slice merge window in ns");
    }
    if (const char* queues = std::getenv("V3_L2_SLICE_RETURN")) {
        const std::string_view mode(queues);
        require(mode == "0" || mode == "1", "Expected V3_L2_SLICE_RETURN=0 or 1");
        timing.independent_return = mode == "1";
    }
    return timing;
}

std::string_view replication_name(GpuL2Replication replication) {
    switch (replication) {
        case GpuL2Replication::both: return "both";
        case GpuL2Replication::peer_hits: return "peer-hits";
        case GpuL2Replication::fills: return "fills";
        case GpuL2Replication::none: return "none";
    }
    throw std::logic_error("Unknown L2 replication policy");
}

class Replay {
public:
    Replay(Layout layout, Hardware hardware, GpuReplaySupply& supply, Cache& cache, std::ostream* trace,
           bool panel_trace = false, unsigned prologue_ldmatrix = 0)
        : layout(layout), hw(hardware), supply(supply), cache(cache), trace(trace), tiles(layout.gx*layout.gy),
          ctas(tiles*layout.gz), panel_trace(panel_trace), prologue_ldmatrix(prologue_ldmatrix) {
        for (unsigned id = 0; id < ctas.size(); ++id) {
            auto& cta = ctas[id];
            cta.first_panel = id/tiles*layout.partition();
            cta.panels.resize(std::min(layout.partition(), layout.panels()-cta.first_panel));
        }
    }

    void prime_weights() {
        for (unsigned x = 0; x < layout.gx; ++x)
            for (unsigned k = 0; k < layout.panels(); ++k)
                layout.visit(Tensor::b, x, 0, k, [&](Access a) { cache.prime(supply.access_of(a)); });
    }

    double run() {
        const auto begin = supply.now();
        if (trace) *trace << "time_ns,event,logical_cta,k_panel,tensor,offset,rows,bytes_per_row,stride\n";
        for (unsigned sm = 0; sm < std::min<std::size_t>(hw.sms, ctas.size()); ++sm) launch(sm, sm);
        supply.run_until([&] { return retired == ctas.size(); });
        require(total.activation + total.weights == total.hit + total.merged + total.misses,
                "QKV L2 read accounting mismatch");
        require(total.output == layout.gz*layout.c_bytes(), "QKV output writes do not cover the result");
        return supply.now() - begin;
    }

    CountersGpu total;

private:
    struct Panel { unsigned pending = 0; };
    struct Cta {
        std::vector<Panel> panels;
        unsigned first_panel = 0, issued = 0, compute = 0, stores = 0, slot = 0;
        bool computing = false, completed = false;
    };

    void read(Access access, unsigned slot, gpu_replay::Supply::Event ready) {
        const auto bytes = size(access);
        (access.tensor == Tensor::b ? total.weights : total.activation) += bytes;
        cache.read(supply.access_of(access), access.tensor == Tensor::b, total, std::move(ready),
                   1, cache.requester_partition(slot));
    }

    void record(const char* event, unsigned id, unsigned panel, Access access = {}) {
        if (!trace || (!panel_trace && id != 0 && id + 1 != ctas.size())) return;
        *trace << std::setprecision(13) << supply.now() << ',' << event << ',' << id << ',' << panel << ',';
        if (access.rows) *trace << "ABC"[static_cast<unsigned>(access.tensor)];
        *trace << ',' << access.offset << ',' << access.rows << ',' << access.bytes_per_row << ',' << access.stride << '\n';
    }

    void launch(unsigned id, unsigned slot) {
        ctas[id].slot = slot;
        if (panel_trace) record("cta_launch", id, ctas[id].first_panel);
        ++launched;
        for (unsigned k = 0; k < std::min<std::size_t>(ctas[id].panels.size(), layout.slots-1); ++k)
            issue(id, k);
    }

    void issue(unsigned id, unsigned panel) {
        auto& cta = ctas[id];
        ++cta.issued;
        const auto tile = layout.tile_id(id%tiles);
        const auto global_panel = panel+cta.first_panel;
        if (panel_trace) record("panel_issue", id, global_panel);
        for (const auto tensor : {Tensor::a, Tensor::b}) {
            layout.visit(tensor, tile % layout.gx, tile / layout.gx, global_panel, [&](Access access) {
                ++cta.panels[panel].pending;
                access.id = next_access++;
                if (!panel_trace) record("cta_read_issue", id, global_panel, access);
                read(access, cta.slot, [this, id, panel, global_panel](double) {
                    if (--ctas[id].panels[panel].pending == 0) {
                        record("panel_ready", id, global_panel);
                        try_compute(id);
                    }
                });
            });
        }
    }

    void try_compute(unsigned id) {
        auto& cta = ctas[id];
        const unsigned k = cta.compute;
        if (cta.computing || k == cta.issued || cta.panels[k].pending) return;
        cta.computing = true;
        record("mma_start", id, k+cta.first_panel);
        // A consumed slot and the prefetched groups share the captured pipeline depth.
        if (cta.issued < cta.panels.size() && cta.issued < k + layout.slots) issue(id, cta.issued);
        const auto warps = hw.threads / 32;
        const auto ldmatrix = hw.ldmatrix + (k == 0 ? prologue_ldmatrix : 0);
        const double work = 2.0 * layout.tm * layout.tn * layout.tk;
        const double issue_cycles = (hw.hmmas + ldmatrix) * warps / hw.warp_issue;
        const double operands = (layout.tm + layout.tn) * layout.tk * element_bytes;
        const double smem_cycles = (operands + ldmatrix * warps * 512.0) / hw.shared_rate;
        const double cycles = hw.threads / hw.barrier_rate +
                              std::max({work / hw.tensor_rate, issue_cycles, smem_cycles});
        supply.schedule(supply.now() + cycles * 1000 / hw.sm_mhz, [this, id, k](double) {
            auto& cta = ctas[id];
            record("mma_complete", id, k+cta.first_panel);
            cta.computing = false;
            if (++cta.compute == cta.panels.size()) try_store(id);
            else try_compute(id);
        });
    }

    void try_store(unsigned id) {
        auto& cta = ctas[id];
        // 同一个 C tile 的后继分片等前序写回。不同 tile 的计算和回写可以重叠。
        if (cta.compute != cta.panels.size() || (id >= tiles && !ctas[id-tiles].completed)) return;
        const auto tile = layout.tile_id(id%tiles);
        const auto last_panel = cta.first_panel + static_cast<unsigned>(cta.panels.size());
        layout.visit(Tensor::c, tile % layout.gx, tile / layout.gx, 0, [&](Access access) {
            ++cta.stores;
            access.id = next_access++;
            total.output += size(access);
            const auto publish = [this, id, access, last_panel](double) {
                record("cta_write_issue", id, last_panel, access);
                supply.schedule(cache.service(supply.now(), size(access)), [this, id, access, last_panel](double) {
                    supply.write(access, [this, id, last_panel](double, bool ok) {
                        require(ok, "QKV output write failed");
                        if (--ctas[id].stores != 0) return;
                        ctas[id].completed = true;
                        ++retired;
                        record("cta_complete", id, last_panel);
                        if (id+tiles < launched) try_store(id+tiles);
                        if (launched < ctas.size()) launch(launched, ctas[id].slot);
                    });
                });
            };
            if (cta.first_panel) read(access, cta.slot, publish);
            else publish(supply.now());
        });
    }

    Layout layout;
    Hardware hw;
    GpuReplaySupply& supply;
    Cache& cache;
    std::ostream* trace;
    unsigned tiles;
    std::vector<Cta> ctas;
    bool panel_trace;
    unsigned prologue_ldmatrix;
    Address next_access = 1;
    unsigned launched = 0, retired = 0;
};

Route parse_route(std::string_view text) {
    if (text == "hbm") return Route::hbm;
    if (text == "staged") return Route::staged;
    if (text == "direct") return Route::direct;
    throw std::invalid_argument("Unknown Hybrid supply route");
}

Layout read_layout() {
    Layout layout{};
    require(bool(std::cin >> layout.m >> layout.n >> layout.k >> layout.tm >> layout.tn >> layout.tk >>
                 layout.slots >> layout.gx >> layout.gy >> layout.gz), "Missing QKV layout");
    require(layout.m && layout.n && layout.k && layout.tm && layout.tn && layout.tk && layout.gz &&
            layout.gx == ceil_div(layout.n, layout.tn) && layout.gy == ceil_div(layout.m, layout.tm) &&
            (layout.gz - 1) * layout.partition() < layout.panels(), "Invalid QKV geometry");
    return layout;
}

void read_dispatch(Layout& layout) {
    std::size_t count;
    require(bool(std::cin >> count), "Missing QKV CTA dispatch order");
    if (!count) return;
    require(layout.gz == 1 && count == static_cast<std::size_t>(layout.gx) * layout.gy,
            "QKV CTA order must cover the nonsplit grid");
    std::vector<bool> seen(count);
    layout.dispatch.resize(count);
    for (auto& tile : layout.dispatch) {
        require(bool(std::cin >> tile) && tile < count && !seen[tile], "Invalid QKV CTA order");
        seen[tile] = true;
    }
}

Hardware read_hardware() {
    Hardware hw{};
    Address legacy_l2_capacity;
    // 继续读取原硬件字段，A100 L2 容量统一由原生 worker 定义。
    require(bool(std::cin >> hw.sms >> hw.threads >> hw.hmmas >> hw.ldmatrix >> legacy_l2_capacity >>
                 hw.sm_mhz >> hw.tensor_rate >> hw.shared_rate >> hw.warp_issue >> hw.barrier_rate >>
                 hw.l2_lookup >> hw.l2_rate >> hw.hbm_latency >> hw.hbm_rate), "Missing QKV hardware");
    return hw;
}

Config memory_config(const Hardware& hw, Address local, Address replicas, unsigned credits) {
    Config config{};
    config.hbm = {hw.hbm_rate, GpuReplaySupply::ticks(hw.hbm_latency)};
    config.sram = {512, 0};
    config.hbm_local_bytes = local;
    config.hbm_capacity = local + replicas;
    config.lhb_capacity = replicas;
    config.rx_capacity = static_cast<Address>(credits) * page_bytes;
    config.sram_capacity = config.lhb_capacity + config.rx_capacity;
    config.device_credits = credits;
    return config;
}

constexpr Address kv_vector_bytes = 8 * 128 * element_bytes;
constexpr Address q_vector_bytes = 4096 * element_bytes;
constexpr unsigned kv_heads = 8;
constexpr unsigned query_heads = 32;
constexpr unsigned heads_per_kv = query_heads / kv_heads;
constexpr Address head_bytes = 128 * element_bytes;
constexpr unsigned prefill_attention_tile = 128;
constexpr Address ffn_vector_bytes = 12288 * element_bytes;
constexpr Address vocabulary = 151936;
constexpr Address attention_partial_per_split = 32 * (128 + 1) * 4;
// CUB's packed int64 ScanTileState writes one descriptor and one warp of padding.
constexpr Address scalar_scan_status_bytes = (1 + 32) * 2 * sizeof(std::int64_t);

struct ImmutableObject {
    GpuAccess access;
    unsigned prefix_tokens;
};

using Objects = std::unordered_map<std::string, ImmutableObject>;

Address page_aligned(Address bytes) {
    require(bytes <= std::numeric_limits<Address>::max() - page_bytes, "Address space overflow");
    return (bytes + page_bytes - 1) / page_bytes * page_bytes;
}

struct ForwardBuffers {
    Address hidden, residual, normalized, attention, projection, gate, activated, partial, raw_logits, logits, indices,
            positions, kv_indices, metadata, end;
    const bool norm_in_place;
    std::array<Address, 5> input_staging{};
    std::array<Address, 2> input_scalars{};
    Address scan_status = 0;
    Address split_length = 0, split_count = 0, uneven_batch = 0;

    ForwardBuffers(Address base, Address max_tokens, Address auxiliary, unsigned attention_splits, bool in_place,
                   bool replay_input_copy, bool scalar_scan)
        : norm_in_place(in_place) {
        const auto reserve = [&](Address bytes) {
            const auto start = base;
            base += page_aligned(bytes);
            return start;
        };
        hidden = reserve(max_tokens*q_vector_bytes);
        residual = reserve(max_tokens*q_vector_bytes);
        normalized = reserve(max_tokens*q_vector_bytes);
        attention = reserve(max_tokens*q_vector_bytes);
        projection = reserve(max_tokens*q_vector_bytes);
        gate = reserve(max_tokens*2*ffn_vector_bytes);
        activated = reserve(max_tokens*ffn_vector_bytes);
        partial = reserve(attention_splits * attention_partial_per_split);
        raw_logits = reserve(vocabulary*element_bytes);
        logits = reserve(vocabulary*4);
        indices = reserve(max_tokens*8);
        positions = reserve(max_tokens*8);
        kv_indices = reserve(max_tokens*8);
        metadata = reserve(std::max<Address>(auxiliary, page_bytes));
        if (replay_input_copy) {
            for (unsigned i = 0; i < input_staging.size(); ++i)
                input_staging[i] = reserve(sizeof(std::int64_t) * (i < 3 ? max_tokens : 1));
            for (auto& scalar : input_scalars) scalar = reserve(sizeof(std::int64_t));
        }
        if (scalar_scan) {
            scan_status = reserve(scalar_scan_status_bytes);
            split_length = replay_input_copy ? input_scalars[1] : reserve(sizeof(std::int64_t));
            split_count = reserve(sizeof(std::int32_t));
            uneven_batch = reserve(sizeof(std::int32_t));
        }
        end = base;
    }

    Address gate_input() const { return norm_in_place ? projection : normalized; }
    Address down_output() const { return norm_in_place ? residual : hidden; }
    Address final_normalized() const { return norm_in_place ? down_output() : normalized; }
};

const ImmutableObject& find_object(const Objects& objects, int layer, const std::string& role) {
    return objects.at(layer < 0 ? role : "layer." + std::to_string(layer) + "." + role);
}

void local_transfer(GpuReplaySupply& supply, Address address, Address bytes, bool write) {
    if (!bytes) return;
    bool completed = false;
    const auto done = [&completed](double, bool ok) {
        require(ok, "Aggregate local transfer failed");
        completed = true;
    };
    if (write) supply.write_local(address, bytes, done);
    else supply.read_local(address, bytes, done);
    supply.run_until([&] { return completed; });
}

using GroupIssue = std::function<void(unsigned, unsigned&)>;

void group_read(Cache& cache, GpuAccess range, bool weight, GpuCacheStats& stats, unsigned& pending,
                unsigned copies = 1, const gpu_replay::Supply::Event& ready = {}, int requester = -1) {
    if (!range.span_bytes || !range.spans) return;
    ++pending;
    cache.read(range, weight, stats, [&pending, ready](double at) {
        if (--pending == 0 && ready) ready(at);
    }, copies, requester);
}

constexpr Address stream_window = 1 << 20, stream_fragment_bytes = 64 << 10;
constexpr unsigned stream_read_depth = 3;

enum class ChainReplay { legacy, stream, geometry };

ChainReplay chain_replay_mode() {
    const char* raw = std::getenv("V3_CHAIN_REPLAY");
    if (!raw) return ChainReplay::legacy;
    const std::string_view mode(raw);
    require(mode == "stream" || mode == "geometry", "Invalid V3_CHAIN_REPLAY mode");
    return mode == "geometry" ? ChainReplay::geometry : ChainReplay::stream;
}

std::set<std::string> chain_replay_roles() {
    const char* raw = std::getenv("V3_CHAIN_ROLES");
    if (!raw) return {};
    std::set<std::string> selected;
    std::istringstream input(raw);
    for (std::string role; std::getline(input, role, ',');) {
        require(!role.empty() && selected.insert(role).second, "Invalid V3_CHAIN_ROLES list");
    }
    require(!selected.empty(), "V3_CHAIN_ROLES requires at least one role");
    return selected;
}

void stream_group_read(Cache& cache, GpuAccess range, bool weight, GpuCacheStats& stats, unsigned& pending,
                       const gpu_replay::Supply::Event& ready = {}) {
    if (range.route != Route::hbm || range.spans != 1) {
        group_read(cache, range, weight, stats, pending, 1, ready);
        return;
    }
    // 本地 HBM 可逐段交给 GPU 接口，两个端口并行推进。
    for (Address offset = 0; offset < range.span_bytes; offset += stream_fragment_bytes) {
        auto fragment = range;
        fragment.address += offset;
        fragment.span_bytes = std::min(stream_fragment_bytes, range.span_bytes - offset);
        group_read(cache, fragment, weight, stats, pending, 1, ready);
    }
}

void group_write(GpuReplaySupply& supply, Cache& cache, GpuAccess range, unsigned& pending) {
    if (!range.span_bytes || !range.spans) return;
    require(range.route == Route::hbm && range.valid(), "GPU writes require a local address range");
    ++pending;
    supply.schedule(cache.service(supply.now(), range.bytes()), [&, range](double) {
        auto left = std::make_shared<unsigned>(range.spans);
        for (unsigned row = 0; row < range.spans; ++row) {
            supply.write_local(range.address + row*range.stride, range.span_bytes,
                [&pending, left](double, bool ok) {
                    require(ok, "Grouped GPU write failed");
                    if (--*left == 0) --pending;
                });
        }
    });
}

Address group_boundary(Address size, unsigned group, unsigned groups) {
    return size / groups * group + std::min<Address>(group, size % groups);
}

GpuAccess group_slice(GpuAccess access, unsigned group, unsigned groups) {
    if (access.spans > 1) {
        const auto first = group_boundary(access.spans, group, groups);
        access.spans = group_boundary(access.spans, group+1, groups) - first;
        access.address += first*access.stride;
    } else {
        const auto first = group_boundary(access.span_bytes, group, groups);
        access.span_bytes = group_boundary(access.span_bytes, group+1, groups) - first;
        access.address += first;
    }
    return access;
}

void run_groups(GpuReplaySupply& supply, unsigned groups, const std::function<Time(unsigned)>& compute,
                const GroupIssue& read, const GroupIssue& write, unsigned read_depth = 1) {
    std::vector<unsigned> reading(groups);
    unsigned writing = 0;
    for (unsigned group = 0; group < std::min(groups, read_depth); ++group) read(group, reading[group]);
    for (unsigned group = 0; group < groups; ++group) {
        supply.run_until([&] { return reading[group] == 0; });
        // 当前组操作数就绪才开始计算。下一组读取和上一组写回可以共享供数端口。
        if (group + read_depth < groups) read(group + read_depth, reading[group + read_depth]);
        const auto duration = compute(group);
        if (duration) supply.advance_by(duration);
        write(group, writing);
    }
    supply.run_until([&] { return writing == 0; });
}

auto divided_compute(double compute_ns, unsigned groups) {
    const auto total = GpuReplaySupply::ticks(compute_ns);
    return [total, groups](unsigned group) {
        return group_boundary(total, group + 1, groups) - group_boundary(total, group, groups);
    };
}

struct AttentionCtas {
    unsigned resident = 0;
    double entry_ns = 0;
};

class LayerKv {
public:
    LayerKv(GpuReplaySupply& supply, Cache& cache, const std::vector<unsigned>& slots,
            Address base, unsigned capacity, unsigned prefill)
        : supply(supply), cache(cache), slots(slots), valid(capacity),
          kv{base, base + capacity * kv_vector_bytes},
          packed{kv[1] + capacity * kv_vector_bytes, kv[1] + (capacity + prefill) * kv_vector_bytes} {}

    void reset() { std::fill(valid.begin(), valid.end(), false); }

    void release(unsigned slot) {
        valid.at(slot) = false;
        for (const auto base : kv) cache.discard_packet({Route::hbm, base + slot * kv_vector_bytes, kv_vector_bytes});
    }

    void require_visible() const {
        for (const auto slot : slots) require(valid.at(slot), "Attention read an unpublished KV slot");
    }

    void copy_hbm(unsigned past, unsigned tokens, Address stride, bool pack, unsigned part = 0) {
        const Address bytes = tokens*kv_vector_bytes;
        for (unsigned which = pack ? part : 0; which < (pack ? part+1 : 2); ++which) {
            // A single HBM port charges the total useful bytes of the strided C columns.
            const auto src = supply.address_of({0, Tensor::c, q_vector_bytes + which*kv_vector_bytes, 0, 0, 0});
            require(bytes <= tokens*stride, "Invalid grouped K/V source size");
            local_transfer(supply, src, bytes, false);
            if (pack) local_transfer(supply, packed[which], bytes, true);
            else transfer_slots(past, tokens, which, true);
        }
        if (!pack) {
            for (unsigned r = 0; r < tokens; ++r) {
                const auto slot = slots.at(past+r);
                require(!valid.at(slot), "A KV slot was overwritten while visible");
                valid[slot] = true;
            }
        }
    }

    Address attend_hbm(unsigned past, unsigned tokens, bool decode) {
        for (unsigned which = 0; which < 2; ++which) {
            transfer_slots(0, decode ? past+tokens : past, which, false);
            if (!decode) local_transfer(supply, packed[which], tokens*kv_vector_bytes, false);
        }
        return 2 * (past+tokens) * kv_vector_bytes;
    }

    void copy_groups(unsigned past, unsigned tokens, Address stride, bool pack, unsigned part,
                     unsigned groups, double delay, GpuAccess indices, GpuCacheStats& stats,
                     ChainReplay replay) {
        const auto pipelined = replay != ChainReplay::legacy;
        if (replay == ChainReplay::geometry) {
            // The captured store kernel schedules two tokens per CTA. K and V
            // pack each use an independent tensor view of the projected C row.
            const auto wave = (pack ? 1u : 2u) * 108;
            groups = std::max(groups, static_cast<unsigned>(ceil_div(tokens, wave)));
        }
        groups = std::min(groups, tokens);
        const unsigned begin = pack ? part : 0;
        const unsigned end = pack ? part + 1 : 2;
        if (!pack) {
            for (unsigned row = 0; row < tokens; ++row)
                require(!valid.at(slots.at(past + row)), "A KV slot was overwritten while visible");
        }
        run_groups(supply, groups, divided_compute(delay, groups),
            [&](unsigned group, unsigned& pending) {
                group_read(cache, group_slice(indices, group, groups), false, stats, pending);
                const auto first = group_boundary(tokens, group, groups);
                const auto last = group_boundary(tokens, group + 1, groups);
                const auto src = supply.address_of({0, Tensor::c, first * stride + q_vector_bytes, 0, 0, 0});
                // K/V 列在同一输出行相邻。保留不同输出行之间的真实跨度。
                group_read(cache, {Route::hbm, src + begin*kv_vector_bytes,
                           (end - begin)*kv_vector_bytes, static_cast<unsigned>(last-first), stride},
                           false, stats, pending);
            },
            [&](unsigned group, unsigned& pending) {
                const auto first = group_boundary(tokens, group, groups);
                const auto last = group_boundary(tokens, group + 1, groups);
                for (auto which = begin; which < end; ++which) {
                    if (pack) {
                        group_write(supply, cache, {Route::hbm, packed[which] + first*kv_vector_bytes,
                                    (last-first)*kv_vector_bytes}, pending);
                    } else {
                        for_each_slot_range(past + first, past + last, which, [&](Address address, Address bytes) {
                            group_write(supply, cache, {Route::hbm, address, bytes}, pending);
                        });
                    }
                }
            }, pipelined ? stream_read_depth : 1);
        if (!pack) {
            for (unsigned row = 0; row < tokens; ++row) valid.at(slots.at(past + row)) = true;
        }
    }

    Address attend_groups(unsigned layer, unsigned past, unsigned tokens, bool decode, unsigned& groups,
                          double delay, GpuAccess query, GpuAccess output, const ImmutableObject* prefix,
                          GpuCacheStats& stats, unsigned head_mode = 0, unsigned heads_in_wave = 1) {
        require_visible();
        const auto chunk = decode ? ceil_div(ceil_div(past + tokens, groups), 32)*32 : prefill_attention_tile;
        const auto waves = head_mode ? heads_per_kv / heads_in_wave : 1;
        groups *= waves;
        struct Panel {
            unsigned tile, wave, first, last;
            bool need_query, last_in_wave;
        };
        const auto query_wave = [&](unsigned group) {
            const auto tile = group / waves;
            const auto first = decode ? std::min(past+tokens, chunk*tile) : 0;
            const auto last = decode ? std::min(past+tokens, first+chunk)
                                     : past + std::min(tokens, (tile+1)*chunk);
            return Panel{tile, group%waves, first, last, true, true};
        };
        std::vector<Panel> panels;
        if (!decode) {
            // A panel's fills can evict data before the next panel looks up K/V.
            // Use this order for every Prefill, including one with a prefix.
            for (unsigned group = 0; group < groups; ++group) {
                const auto wave = query_wave(group);
                for (auto first = wave.first; first < wave.last; first += prefill_attention_tile) {
                    const auto last = std::min(first + prefill_attention_tile, wave.last);
                    panels.push_back({wave.tile, wave.wave, first, last,
                                      first == wave.first, last == wave.last});
                }
            }
            groups = panels.size();
        }
        const auto access = [&](unsigned group) { return decode ? query_wave(group) : panels[group]; };
        Address kv_bytes = 0;
        std::vector<Address> work(groups+1);
        for (unsigned group = 0; group < groups; ++group) {
            const auto panel = access(group);
            work[group+1] = work[group] + (decode ? 1 : ceil_div(panel.last - panel.first, chunk));
        }
        const auto time = GpuReplaySupply::ticks(delay);
        const auto compute_end = [&](unsigned group) {
            return time/work.back()*work[group] + time%work.back()*work[group]/work.back();
        };
        run_groups(supply, groups, [&](unsigned group) { return compute_end(group+1) - compute_end(group); },
            [&](unsigned group, unsigned& pending) {
                const auto [tile, wave, first, last, need_query, last_in_wave] = access(group);
                if (need_query) {
                    auto q = query;
                    if (!decode) {
                        const unsigned start = tile*chunk;
                        q.address += start*q.stride;
                        q.spans = std::min(tokens-start, chunk);
                    }
                    read_query(q, wave, head_mode, heads_in_wave, stats, pending);
                }
                for (unsigned which = 0; which < 2; ++which) {
                    if (head_mode == 1) {
                        for (unsigned head = 0; head < kv_heads; ++head)
                            read_context(layer, prefix, past, first, last, which, stats, pending, head, heads_in_wave);
                    } else {
                        read_context(layer, prefix, decode ? past+tokens : past, first, last, which,
                                     stats, pending, kv_heads, heads_in_wave);
                    }
                }
                kv_bytes += 2*(last-first)*kv_vector_bytes*heads_in_wave;
            },
            [&](unsigned group, unsigned& pending) {
                if (decode) {
                    group_write(supply, cache, group_slice(output, group, groups), pending);
                } else {
                    const auto panel = access(group);
                    if (panel.last_in_wave && panel.wave == waves - 1) {
                        const auto first = panel.tile*chunk;
                        group_write(supply, cache, {Route::hbm, output.address + first*q_vector_bytes,
                                    std::min(tokens-first, chunk)*q_vector_bytes}, pending);
                    }
                }
            });
        return kv_bytes;
    }

    Address attend_decode_panels(unsigned layer, unsigned past, unsigned splits, double delay,
                                 GpuAccess query, GpuAccess output, Address indices, const ImmutableObject* prefix,
                                 GpuCacheStats& stats) {
        require_visible();
        constexpr unsigned panel_tokens = 32;
        const auto context = past + 1;
        const auto panels = ceil_div(context, splits*panel_tokens);
        const auto span = panels*panel_tokens;
        const auto compute = divided_compute(delay, panels);
        std::vector<unsigned> pending(splits), index_reads(splits);
        unsigned complete = 0, writes = 0;
        std::function<void(unsigned, unsigned)> issue;
        issue = [&](unsigned split, unsigned panel) {
            const auto first = split*span + panel*panel_tokens;
            const auto last = std::min(context, first + panel_tokens);
            if (first >= last) {
                ++complete;
                return;
            }
            const auto ready = [&, split, panel, last](double at) {
                supply.schedule(at + static_cast<double>(compute(panel))/fs_per_ns, [&, split, panel, last](double) {
                    if (last < std::min(context, (split+1)*span)) issue(split, panel+1);
                    else {
                        group_write(supply, cache, group_slice(output, split, splits), writes);
                        ++complete;
                    }
                });
            };
            const GpuAccess index_panel{Route::hbm, indices + first*sizeof(std::int64_t),
                                        (last-first)*sizeof(std::int64_t)};
            group_read(cache, index_panel, false, stats, index_reads[split], kv_heads, [&, split, panel, first, last, ready](double) {
                if (!panel) group_read(cache, query, false, stats, pending[split], 1, ready);
                for (unsigned which = 0; which < 2; ++which)
                    read_context(layer, prefix, context, first, last, which, stats, pending[split], kv_heads, 1, ready);
            });
        };
        for (unsigned split = 0; split < splits; ++split) issue(split, 0);
        supply.run_until([&] { return complete == splits && !writes; });
        return 2*static_cast<Address>(context)*kv_vector_bytes;
    }

    Address attend_resident(unsigned layer, unsigned past, unsigned tokens, unsigned& groups,
                            GpuAccess query, GpuAccess output, const ImmutableObject* prefix,
                            GpuCacheStats& stats, const attention_trace::Timing& timing) {
        require_visible();
        const auto tiles = ceil_div(tokens, prefill_attention_tile);
        const unsigned count = tiles * query_heads;
        const auto prefix_panels = ceil_div(past, prefill_attention_tile);
        struct Cta {
            unsigned next = 0, pending = 0, slot = 0;
        };
        std::vector<Cta> work(count);
        std::vector<unsigned> remaining_heads(tiles, query_heads);
        unsigned dispatched = 0, retired = 0, writing = 0;
        Address kv_bytes = 0;
        groups = 0;

        std::function<void(unsigned)> issue;
        std::function<void(unsigned, unsigned)> dispatch;
        issue = [&](unsigned id) {
            auto& cta = work[id];
            const auto requester = cache.requester_partition(cta.slot);
            const auto tile = id / query_heads;
            const auto kv_head = (id % query_heads) / heads_per_kv;
            const auto extend = std::min(tokens, (tile+1)*prefill_attention_tile);
            const auto panels = prefix_panels + ceil_div(extend, prefill_attention_tile);
            const bool prefix_panel = cta.next < prefix_panels;
            const auto first = prefix_panel ? cta.next*prefill_attention_tile
                                            : past + (cta.next-prefix_panels)*prefill_attention_tile;
            const auto last = std::min(first+prefill_attention_tile, prefix_panel ? past : past+extend);
            const auto panel = prefix_panel ? timing.prefix : timing.causal;
            const auto value_ready = [&, id, tile, panels, panel](double issued, double at) {
                auto next = panel.pv_issue(issued, at, at) + panel.pv_to_next_ns;
                const auto completed_panels = work[id].next + 1;
                if (completed_panels == panels) next += timing.before_store_ns;
                else if (completed_panels == prefix_panels) next += timing.prefix_to_causal_ns;
                supply.schedule(next, [&, id, tile, panels](double at) {
                    if (++work[id].next < panels) {
                        issue(id);
                        return;
                    }
                    // The stores from a completed query tile share one contiguous HBM range.
                    if (--remaining_heads[tile] == 0) {
                        const auto first_token = tile*prefill_attention_tile;
                        group_write(supply, cache, {Route::hbm, output.address + first_token*q_vector_bytes,
                                    std::min(tokens-first_token, prefill_attention_tile)*q_vector_bytes}, writing);
                    }
                    supply.schedule(at + timing.after_store_ns, [&, id](double) {
                        ++retired;
                        if (dispatched < count) dispatch(dispatched++, work[id].slot);
                    });
                });
            };
            // 当前块的 V 可与 QK、Softmax 重叠。下一个块等待累加状态更新。
            const auto issue_value = [&, id, first, last, kv_head, requester, value_ready](double time) {
                read_context(layer, prefix, past, first, last, 1, stats, work[id].pending,
                             kv_head, 1, [time, value_ready](double at) { value_ready(time, at); }, requester);
            };
            const auto panel_start = supply.now();
            supply.schedule(panel_start + panel.first_k_issue_ns,
                [&, id, first, last, kv_head, requester, panel_start, panel, issue_value](double) {
                    read_context(layer, prefix, past, first, last, 0, stats, work[id].pending, kv_head, 1,
                        [&, panel_start, panel, issue_value](double at) {
                            supply.schedule(panel.v_issue(panel_start, at), issue_value);
                        }, requester);
                });
            kv_bytes += 2*(last-first)*head_bytes;
            ++groups;
        };
        dispatch = [&](unsigned id, unsigned slot) {
            work[id].slot = slot;
            const auto start = (id / query_heads)*prefill_attention_tile;
            const auto head = id % query_heads;
            auto q = query;
            q.address += start*q.stride + head*head_bytes;
            q.span_bytes = head_bytes;
            q.spans = std::min(tokens-start, prefill_attention_tile);
            const auto prologue = supply.now() + timing.prologue_ns(past != 0);
            group_read(cache, q, false, stats, work[id].pending, 1, [&, id, prologue](double at) {
                supply.schedule(std::max(at, prologue), [&, id](double) { issue(id); });
            }, cache.requester_partition(slot));
        };
        // The captured launch is (sequence=1, Query head, Query tile).
        // A completed CTA releases one slot for the next linear Grid coordinate.
        supply.advance_by(GpuReplaySupply::ticks(timing.entry_ns));
        for (unsigned slot = 0; slot < std::min(timing.resident, count); ++slot) dispatch(dispatched++, slot);
        supply.run_until([&] { return retired == count && writing == 0; });
        return kv_bytes;
    }

    attention_trace::Result attend_trace(unsigned layer, GpuAccess query, GpuAccess output,
                                              const ImmutableObject* prefix, GpuCacheStats& stats,
                                              const attention_trace::Program& plan, attention_trace::Timing timing,
                                              Address metadata_base, Address stack_base,
                                              const std::vector<unsigned>& slot_partitions,
                                              bool measured_dispatch,
                                              std::array<GpuCacheStats, attention_trace::objects>& by_object) {
        require_visible();
        namespace tr = attention_trace;
        require(plan.strides[tr::q] == query.stride && plan.strides[tr::out] == q_vector_bytes &&
                plan.strides[tr::k] == kv_vector_bytes && plan.strides[tr::v] == kv_vector_bytes &&
                (!plan.past || (plan.strides[tr::prefix_k] == kv_vector_bytes &&
                                plan.strides[tr::prefix_v] == kv_vector_bytes)),
                "Trace tensor strides differ from the v3 Attention layout");
        const auto external = prefix ? prefix->prefix_tokens : 0u;
        const auto map = [&](tr::Object object, ReadSpan span, unsigned slot) -> GpuAccess {
            switch (object) {
                case tr::q: return {Route::hbm, query.address + span.address, span.bytes};
                case tr::k: return {Route::hbm, packed[0] + span.address, span.bytes};
                case tr::v: return {Route::hbm, packed[1] + span.address, span.bytes};
                case tr::out: return {Route::hbm, output.address + span.address, span.bytes};
                case tr::qo: return {Route::hbm, metadata_base + span.address, span.bytes};
                case tr::kv: return {Route::hbm, metadata_base + page_bytes + span.address, span.bytes};
                case tr::indices: return {Route::hbm, metadata_base + 2*page_bytes + span.address, span.bytes};
                case tr::stack: return {Route::hbm, stack_base + slot*tr::stack_slot_bytes + span.address, span.bytes};
                case tr::prefix_k:
                case tr::prefix_v: {
                    const auto which = unsigned(object == tr::prefix_v);
                    const auto token = span.address / kv_vector_bytes;
                    const auto tail = span.address % kv_vector_bytes;
                    if (token < external && tail + span.bytes <= (external-token)*kv_vector_bytes) {
                        const auto address = prefix->access.address +
                            (2*layer+which)*static_cast<Address>(external)*kv_vector_bytes + span.address;
                        return {prefix->access.route, address, span.bytes};
                    }
                    require(token >= external && token < plan.past && tail + span.bytes <= kv_vector_bytes,
                            "Trace range crosses a noncontiguous KV slot");
                    const auto row = slots.at(token-external);
                    require(valid.at(row), "Trace read an unpublished KV slot");
                    return {Route::hbm, kv[which] + row*kv_vector_bytes + tail, span.bytes};
                }
                default: throw std::logic_error("Unknown Attention trace operand");
            }
        };
        const auto active = std::min(timing.resident, plan.cta_count());
        std::vector<unsigned> partitions;
        if (!slot_partitions.empty()) {
            if (measured_dispatch) {
                const char* affinity_file = std::getenv("V3_ATTENTION_AFFINITY");
                require(affinity_file, "The measured dispatch requires an affinity file");
                std::ifstream stream(affinity_file);
                std::string header;
                require(bool(stream >> header) && header == "affinity", "Invalid Attention affinity file");
                timing.dispatch.resize(active);
                partitions.resize(active, 2);
                unsigned cta, slot, partition;
                while (stream >> cta >> slot >> partition) {
                    require(slot < active && partition < 2, "Invalid Attention affinity entry");
                    auto& placement = partitions[slot];
                    require(placement == 2 || placement == partition, "Attention slot changed partition");
                    placement = partition;
                    timing.dispatch[slot].push_back(cta);
                }
                require(stream.eof() && std::none_of(partitions.begin(), partitions.end(),
                    [](auto partition) { return partition > 1; }), "Incomplete Attention affinity file");
            } else {
                partitions = slot_partitions;
            }
        }
        tr::Replay replay(supply, cache, stats, plan, std::move(timing), map, [&](unsigned, unsigned slot) {
            return partitions.empty() ? cache.requester_partition(slot) : int(partitions.at(slot % partitions.size()));
        }, &by_object);
        const auto result = replay.run();
        for (const auto& item : by_object) {
            stats.hit += item.hit;
            stats.weight_hit += item.weight_hit;
            stats.merged += item.merged;
            stats.misses += item.misses;
            stats.request_sectors += item.request_sectors;
            stats.lookup_miss_sectors += item.lookup_miss_sectors;
            stats.new_hbm_sectors += item.new_hbm_sectors;
            stats.bypass_bytes += item.bypass_bytes;
            stats.remote_hit_sectors += item.remote_hit_sectors;
            stats.hbm_refill_extra_bytes += item.hbm_refill_extra_bytes;
        }
        return result;
    }

    Address copy(unsigned past, unsigned tokens, Address c_stride, bool pack, unsigned part = 0) {
        if (pack) cache.discard(packed[part], packed[part] + tokens*kv_vector_bytes);
        Address transferred = 0;
        unsigned remaining = tokens * (pack ? 1 : 2);
        for (unsigned r = 0; r < tokens; ++r) {
            const unsigned slot = slots.at(past+r);
            if (!pack) require(!valid.at(slot), "A KV slot was overwritten while visible");
            for (unsigned which = pack ? part : 0; which < (pack ? part+1 : 2); ++which) {
                const auto offset = r*c_stride + q_vector_bytes + which * kv_vector_bytes;
                const auto src = supply.address_of({0, Tensor::c, offset, 0, 0, 0});
                const auto dst = pack ? packed[which] + r*kv_vector_bytes : kv[which] + slot*kv_vector_bytes;
                read(src, transferred, [this, dst, &remaining](double) {
                    supply.write_local(dst, kv_vector_bytes, [&remaining](double, bool ok) {
                        require(ok, "Local KV write failed");
                        --remaining;
                    });
                });
            }
        }
        supply.run_until([&] { return remaining == 0; });
        if (!pack) {
            for (unsigned r = 0; r < tokens; ++r) valid.at(slots.at(past+r)) = true;
        }
        return transferred;
    }

    Address attend(unsigned past, unsigned tokens, bool decode) {
        unsigned remaining = 2*(past + tokens);
        Address transferred = 0;
        for (unsigned t = 0; t < past + tokens; ++t) {
            const auto slot = slots.at(t);
            const bool from_cache = decode || t < past;
            if (from_cache) require(valid.at(slot), "Attention read an unpublished KV slot");
            for (unsigned which = 0; which < 2; ++which) {
                const auto addr = from_cache ? kv[which] + slot*kv_vector_bytes
                                             : packed[which] + (t-past)*kv_vector_bytes;
                read(addr, transferred, [&remaining](double) { --remaining; });
            }
        }
        supply.run_until([&] { return remaining == 0; });
        return transferred;
    }

private:
    void read_query(GpuAccess query, unsigned wave, unsigned head_mode, unsigned heads_in_wave,
                    GpuCacheStats& stats, unsigned& pending, const gpu_replay::Supply::Event& ready = {}) {
        if (!head_mode) {
            group_read(cache, query, false, stats, pending, 1, ready);
            return;
        }
        const auto heads_per_access = head_mode == 1 ? 1u : heads_in_wave;
        auto slice = query;
        slice.span_bytes = head_bytes*heads_per_access;
        for (auto head = wave*heads_in_wave; head < query_heads; head += heads_per_kv) {
            for (unsigned offset = 0; offset < heads_in_wave; offset += heads_per_access) {
                slice.address = query.address + (head+offset)*head_bytes;
                group_read(cache, slice, false, stats, pending, 1, ready);
            }
        }
    }

    template <typename Visit>
    void for_each_slot_range(unsigned begin, unsigned end, unsigned which, Visit visit) {
        while (begin < end) {
            const auto first = slots.at(begin);
            unsigned next = begin;
            do {
                ++next;
            } while (next < end && slots[next] == first + next-begin);
            visit(kv[which] + first*kv_vector_bytes, (next-begin)*kv_vector_bytes);
            begin = next;
        }
    }

    void read_context(unsigned layer, const ImmutableObject* prefix, unsigned online_end, unsigned begin,
                      unsigned end, unsigned which, GpuCacheStats& stats, unsigned& pending,
                      unsigned head = kv_heads, unsigned copies = 1, const gpu_replay::Supply::Event& ready = {},
                      int requester = -1) {
        const auto read_range = [&](GpuAccess access) {
            if (head < kv_heads) {
                access.address += head * head_bytes;
                access.spans = access.span_bytes / kv_vector_bytes;
                access.span_bytes = head_bytes;
                access.stride = kv_vector_bytes;
            }
            group_read(cache, access, false, stats, pending, copies, ready, requester);
        };
        const auto prefix_tokens = prefix ? prefix->prefix_tokens : 0;
        const auto prefix_end = std::min(end, prefix_tokens);
        if (begin < prefix_end) {
            auto part = prefix->access;
            part.address += ((2*layer+which)*static_cast<Address>(prefix_tokens) + begin)*kv_vector_bytes;
            part.span_bytes = (prefix_end-begin)*kv_vector_bytes;
            read_range(part);
        }
        const auto local_begin = std::max(begin, prefix_tokens);
        const auto local_end = std::min(end, online_end);
        if (local_begin < local_end) {
            for_each_slot_range(local_begin-prefix_tokens, local_end-prefix_tokens, which,
                [&](Address address, Address bytes) {
                    read_range({Route::hbm, address, bytes});
                });
        }
        const auto packed_begin = std::max(begin, online_end);
        if (packed_begin < end) {
            read_range({Route::hbm, packed[which] + (packed_begin-online_end)*kv_vector_bytes,
                       (end-packed_begin)*kv_vector_bytes});
        }
    }

    void transfer_slots(unsigned begin, unsigned tokens, unsigned which, bool write) {
        if (!write) {
            for (unsigned t = begin; t < begin + tokens; ++t)
                require(valid.at(slots.at(t)), "Attention read an unpublished KV slot");
        }
        for_each_slot_range(begin, begin + tokens, which, [&](Address address, Address bytes) {
            local_transfer(supply, address, bytes, write);
        });
    }

    void read(Address address, Address& transferred, gpu_replay::Supply::Event ready) {
        transferred += kv_vector_bytes;
        cache.read({Route::hbm, address, kv_vector_bytes}, false, total, std::move(ready));
    }

    GpuReplaySupply& supply;
    Cache& cache;
    const std::vector<unsigned>& slots;
    std::vector<bool> valid;
    Address kv[2];
    Address packed[2];
    CountersGpu total;
};

struct NodeStats {
    Address weight_hit = 0, kv_read = 0, kv_write = 0;
};

NodeStats run_node(const std::string& role, const Layout& shape, const Hardware& hw, GpuReplaySupply& supply,
                   Cache& cache, LayerKv* kv, unsigned past, bool decode, double delay,
                   std::ostream* trace = nullptr, bool grouped_hbm = false) {
    NodeStats result;
    if (role == "qkv") {
        Replay replay(shape, hw, supply, cache, trace);
        replay.run();
        result.weight_hit = replay.total.weight_hit;
    } else if (role == "kv_store") {
        require(kv, "KV store requires a layer");
        if (grouped_hbm) kv->copy_hbm(past, shape.m, shape.n * element_bytes, false);
        else kv->copy(past, shape.m, shape.n * element_bytes, false);
        result.kv_write = shape.m * 2 * kv_vector_bytes;
    } else if (role == "kv_pack_k" || role == "kv_pack_v") {
        require(kv, "KV pack requires a layer");
        if (grouped_hbm) kv->copy_hbm(past, shape.m, shape.n * element_bytes, true, role == "kv_pack_v");
        else kv->copy(past, shape.m, shape.n * element_bytes, true, role == "kv_pack_v");
    } else if (role == "prefill_attention" || role == "decode_attention_tiles") {
        require(kv, "Attention requires a layer");
        result.kv_read = grouped_hbm ? kv->attend_hbm(past, shape.m, decode) : kv->attend(past, shape.m, decode);
    }
    if (delay > 0) {
        bool done = false;
        supply.schedule(supply.now() + delay, [&done](double) { done = true; });
        supply.run_until([&] { return done; });
    }
    return result;
}

void write_node_stats(std::ostream& out, double begin, double end, const NodeStats& node,
                      const Counters& before, const Counters& after) {
    out << begin << ',' << end << ',' << node.weight_hit << ',' << node.kv_read << ',' << node.kv_write
        << ',' << after.hbm_local_read - before.hbm_local_read
        << ',' << after.hbm_local_write - before.hbm_local_write
        << ',' << after.hbm_replica_read - before.hbm_replica_read
        << ',' << after.hbm_replica_write - before.hbm_replica_write
        << ',' << after.lhb_read - before.lhb_read
        << ',' << after.hbf_submitted - before.hbf_submitted
        << ',' << after.hbf_read_bytes - before.hbf_read_bytes;
}

constexpr auto node_header = "role,start_ns,end_ns,weight_l2_hit_bytes,logical_kv_read_bytes,logical_kv_write_bytes,"
                             "hbm_local_read,hbm_local_write,hbm_replica_read,hbm_replica_write,lhb_read,hbf_pages,hbf_bytes";

void stream_gemm_inputs(GpuReplaySupply& supply, Address input, Address input_bytes,
                        Address weight, Address weight_bytes, unsigned panels, double compute_ns,
                        bool route_weight = false) {
    unsigned pending = 0;
    const auto submit_panel = [&](unsigned panel) {
        const auto submit_range = [&](Address base, Address count, bool selected_weight) {
            const Address first = count * panel / panels;
            const Address limit = count * (panel + 1) / panels;
            if (limit == first) return;
            ++pending;
            const auto complete = [&](double, bool ok) {
                require(ok, "Aggregate GEMM input transfer failed");
                --pending;
            };
            if (selected_weight) supply.read_selected_weight(base + first, limit - first, complete);
            else supply.read_local(base + first, limit - first, complete);
        };
        submit_range(input, input_bytes, false);
        submit_range(weight, weight_bytes, route_weight);
    };
    submit_panel(0);
    for (unsigned panel = 0; panel < panels; ++panel) {
        supply.run_until([&] { return pending == 0; });
        // 一组操作数就绪后计算，下一组同时使用共享 HBM 端口预取。
        if (panel + 1 < panels) submit_panel(panel + 1);
        supply.advance_by(GpuReplaySupply::ticks(compute_ns/panels));
    }
}

struct PrefetchConfig {
    unsigned lookahead_layers = 0;
    unsigned pages_per_layer = 0;
    unsigned in_flight_pages = 0;
};

class QkvPrefetch {
public:
    QkvPrefetch(GpuReplaySupply& supply, PrefetchConfig config, const std::vector<Route>& routes,
                const std::vector<bool>& address_qkv, Address weight_bytes)
        : scheduler(supply.prefetch_scheduler()), config(config), routes(routes), address_qkv(address_qkv),
          weight_bytes(weight_bytes) {
        if (config.in_flight_pages) scheduler.set_limit(config.in_flight_pages);
    }

    void begin_step(const Layout& shape, unsigned sms) {
        current_layer = -1;
        address_pages.clear();
        if (!config.lookahead_layers ||
            std::none_of(address_qkv.begin(), address_qkv.end(), [](bool enabled) { return enabled; })) return;
        std::unordered_set<Address> seen;
        // 以首批 CTA 的第一个 K 分块为依据，沿与执行相同的地址顺序选页。
        for (unsigned rank = 0; rank < std::min(sms, shape.gx * shape.gy) &&
             address_pages.size() < config.pages_per_layer; ++rank) {
            const auto tile = shape.tile_id(rank);
            shape.visit(Tensor::b, tile % shape.gx, tile / shape.gx, 0, [&](const Access& access) {
                for (unsigned row = 0; row < access.rows && address_pages.size() < config.pages_per_layer; ++row) {
                    const auto first = access.offset + row * access.stride;
                    const auto last = (first + access.bytes_per_row - 1) / page_bytes;
                    for (auto page = first / page_bytes; page <= last &&
                         address_pages.size() < config.pages_per_layer; ++page) {
                        if (seen.insert(page).second) address_pages.push_back(page * page_bytes);
                    }
                }
            });
        }
    }

    void on_node(int layer) {
        if (!config.lookahead_layers || layer <= current_layer) return;
        current_layer = layer;
        scheduler.advance(layer);
        const auto target = static_cast<unsigned>(layer) + config.lookahead_layers;
        if (target >= routes.size() || routes[target] == Route::hbm) return;
        std::vector<Address> pages;
        const auto base = target * weight_bytes;
        if (address_qkv[target]) {
            pages.reserve(address_pages.size());
            for (auto offset : address_pages) pages.push_back(base + offset);
        } else {
            pages.reserve(config.pages_per_layer);
            for (unsigned page = 0; page < config.pages_per_layer; ++page)
                pages.push_back(base + static_cast<Address>(page) * page_bytes);
        }
        if (!pages.empty()) scheduler.submit(routes[target], std::move(pages), target);
    }

    void end_step() { scheduler.clear(); }

    std::uint64_t unissued() const { return scheduler.unissued(); }
    std::uint64_t present() const { return scheduler.present(); }
    std::uint64_t blocked() const { return scheduler.blocked(); }

private:
    PrefetchScheduler& scheduler;
    PrefetchConfig config;
    const std::vector<Route>& routes;
    const std::vector<bool>& address_qkv;
    Address weight_bytes;
    int current_layer = -1;
    std::vector<Address> address_pages;
};

int layer(char** argv) {
    const auto route = parse_route(argv[2]);
    const unsigned credits = std::stoul(argv[3]);
    const Address replicas = std::stoull(argv[4]) * page_bytes;
    require(credits && replicas, "Invalid layer memory limits");
    const auto p = read_layout();
    const auto hp = read_hardware();
    const auto d = read_layout();
    const auto hd = read_hardware();
    require(p.gz == 1 && d.gz == 1 && p.slots >= 2 && d.slots >= 2 && d.m == 1 &&
            p.n == d.n && p.k == d.k && p.tk == d.tk, "Unsupported Prefill/Decode layouts");
    unsigned phases;
    require(bool(std::cin >> phases) && phases >= 2, "Missing layer phases");
    std::vector<unsigned> slots(p.m + phases - 1);
    std::vector<bool> seen(slots.size());
    for (auto& slot : slots) {
        require(bool(std::cin >> slot) && slot < seen.size() && !seen[slot], "Invalid KV slot mapping");
        seen[slot] = true;
    }
    const Address base = p.b_bytes() + phases * (p.a_bytes() + p.c_bytes());
    const auto config = memory_config(hp, base + 2*(slots.size() + p.m)*kv_vector_bytes, replicas, credits);
    std::unique_ptr<SystemCDevice> device;
    if (route != Route::hbm) device = std::make_unique<SystemCDevice>();
    GpuReplaySupply supply(config, device.get(), route, p.a_bytes(), p.b_bytes(), {}, p.c_bytes());
    auto geometry = a100_l2_geometry();
    const auto slice_timing = l2_slices(&geometry);
    Cache cache(a100_l2_bytes, hp.l2_lookup, hp.l2_rate, supply, false, false, false,
                geometry, a100_l2_peer_hit_cycles * 1000 / hp.sm_mhz, false, false, slice_timing);
    LayerKv kv(supply, cache, slots, base, static_cast<unsigned>(slots.size()), p.m);
    unsigned expected_past = 0;
    std::cout << "phase,step," << node_header << '\n' << std::setprecision(13);
    for (unsigned step = 0; step < phases; ++step) {
        const auto& shape = step == 0 ? p : d;
        const auto& hw = step == 0 ? hp : hd;
        unsigned past, nodes;
        require(bool(std::cin >> past >> nodes) && past == expected_past && nodes, "Discontinuous layer context");
        supply.select_launch(step);
        for (unsigned ordinal = 0; ordinal < nodes; ++ordinal) {
            std::string role;
            double delay;
            require(bool(std::cin >> role >> delay) && delay >= 0 && std::isfinite(delay), "Missing layer node");
            const auto begin = supply.now();
            const auto before = supply.counters();
            std::ofstream trace;
            if (role == "qkv") {
                trace.open(std::string(argv[5]) + "/qkv_" + std::to_string(step) + ".csv");
                require(bool(trace), "Could not open layer QKV event output");
            }
            const auto result = run_node(role, shape, hw, supply, cache, &kv, past, step != 0, delay,
                                         trace.is_open() ? &trace : nullptr);
            if (trace.is_open()) require(bool(trace.flush()), "Could not finish layer QKV event output");
            std::cout << (step ? "decode" : "prefill") << ',' << step << ',' << role << ',';
            write_node_stats(std::cout, begin, supply.now(), result, before, supply.counters());
            std::cout << '\n';
        }
        expected_past += shape.m;
    }
    supply.drain();
    return 0;
}

void run_prefill_attention(GpuReplaySupply& supply, Address base, Address workspace,
                           Address read, Address write, double execution_ns) {
    unsigned pending = 0;
    const auto complete = [&pending](double, bool ok) {
        require(ok, "Aggregate Attention transfer failed");
        --pending;
    };
    // 扇区计数只确定流量。复用已分配的窗口计费，不把重复读取当成新增驻留容量。
    while (read) {
        const auto bytes = std::min(read, workspace);
        ++pending;
        supply.read_local(base, bytes, complete);
        read -= bytes;
    }
    while (write) {
        const auto bytes = std::min(write, workspace);
        ++pending;
        supply.write_local(base, bytes, complete);
        write -= bytes;
    }
    supply.advance_by(GpuReplaySupply::ticks(execution_ns));
    supply.run_until([&] { return pending == 0; });
}

GpuAccess local_view(Address base, Address bytes) { return {Route::hbm, base, bytes}; }

GpuAccess qkv_columns(const GpuReplaySupply& supply, const Layout& shape, Address offset, Address bytes) {
    const auto base = supply.address_of({0, Tensor::c, offset, 0, 0, 0});
    return {Route::hbm, base, bytes, shape.m, shape.n*element_bytes};
}

void run_tensor_groups(GpuReplaySupply& supply, Cache& cache, const std::vector<GpuAccess>& read,
                       const std::vector<GpuAccess>& write, const std::optional<GpuAccess>& shared_weight,
                       unsigned groups, double delay, GpuCacheStats& stats, bool stream = false,
                       bool dependent_index = false) {
    run_groups(supply, groups, divided_compute(delay, groups),
        [&](unsigned g, unsigned& pending) {
            if (dependent_index) {
                group_read(cache, group_slice(read.back(), g, groups), false, stats, pending);
                supply.run_until([&] { return pending == 0; });
            }
            for (std::size_t i = 0; i < read.size() - static_cast<unsigned>(dependent_index); ++i) {
                auto range = group_slice(read[i], g, groups);
                if (stream) stream_group_read(cache, range, false, stats, pending);
                else group_read(cache, range, false, stats, pending);
            }
            if (shared_weight) group_read(cache, *shared_weight, true, stats, pending);
        },
        [&](unsigned g, unsigned& pending) {
            for (auto range : write) group_write(supply, cache, group_slice(range, g, groups), pending);
        }, stream ? stream_read_depth : 1);
}

void run_qknorm_iterations(GpuReplaySupply& supply, Cache& cache, const Layout& shape, GpuAccess weights,
                           unsigned groups, unsigned heads_per_iteration, double delay, GpuCacheStats& stats) {
    constexpr unsigned heads = query_heads + kv_heads;
    const auto total = shape.m * heads;
    require(groups == ceil_div(total, heads_per_iteration), "Invalid QK Norm grid-stride coverage");
    const auto qk = qkv_columns(supply, shape, 0, heads * head_bytes);
    const auto boundary = [&](unsigned g) {
        return std::min<Address>(total, Address(g) * heads_per_iteration);
    };
    const auto each_range = [&](unsigned g, auto use) {
        auto first = boundary(g);
        const auto last = boundary(g + 1);
        // A round can start halfway through a token. Full Q/K rows keep the V gap.
        if (const auto head = first % heads) {
            const auto count = std::min(last - first, heads - head);
            use(local_view(qk.address + first / heads * qk.stride + head * head_bytes, count * head_bytes));
            first += count;
        }
        const auto full_rows = (last - first) / heads;
        if (full_rows) {
            use(GpuAccess{Route::hbm, qk.address + first / heads * qk.stride, qk.span_bytes,
                          static_cast<unsigned>(full_rows), qk.stride});
            first += full_rows * heads;
        }
        if (first < last) use(local_view(qk.address + first / heads * qk.stride, (last - first) * head_bytes));
    };
    const auto ticks = GpuReplaySupply::ticks(delay);
    run_groups(supply, groups, [&](unsigned g) {
        return group_boundary(ticks, boundary(g + 1), total) - group_boundary(ticks, boundary(g), total);
    }, [&](unsigned g, unsigned& pending) {
        const auto first = boundary(g), last = boundary(g + 1);
        const bool multiple_rows = first / heads != (last - 1) / heads;
        const bool q = multiple_rows || first % heads < query_heads;
        const bool k = multiple_rows || (last - 1) % heads >= query_heads;
        auto scales = weights;
        scales.address += q ? 0 : head_bytes;
        scales.span_bytes = (q + k) * head_bytes;
        group_read(cache, scales, true, stats, pending);
        each_range(g, [&](GpuAccess range) { group_read(cache, range, false, stats, pending); });
    }, [&](unsigned g, unsigned& pending) {
        each_range(g, [&](GpuAccess range) { group_write(supply, cache, range, pending); });
    });
}

void run_activation_tiles(GpuReplaySupply& supply, Cache& cache, const ForwardBuffers& b, unsigned tokens,
                          unsigned groups, Address wave_bytes, double delay, GpuCacheStats& stats) {
    const Address bytes = Address(tokens) * ffn_vector_bytes;
    require(groups == ceil_div(bytes, wave_bytes), "SiLU tile coverage disagrees with the captured launch");
    const auto boundary = [&](unsigned g) { return std::min(bytes, g * wave_bytes); };
    const auto ticks = GpuReplaySupply::ticks(delay);
    run_groups(supply, groups, [&](unsigned g) {
        return group_boundary(ticks, boundary(g+1)/element_bytes, bytes/element_bytes) -
               group_boundary(ticks, boundary(g)/element_bytes, bytes/element_bytes);
    }, [&](unsigned g, unsigned& pending) {
        auto first = boundary(g);
        const auto last = boundary(g+1);
        while (first < last) {
            const auto offset = first % ffn_vector_bytes;
            const auto length = std::min(last-first, ffn_vector_bytes-offset);
            const auto gate = b.gate + 2 * (first-offset) + offset;
            group_read(cache, local_view(gate, length), false, stats, pending);
            group_read(cache, local_view(gate + ffn_vector_bytes, length), false, stats, pending);
            first += length;
        }
    }, [&](unsigned g, unsigned& pending) {
        group_write(supply, cache, local_view(b.activated + boundary(g), boundary(g+1)-boundary(g)), pending);
    });
}

void run_input_copy(GpuReplaySupply& supply, Cache& cache, const ForwardBuffers& b, unsigned tokens,
                    double delay, GpuCacheStats& stats) {
    constexpr Address scalar_bytes = sizeof(std::int64_t);
    constexpr Address block_bytes = 256 * scalar_bytes;
    const std::array destinations{b.indices, b.positions, b.kv_indices, b.input_scalars[0], b.input_scalars[1]};
    unsigned reading = 0, writing = 0;
    supply.advance_by(GpuReplaySupply::ticks(delay));
    for (unsigned i = 0; i < destinations.size(); ++i) {
        const Address size = scalar_bytes * (i < 3 ? tokens : 1);
        for (Address offset = 0; offset < size; offset += block_bytes) {
            const auto bytes = std::min(block_bytes, size-offset);
            const auto destination = local_view(destinations[i]+offset, bytes);
            ++reading;
            cache.read(local_view(b.input_staging[i]+offset, bytes), false, stats, [&, destination](double) {
                group_write(supply, cache, destination, writing);
                --reading;
            });
        }
    }
    supply.run_until([&] { return !reading && !writing; });
}

void run_bound_gemm(GpuReplaySupply& supply, Cache& cache, GpuAccess input, GpuAccess weight, GpuAccess output,
                    unsigned splits, unsigned groups, double delay, GpuCacheStats& stats, bool stream = false) {
    // 分组 GEMM 对权重做单次流式读取，地址由源张量决定。CTA 级 QKV 单独模拟重复读。
    weight.cache = CachePolicy::bypass;
    if (stream)
        groups = std::max(groups, static_cast<unsigned>((weight.span_bytes / splits + stream_window - 1)
                                                       / stream_window));
    const auto split_compute = divided_compute(delay, splits);
    for (unsigned z = 0; z < splits; ++z) {
        const auto a = group_slice(input, z, splits);
        const auto b = group_slice(weight, z, splits);
        const auto duration = split_compute(z);
        run_groups(supply, groups, [&](unsigned g) {
            return group_boundary(duration, g+1, groups) - group_boundary(duration, g, groups);
        }, [&](unsigned g, unsigned& pending) {
            group_read(cache, group_slice(a, g, groups), false, stats, pending);
            const auto range = group_slice(b, g, groups);
            if (stream) stream_group_read(cache, range, true, stats, pending);
            else group_read(cache, range, true, stats, pending);
            if (z && !g) group_read(cache, output, false, stats, pending);
        }, [&](unsigned g, unsigned& pending) {
            if (g+1 == groups) group_write(supply, cache, output, pending);
        }, stream ? stream_read_depth : 1);
    }
}

struct GemmGeometry {
    unsigned tm = 0, tn = 0, tk = 0, gx = 0, gy = 0, ctas = 0, k_panels = 0, m_group = 0;
    unsigned wave_depth = 0;
    bool wave_partitions = false;
};

GpuAccess matrix_region(GpuAccess base, unsigned row, unsigned rows, unsigned col, unsigned cols,
                        unsigned row_width) {
    const auto stride = static_cast<Address>(row_width) * element_bytes;
    base.address += row*stride + col*element_bytes;
    if (cols == row_width) {
        base.span_bytes = rows*stride;
    } else {
        base.span_bytes = cols*element_bytes;
        base.spans = rows;
        base.stride = stride;
    }
    return base;
}

unsigned run_decode_splitk(GpuReplaySupply& supply, Cache& cache, GpuAccess input, GpuAccess weight,
                           GpuAccess output, unsigned n, unsigned k, unsigned splits, const GemmGeometry& tile,
                           unsigned sms, bool address_dependent_hbm, double delay, GpuCacheStats& stats) {
    require(tile.gy == 1 && tile.gx == ceil_div(n, tile.tn) && tile.ctas && tile.wave_depth &&
            k % (splits * tile.tk) == 0 && n % tile.tn == 0 && weight.route == Route::hbm,
            "Unsupported resident Decode Split-K geometry");
    const auto ctas = tile.gx * splits;
    const auto split_width = k / splits;
    const auto panels = split_width / tile.tk;
    const auto wave_delay = divided_compute(delay, ceil_div(ctas, sms));
    weight.cache = CachePolicy::bypass;
    for (unsigned first = 0; first < ctas; first += tile.ctas) {
        const auto end = std::min(first + tile.ctas, ctas);
        const auto visit_cohorts = [&](auto visit) {
            for (auto rank = first; rank < end;) {
                const auto split = rank / tile.gx;
                const auto column = rank % tile.gx * tile.tn;
                const auto next = std::min(end, (split+1) * tile.gx);
                visit(split, column, (next-rank) * tile.tn);
                rank = next;
            }
        };
        Time compute = 0;
        for (auto wave = first/sms; wave < ceil_div(end, sms); ++wave) compute += wave_delay(wave);
        const auto part = [=](unsigned panel) {
            return group_boundary(compute, panel+1, panels) - group_boundary(compute, panel, panels);
        };
        run_groups(supply, panels, part,
            [&](unsigned panel, unsigned& pending) {
                visit_cohorts([&](unsigned z, unsigned first_column, unsigned columns) {
                    const auto k_first = z*split_width + panel*tile.tk;
                    group_read(cache, matrix_region(input, 0, 1, k_first, tile.tk, k), false, stats, pending);
                    if (address_dependent_hbm) {
                        group_read(cache, matrix_region(weight, first_column, columns, k_first, tile.tk, k),
                                   true, stats, pending);
                        return;
                    }
                    // The aggregate local HBM port can pack a tile's bytes into one
                    // contiguous bypass transfer because it does not route by address.
                    const auto offset = (Address(z)*n*split_width + Address(first_column)*split_width +
                                         Address(panel)*columns*tile.tk)*element_bytes;
                    auto bytes = weight;
                    bytes.address += offset;
                    bytes.span_bytes = Address(columns)*tile.tk*element_bytes;
                    stream_group_read(cache, bytes, true, stats, pending);
                });
            }, [&](unsigned panel, unsigned& pending) {
                if (panel+1 != panels) return;
                visit_cohorts([&](unsigned z, unsigned first_column, unsigned columns) {
                    const auto part_c = local_view(output.address + first_column*element_bytes, columns*element_bytes);
                    if (z) {
                        // The output semaphore gates this accumulator, after the
                        // async work of both K partitions has already progressed.
                        supply.run_until([&] { return pending == 0; });
                        unsigned prior = 0;
                        group_read(cache, part_c, false, stats, prior);
                        supply.run_until([&] { return prior == 0; });
                    }
                    group_write(supply, cache, part_c, pending);
                });
            }, tile.wave_depth);
    }
    return panels * ceil_div(ctas, tile.ctas);
}

unsigned run_single_wave_gemm(GpuReplaySupply& supply, Cache& cache, GpuAccess input, GpuAccess weight,
                               GpuAccess output, unsigned m, unsigned n, unsigned k, unsigned splits,
                               GemmGeometry tile, unsigned stages, bool stream_weights, double delay, GpuCacheStats& stats) {
    require(splits && stages >= 2 && stages <= 16 && tile.tk && tile.tm >= m && tile.gy == 1 &&
            tile.tn && tile.gx == ceil_div(n, tile.tn) && splits <= tile.ctas / tile.gx,
            "Async GEMM requires a single resident CTA wave");
    const auto panels_per_split = ceil_div(ceil_div(k, tile.tk), splits);
    const auto split_width = panels_per_split * tile.tk;
    const auto compute_time = divided_compute(delay, panels_per_split);
    weight.cache = CachePolicy::bypass;
    stream_weights = stream_weights && weight.route == Route::hbm;

    struct Split {
        unsigned next_issue = 0, next_compute = 0;
        bool computing = false;
        std::vector<unsigned> pending;
    };
    std::vector<Split> wave(splits);
    for (unsigned z = 0; z < splits; ++z) {
        const auto start = z * split_width;
        require(start < k, "Empty parallel Split-K partition");
        wave[z].pending.resize(ceil_div(std::min(k - start, split_width), tile.tk));
    }

    unsigned retired = 0;
    std::function<void(unsigned)> try_compute;
    const auto issue_next = [&](unsigned z) {
        auto& split = wave[z];
        const auto panel = split.next_issue++;
        const auto first = z * split_width + panel * tile.tk;
        const auto width = std::min(tile.tk, k - first);
        const auto ready = [&, z](double) { try_compute(z); };
        group_read(cache, matrix_region(input, 0, m, first, width, k), false, stats, split.pending[panel], 1, ready);
        if (stream_weights) {
            // This path bypasses L2 and the local HBM service has no address-dependent timing.
            // Pack this panel's exact weight bytes into the existing port transfer fragments.
            auto transfer = weight;
            transfer.address += static_cast<Address>(n) * first * element_bytes;
            transfer.span_bytes = static_cast<Address>(n) * width * element_bytes;
            stream_group_read(cache, transfer, true, stats, split.pending[panel], ready);
        } else {
            group_read(cache, matrix_region(weight, 0, n, first, width, k), true, stats, split.pending[panel], 1, ready);
        }
    };
    try_compute = [&](unsigned z) {
        auto& split = wave[z];
        const auto panel = split.next_compute;
        if (split.computing || panel == split.next_issue || split.pending[panel]) return;
        split.computing = true;
        if (split.next_issue < split.pending.size()) issue_next(z);
        supply.schedule(supply.now() + static_cast<double>(compute_time(panel)) / fs_per_ns, [&, z](double) {
            auto& active = wave[z];
            active.computing = false;
            if (++active.next_compute == active.pending.size()) ++retired;
            else try_compute(z);
        });
    };
    // Each independent K partition has its own async operand window. All
    // partitions keep sharing the original HBM and GPU-return ports.
    for (unsigned panel = 0; panel < stages - 1; ++panel)
        for (unsigned z = 0; z < splits; ++z)
            if (panel < wave[z].pending.size()) issue_next(z);
    supply.run_until([&] { return retired == splits; });
    unsigned writing = 0;
    group_write(supply, cache, output, writing);
    supply.run_until([&] { return writing == 0; });
    return panels_per_split;
}

unsigned run_gemm_tiles(GpuReplaySupply& supply, Cache& cache, GpuAccess input, GpuAccess weight,
                        GpuAccess output, unsigned m, unsigned n, unsigned k, unsigned splits,
                        GemmGeometry tile, double delay, GpuCacheStats& stats, bool track_partitions,
                        bool cold_weight_waves, bool overlap_split_epilogue) {
    require(tile.tm && tile.tm <= 1024 && tile.tn && tile.tn <= 1024 && tile.tk && tile.tk <= k &&
            tile.ctas && tile.ctas <= 1024 && tile.k_panels && tile.k_panels <= 64 &&
            tile.gx == ceil_div(n, tile.tn) && tile.gy == ceil_div(m, tile.tm) && tile.m_group <= 1024,
            "Invalid GEMM tile geometry");
    const auto ctas = tile.gx*tile.gy;
    const auto depth = tile.tk*tile.k_panels;
    const auto split_depth = ceil_div(ceil_div(k, tile.tk), splits)*tile.tk;
    struct Panel { unsigned first, width, split; bool last; };
    std::vector<Panel> ranges;
    for (unsigned begin = 0; begin < k; begin += split_depth) {
        const auto end = std::min(k, begin + split_depth);
        for (unsigned col = begin; col < end; col += depth)
            ranges.push_back({col, std::min(depth, end-col), begin/split_depth, col+depth >= end});
    }
    const unsigned panels = ranges.size();
    const auto groups = ceil_div(ctas, tile.ctas)*panels;
    std::vector<unsigned> order;
    order.reserve(ctas);
    if (tile.m_group) {
        for (unsigned first_y = 0; first_y < tile.gy; first_y += tile.m_group)
            for (unsigned x = 0; x < tile.gx; ++x)
                for (unsigned y = first_y; y < std::min(first_y + tile.m_group, tile.gy); ++y)
                    order.push_back(y*tile.gx+x);
    } else {
        for (unsigned rank = 0; rank < ctas; ++rank) order.push_back(rank);
    }
    const auto partitions = track_partitions && cache.requester_partition(1) == 1 ? 2u : 1u;
    std::vector<unsigned> requester_by_cta(ctas);
    if (partitions == 2)
        for (unsigned rank = 0; rank < ctas; ++rank)
            requester_by_cta[order[rank]] = cache.requester_partition(rank % tile.ctas);
    // Order positions choose the concurrent CTA cohort. Within that cohort,
    // traverse the logical rows to combine identical operands and adjacent outputs.
    for (unsigned first = 0; first < ctas; first += tile.ctas)
        std::sort(order.begin() + first, order.begin() + std::min(first + tile.ctas, ctas));
    const auto tiles_in_wave = [&](unsigned group) {
        const auto first = group/panels*tile.ctas;
        return std::pair{first, std::min(first + tile.ctas, ctas)};
    };
    // Identical reads issued together share a lookup and charge L2 for all consumers.
    const auto read_group = [&](unsigned group, unsigned& pending, int only_partition = -1,
                                const gpu_replay::Supply::Event& ready = {}) {
            const auto [first, last] = tiles_in_wave(group);
            const auto& panel = ranges[group%panels];
            const auto col = panel.first;
            const auto width = panel.width;
            using Uses = std::array<unsigned, 2>;
            std::vector<Uses> weight_uses(tile.gx);
            const auto read = [&](GpuAccess range, bool is_weight, const Uses& copies) {
                for (unsigned p = 0; p < partitions; ++p)
                    if (copies[p] && (only_partition < 0 || p == static_cast<unsigned>(only_partition)))
                        group_read(cache, range, is_weight, stats, pending, copies[p], ready,
                                   partitions == 2 ? static_cast<int>(p) : -1);
            };
            for (auto i = first; i < last;) {
                const auto y = order[i]/tile.gx;
                Uses input_uses{};
                do {
                    const auto cta = order[i++];
                    const auto requester = requester_by_cta[cta];
                    ++input_uses[requester];
                    ++weight_uses[cta%tile.gx][requester];
                } while (i < last && order[i]/tile.gx == y);
                const auto row = y*tile.tm;
                read(matrix_region(input, row, std::min(m-row, tile.tm), col, width, k), false, input_uses);
            }
            if (cold_weight_waves && weight.route == Route::hbm && weight.bytes() > cache.capacity_bytes()) {
                // Keep each resident wave's unique weight stripes. The compressed
                // path assumes large B tensors are cold between waves and avoids
                // constructing their individual tag and fill events.
                for (unsigned x = 0; x < tile.gx;) {
                    const auto used = [&](unsigned tile_x) {
                        return weight_uses[tile_x][0] || weight_uses[tile_x][1];
                    };
                    const auto first = x++;
                    if (!used(first)) continue;
                    while (x < tile.gx && used(x)) ++x;
                    const auto row = first*tile.tn;
                    auto stripe = matrix_region(weight, row, std::min(n-row, (x-first)*tile.tn), col, width, k);
                    stripe.cache = CachePolicy::bypass;
                    stream_group_read(cache, stripe, true, stats, pending);
                }
            } else {
                for (unsigned x = 0; x < tile.gx; ++x) {
                    const auto row = x*tile.tn;
                    read(matrix_region(weight, row, std::min(n-row, tile.tn), col, width, k), true, weight_uses[x]);
                }
            }
    };
    const auto write_group = [&](unsigned group, unsigned& pending) {
            const auto& panel = ranges[group%panels];
            if (!panel.last) return;
            if (panel.split) supply.run_until([&] { return pending == 0; });
            const auto [first, last] = tiles_in_wave(group);
            for (auto i = first; i < last;) {
                const auto y = order[i]/tile.gx;
                auto end = i+1;
                while (end < last && order[end]/tile.gx == y && order[end] == order[end-1]+1) ++end;
                const auto row = y*tile.tm;
                const auto col = order[i]%tile.gx*tile.tn;
                const auto width = std::min(n-col, (end-i)*tile.tn);
                const auto tile_output = matrix_region(output, row, std::min(m-row, tile.tm), col, width, n);
                if (panel.split && overlap_split_epilogue) {
                    // This stripe has its own output accumulator. Once the previous
                    // split is visible, unrelated stripes can read it independently.
                    ++pending;
                    cache.read(tile_output, false, stats, [&, tile_output](double) {
                        group_write(supply, cache, tile_output, pending);
                        --pending;
                    });
                } else {
                    if (panel.split) {
                        unsigned accumulator = 0;
                        group_read(cache, tile_output, false, stats, accumulator);
                        supply.run_until([&] { return accumulator == 0; });
                    }
                    group_write(supply, cache, tile_output, pending);
                }
                i = end;
            }
    };
    const auto compute = divided_compute(delay, groups);
    if (tile.wave_partitions && partitions == 2) {
        require(splits == 1, "Partition OProj scheduling requires a non-Split-K launch");
        for (unsigned start = 0; start < groups; start += panels) {
            struct Cohort {
                unsigned issued = 0, computed = 0;
                bool busy = false;
                std::vector<unsigned> pending;
            };
            std::array<Cohort, 2> wave;
            const auto [first, last] = tiles_in_wave(start);
            for (unsigned i = first; i < last; ++i)
                wave[requester_by_cta[order[i]]].pending.resize(panels);

            std::function<void(unsigned)> try_compute;
            const auto issue = [&](unsigned p) {
                auto& active = wave[p];
                const auto panel = active.issued++;
                read_group(start+panel, active.pending[panel], p, [&, p](double) { try_compute(p); });
            };
            try_compute = [&](unsigned p) {
                auto& active = wave[p];
                const auto panel = active.computed;
                if (active.busy || panel == active.issued || active.pending[panel]) return;
                active.busy = true;
                if (active.issued < panels) issue(p);
                supply.schedule(supply.now() + static_cast<double>(compute(start+panel)) / fs_per_ns, [&, p](double) {
                    auto& finished = wave[p];
                    finished.busy = false;
                    ++finished.computed;
                    try_compute(p);
                });
            };
            for (unsigned i = 0; i < std::min(panels, tile.wave_depth); ++i)
                for (unsigned p = 0; p < wave.size(); ++p)
                    if (!wave[p].pending.empty()) issue(p);
            supply.run_until([&] {
                return std::all_of(wave.begin(), wave.end(), [](const Cohort& active) {
                    return active.computed == active.pending.size();
                });
            });
            unsigned writing = 0;
            write_group(start+panels-1, writing);
            supply.run_until([&] { return writing == 0; });
        }
    } else if (tile.wave_depth) {
        require(splits == 1, "Resident OProj waves require a non-Split-K launch");
        // The next cohort cannot issue its operand loads before the resident
        // cohort retires. The current cohort's K stages may overlap.
        for (unsigned start = 0; start < groups; start += panels) {
            run_groups(supply, panels, [&](unsigned i) { return compute(start+i); },
                [&](unsigned i, unsigned& pending) { read_group(start+i, pending); },
                [&](unsigned i, unsigned& pending) { write_group(start+i, pending); }, tile.wave_depth);
        }
    } else {
        run_groups(supply, groups, compute,
            [&](unsigned i, unsigned& pending) { read_group(i, pending); }, write_group);
    }
    return groups;
}

void run_bound_node(GpuReplaySupply& supply, Cache& cache, const Objects& objects, const ForwardBuffers& b,
                    const std::string& role, int layer, const Layout& shape, unsigned past, bool decode,
                    unsigned groups, double delay, Address read, Address write, Address accum,
                    const std::vector<unsigned>& tokens, GpuCacheStats& stats, bool decode_stream,
                    bool activation_stream, ChainReplay replay, bool rope_fp32_table, bool elementwise_operands) {
    const bool chain = replay != ChainReplay::legacy;
    const auto hidden = shape.m*q_vector_bytes;
    const auto a = supply.address_of({0, Tensor::a, 0, 0, 0, 0});
    const auto weight = [&](int index, const std::string& name) { return find_object(objects, index, name).access; };
    const auto h = [&](Address address) { return local_view(address, hidden); };
    std::vector<GpuAccess> inputs, outputs;
    std::optional<GpuAccess> shared_weight;
    if (role == "embedding") {
        auto table = weight(-1, role);
        groups = std::min(groups, shape.m);
        std::vector<unsigned> index_reads(elementwise_operands ? groups : 0);
        const auto read_rows = [&](unsigned g, unsigned& pending) {
            const auto first = group_boundary(shape.m, g, groups);
            const auto last = group_boundary(shape.m, g+1, groups);
            auto row = table;
            row.span_bytes = q_vector_bytes;
            for (auto token = first; token < last; ++token) {
                row.address = table.address + tokens.at(token)*q_vector_bytes;
                group_read(cache, row, true, stats, pending);
            }
        };
        run_groups(supply, groups, divided_compute(delay, groups),
            [&](unsigned g, unsigned& pending) {
                const auto indices = group_slice(local_view(b.indices, shape.m*8), g, groups);
                if (elementwise_operands) {
                    ++pending;
                    group_read(cache, indices, false, stats, index_reads[g], 1, [&, g](double) {
                        read_rows(g, pending);
                        --pending;
                    });
                    return;
                }
                group_read(cache, indices, false, stats, pending);
                if (replay == ChainReplay::geometry) supply.run_until([&] { return pending == 0; });
                read_rows(g, pending);
            }, [&](unsigned g, unsigned& pending) {
                group_write(supply, cache, group_slice(h(b.hidden), g, groups), pending);
            }, chain ? stream_read_depth : 1);
        return;
    }
    if (role == "norm1") {
        inputs = {h(layer == 0 ? b.hidden : b.down_output())};
        outputs = {h(a)};
        if (layer != 0) {
            const auto residual = h(b.norm_in_place ? b.hidden : b.residual);
            inputs.push_back(residual);
            outputs.push_back(residual);
        }
        shared_weight = weight(layer, role);
    } else if (role == "norm2" || role == "final_norm") {
        const auto residual = h(b.norm_in_place ? b.hidden : b.residual);
        const bool post_attention = role == "norm2";
        inputs = {h(post_attention ? b.projection : b.down_output()), post_attention && layer == 0 ? h(b.hidden) : residual};
        outputs = {h(post_attention ? b.gate_input() : b.final_normalized()), residual};
        shared_weight = weight(layer, role);
    } else if (role == "qknorm" || role == "rope") {
        inputs = {qkv_columns(supply, shape, 0, q_vector_bytes),
                  qkv_columns(supply, shape, q_vector_bytes, kv_vector_bytes)};
        outputs = inputs;
        groups = std::min(groups, shape.m);
        if (role == "qknorm") {
            shared_weight = weight(layer, role);
        } else {
            auto table = weight(-1, "rope");
            const Address row_bytes = 128 * (rope_fp32_table ? sizeof(float) : element_bytes);
            require((past + shape.m) * row_bytes <= table.span_bytes, "RoPE positions exceed the rotary table");
            table.address += past * row_bytes;
            table.span_bytes = shape.m * row_bytes;
            inputs.push_back(table);
            inputs.push_back(local_view(b.positions, shape.m*8));
        }
    } else if (role == "oproj" || role == "gate_up" || role == "down" || role == "logits") {
        const auto input = role == "oproj" ? h(b.attention) : role == "gate_up" ? h(b.gate_input()) :
            role == "down" ? local_view(b.activated, shape.m*ffn_vector_bytes) :
            local_view(decode ? b.final_normalized() : b.attention, q_vector_bytes);
        const auto output_base = role == "oproj" ? b.projection : role == "gate_up" ? b.gate :
                                 role == "down" ? b.down_output() : b.raw_logits;
        const auto output_bytes = role == "oproj" || role == "down" ? hidden :
                                  role == "gate_up" ? shape.m*2*ffn_vector_bytes : vocabulary*element_bytes;
        require(output_bytes && accum % output_bytes == 0, "Invalid serial Split-K accumulator size");
        const auto serial_splits = 1 + accum/output_bytes;
        const auto output = local_view(write > output_bytes*serial_splits ? b.metadata : output_base,
                                       write > output_bytes*serial_splits ? write : output_bytes);
        run_bound_gemm(supply, cache, input, weight(layer, role), output, serial_splits, groups, delay, stats,
                       (decode && decode_stream && role != "logits") || (chain && role == "logits"));
        return;
    } else if (role == "activation") {
        inputs = {local_view(b.gate, shape.m*2*ffn_vector_bytes)};
        outputs = {local_view(b.activated, shape.m*ffn_vector_bytes)};
    } else if (role == "decode_attention_reduce") {
        inputs = {local_view(b.partial, read)};
        outputs = {h(b.attention)};
    } else if (role == "logit_gather") {
        inputs = {local_view(b.final_normalized() + (shape.m-1)*q_vector_bytes, q_vector_bytes),
                  local_view(b.metadata + 32, 8)};
        outputs = {local_view(b.attention, q_vector_bytes)};
    } else if (role == "logit_meta") {
        inputs = {{Route::hbm, b.metadata, read, 1, 0, CachePolicy::bypass}};
        outputs = {local_view(b.metadata + 8, write)};
    } else if (role == "logit_scan_init") {
        outputs = {local_view(b.scan_status ? b.scan_status : b.metadata + 16, write)};
    } else if (role == "logit_scan") {
        inputs = {local_view(b.metadata + 8, read)};
        if (!b.scan_status) inputs.push_back(local_view(b.metadata + 16, 8));
        outputs = {local_view(b.metadata + 24, write)};
    } else if (role == "logit_select_index") {
        inputs = {local_view(b.metadata + 24, read)};
        outputs = {local_view(b.metadata + 32, write)};
    } else if (role == "logit_cast" || role == "logit_softcap") {
        inputs = {local_view(role == "logit_cast" ? b.raw_logits : b.logits, read)};
        outputs = {local_view(b.logits, write)};
    } else if (role.rfind("splitk_reduce:", 0) == 0) {
        const auto gemm = role.substr(14);
        const auto output_base = gemm == "oproj" ? b.projection : gemm == "gate_up" ? b.gate : b.down_output();
        inputs = {local_view(b.metadata, read)};
        outputs = {local_view(output_base, write)};
    } else {
        require(role.rfind("infrastructure_", 0) == 0 || role.rfind("splitk_init:", 0) == 0,
                "Unsupported address-level forward node");
        inputs = {{Route::hbm, b.metadata, read, 1, 0, CachePolicy::bypass}};
        outputs = {local_view(b.metadata, write)};
    }
    const bool activation = activation_stream && !decode && role == "activation";
    // Independent tiles can overlap their reads with an earlier tile's ALU
    // and stores. The reduction/scan dependency inside each tile is retained.
    const bool stream = activation || (chain && (role == "norm1" || role == "norm2" || role == "final_norm" ||
        role == "qknorm" || role == "rope" || role == "logit_cast" || role == "logit_softcap" ||
        role == "decode_attention_reduce" || role.rfind("splitk_reduce:", 0) == 0));
    if (stream) groups = std::max(groups, static_cast<unsigned>((read + stream_window-1)/stream_window));
    const bool dependent_index = (replay == ChainReplay::geometry && role == "rope") ||
        ((replay == ChainReplay::geometry || elementwise_operands) && role == "logit_gather");
    run_tensor_groups(supply, cache, inputs, outputs, shared_weight, groups, delay, stats, stream, dependent_index);
}

attention_trace::LocalL1 a100_attention_local_l1(double sm_mhz) {
    // Captures report a 164 KiB carveout from the unified 192 KiB pool.
    // 34 cycles is the existing SM80 replay hit-latency assumption.
    return {28ULL << 10, 34000.0 / sm_mhz};
}

int model(char** argv, bool grouped_hbm, bool calibrated_attention = false, bool advanced = false,
          bool local_l1 = false, bool attention_trace_fallback = false, bool decode_stream = false,
          bool activation_stream = false, bool metadata_replay = false) {
    const auto mode = std::string_view(argv[1]);
    const bool attention_trace_mode = mode == "model-hybrid-service-attention-trace";
    const bool attention_resident = attention_trace_mode || mode == "model-hybrid-service-resident-cta";
    const bool demand = mode == "model-hybrid-service-demand" || attention_resident;
    bool compact_local_l2 = mode == "model-hybrid-service-compact-l2";
    const bool service = mode == "model-hybrid-service" || compact_local_l2 || demand;
    const auto chain_replay = service ? chain_replay_mode() : ChainReplay::legacy;
    const auto chain_roles = chain_replay == ChainReplay::legacy ? std::set<std::string>{} : chain_replay_roles();
    const bool write_through = std::getenv("V3_GPU_L2_WRITE_THROUGH");
    const bool force_write_back = std::getenv("V3_GPU_L2_WRITE_BACK");
    require(!force_write_back || (demand && !write_through), "GPU L2 writeback requires demand replay and no write-through override");
    const bool l2_write_back = demand && !write_through;
    const bool hbm_sector_fill = std::getenv("V3_HBM_SECTOR_FILL");
    const bool qk_grid_stride = std::getenv("V3_QK_GRID_STRIDE");
    const bool rope_fp32_table = std::getenv("V3_ROPE_FP32_TABLE");
    const bool elementwise_operands = std::getenv("V3_ELEMENTWISE_OPERANDS");
    const bool kv_index_replay = std::getenv("V3_KV_INDEX_REPLAY");
    const bool input_copy_replay = std::getenv("V3_INPUT_COPY_REPLAY");
    const bool scalar_scan = std::getenv("V3_SCALAR_SCAN");
    const bool cold_weight_waves = service && !l2_write_back && !std::getenv("V3_FFN_WEIGHT_TAGS") &&
                                   std::getenv("V3_CHAIN_WAVE_WEIGHTS");
    const bool prefill_qkv_all = service && std::getenv("V3_PREFILL_QKV_ALL");
    bool prefetch_enabled = mode == "model-hybrid-read-prefetch";
    const bool dispatch = service || prefetch_enabled || mode == "model-hybrid-read-dispatch";
    const auto route = parse_route(argv[2]);
    const auto credits = static_cast<unsigned>(std::stoul(argv[3]));
    const Address replicas = std::stoull(argv[4]) * page_bytes;
    const auto ceiling = read_layout();
    const auto hardware = read_hardware();
    unsigned layers, kv_capacity, placement_count;
    Address hbm_capacity, lhb_pages, local_weights, workspace;
    require(bool(std::cin >> layers >> kv_capacity >> placement_count >> hbm_capacity >> lhb_pages >>
                 local_weights >> workspace) && layers == 36 && kv_capacity >= ceiling.m && credits && replicas &&
            lhb_pages && local_weights && workspace, "Invalid Qwen3 model memory configuration");
    std::vector<bool> placed(layers);
    std::vector<Route> layer_routes(layers, Route::hbm);
    for (unsigned i = 0; i < placement_count; ++i) {
        unsigned index;
        require(bool(std::cin >> index) && index < layers && !placed[index], "Invalid QKV placement");
        placed[index] = true;
        layer_routes[index] = route;
    }

    const auto weights = ceiling.b_bytes() * layers;
    const auto scratch_end = weights + ceiling.a_bytes() + ceiling.c_bytes();
    const auto layer_bytes = 2 * (static_cast<Address>(kv_capacity) + ceiling.m) * kv_vector_bytes;
    const auto kv_end = scratch_end + layers*layer_bytes;
    const auto local_weights_end = kv_end + local_weights;
    auto config = memory_config(hardware, local_weights_end, replicas, credits);
    config.separate_hbm_gpu_return = !demand || std::getenv("V3_LEGACY_HBM_GPU_RETURN") ||
                                      std::getenv("V3_DECODE_HBM_RETURN_PROFILE");
    if (const char* channels = std::getenv("V3_HBM_CHANNEL_GROUPS")) {
        std::istringstream input(channels);
        HbmChannelConfig groups{};
        double read_to_write, write_to_read;
        require(bool(input >> groups.groups >> groups.stripe_bytes >> read_to_write >> write_to_read),
                "Expected HBM channel groups, stripe bytes, read-to-write ns and write-to-read ns");
        input >> std::ws;
        require(input.eof(), "Unexpected HBM channel group fields");
        groups.read_to_write = GpuReplaySupply::ticks(read_to_write);
        groups.write_to_read = GpuReplaySupply::ticks(write_to_read);
        config.hbm_channels = groups;
    }
    if (const char* topology = std::getenv("V3_HBM_TOPOLOGY")) {
        std::ifstream input(topology);
        HbmTopologyConfig controller{};
        double cmd, read_to_write, write_to_read;
        require(bool(input >> controller.channels >> controller.stripe_bytes >> controller.read_queue_bursts >>
                     controller.write_queue_bursts >> controller.read_batch_bursts >> cmd >> read_to_write >>
                     write_to_read), "Expected HBM topology header followed by optional address windows");
        controller.command_interval = GpuReplaySupply::ticks(cmd);
        controller.read_to_write = GpuReplaySupply::ticks(read_to_write);
        controller.write_to_read = GpuReplaySupply::ticks(write_to_read);
        while (input >> std::ws && !input.eof()) {
            if (input.peek() >= 'a' && input.peek() <= 'z') {
                std::string option;
                input >> option;
                if (option == "page-interleave" && !controller.page_interleave) controller.page_interleave = true;
                else if (option == "completion-credits" && !controller.credit_until_completion)
                    controller.credit_until_completion = true;
                else if (option == "effective-read-service" && !controller.effective_read_service)
                    controller.effective_read_service = true;
                else if (option == "write-data-completion" && !controller.write_data_completion)
                    controller.write_data_completion = true;
                else if (option == "device-data-completion" && !controller.device_data_completion)
                    controller.device_data_completion = true;
                else if (option == "bank-row-lookahead" && !controller.bank_row_lookahead)
                    controller.bank_row_lookahead = true;
                else if (option == "bank-group-interleave" && !controller.bank_group_interleave)
                    controller.bank_group_interleave = true;
                else if (option == "column-command-turnaround" && !controller.column_command_turnaround)
                    controller.column_command_turnaround = true;
                else if (option == "data-bus-gbps" && !controller.data_bus_gbps) {
                    double rate;
                    require(bool(input >> rate) && std::isfinite(rate) && rate > 0,
                            "Expected positive total HBM data-bus GB/s");
                    controller.data_bus_gbps = rate;
                } else if (option == "data-pin-gbps" && !controller.data_pin_gbps) {
                    double rate;
                    require(bool(input >> rate) && std::isfinite(rate) && rate > 0,
                            "Expected positive HBM data rate per pin in Gb/s");
                    controller.data_pin_gbps = rate;
                } else if (option == "column-data-latency" && !controller.column_timing) {
                    double read_latency, write_latency;
                    require(bool(input >> read_latency >> write_latency), "Expected HBM read and write column-to-data ns");
                    controller.column_timing = HbmColumnTiming{GpuReplaySupply::ticks(read_latency),
                                                               GpuReplaySupply::ticks(write_latency)};
                } else if (option == "refresh-window" && !controller.refresh_window) {
                    double interval, unavailable;
                    require(bool(input >> interval >> unavailable), "Expected HBM refresh interval and unavailable time in ns");
                    controller.refresh_window = HbmRefreshWindow{GpuReplaySupply::ticks(interval),
                                                                 GpuReplaySupply::ticks(unavailable)};
                } else if (option == "bank-row-timing" && !controller.bank_timing) {
                    HbmBankTiming bank{};
                    require(bool(input >> bank.banks >> bank.row_bytes), "Expected HBM banks and row bytes per pseudo-channel");
                    for (auto* time : {&bank.rcd, &bank.rp, &bank.ras, &bank.rtp, &bank.wr, &bank.rrd_short,
                                       &bank.rrd_long, &bank.faw, &bank.ccd_short, &bank.ccd_long}) {
                        double ns;
                        require(bool(input >> ns), "Expected ten HBM bank timing fields in ns");
                        *time = GpuReplaySupply::ticks(ns);
                    }
                    controller.bank_timing = bank;
                } else require(false, "Unknown or repeated HBM topology option");
                continue;
            }
            HbmAddressWindow window{};
            require(bool(input >> window.begin >> window.end >> window.first_pseudo_channel >> window.pseudo_channels),
                    "Expected begin, end, first pseudo-channel and pseudo-channel count for HBM window");
            controller.windows.push_back(window);
        }
        config.hbm_topology = std::move(controller);
    }
    const bool address_dependent_hbm = config.hbm_channels || config.hbm_topology;
    std::vector<bool> address_qkv(layers);
    bool host_events = false;
    PrefetchConfig prefetch_config;
    if (advanced) {
        unsigned count;
        std::set<std::string> names;
        require(bool(std::cin >> count) && count <= 5, "Invalid read port count");
        for (unsigned i = 0; i < count; ++i) {
            std::string name;
            PortTiming timing;
            require(bool(std::cin >> name >> timing.bytes_per_ns >> timing.propagation >> timing.max_in_flight)
                    && names.insert(name).second, "Invalid read port");
            if (name == "hbm") config.hbm = timing;
            else if (name == "lhb") config.sram = timing;
            else if (name == "rx") config.rx = timing;
            else if (name == "hbf_return") config.hbf_return = timing;
            else if (name == "gpu_return") config.gpu_return = timing;
            else require(false, "Unknown read port");
        }
        bool override_routes;
        require(bool(std::cin >> override_routes >> count) && count <= layers &&
                (override_routes || count == 0), "Invalid per-layer route count");
        if (override_routes) std::fill(layer_routes.begin(), layer_routes.end(), Route::hbm);
        std::fill(placed.begin(), placed.end(), false);
        for (unsigned i = 0; i < count; ++i) {
            unsigned index;
            std::string name;
            require(bool(std::cin >> index >> name) && index < layers && !placed[index],
                    "Invalid per-layer route");
            placed[index] = true;
            layer_routes[index] = parse_route(name);
        }
        require(bool(std::cin >> count) && count <= layers, "Invalid QKV address replay count");
        for (unsigned i = 0; i < count; ++i) {
            unsigned index;
            require(bool(std::cin >> index) && index < layers && !address_qkv[index],
                    "Invalid QKV address replay layer");
            address_qkv[index] = true;
        }
        require(bool(std::cin >> host_events), "Invalid host event mode");
    }
    if (service) require(bool(std::cin >> calibrated_attention >> prefetch_enabled), "Invalid service features");
    require(!address_dependent_hbm || !calibrated_attention,
            "Byte-only calibrated Attention cannot be routed by HBM address");
    if (demand) require(bool(std::cin >> compact_local_l2), "Invalid compact local L2 flag");
    if (prefetch_enabled) {
        require(bool(std::cin >> prefetch_config.lookahead_layers >> prefetch_config.pages_per_layer >>
                     prefetch_config.in_flight_pages) &&
                prefetch_config.lookahead_layers > 0 && prefetch_config.lookahead_layers < layers &&
                prefetch_config.pages_per_layer > 0 && prefetch_config.pages_per_layer <= ceiling.b_bytes()/page_bytes &&
                prefetch_config.in_flight_pages > 0 && prefetch_config.in_flight_pages <= prefetch_config.pages_per_layer,
                "Invalid QKV prefetch budget");
    }
    const Address remote_count = std::count_if(layer_routes.begin(), layer_routes.end(),
                                              [](Route r) { return r != Route::hbm; });
    auto remote_bytes = remote_count * ceiling.b_bytes();
    bool staged = std::find(layer_routes.begin(), layer_routes.end(), Route::staged) != layer_routes.end();
    Objects objects;
    Address remote_reserved = remote_bytes, local_prefix = 0, remote_prefix = 0;
    unsigned max_attention_splits = 1;
    if (service) {
        unsigned count;
        require(bool(std::cin >> max_attention_splits >> count) && max_attention_splits &&
                max_attention_splits <= 40960/32 && count, "Invalid attention limit or immutable object registry");
        Address offset = 0, next_hbf = weights;
        for (unsigned i = 0; i < count; ++i) {
            std::string name, path;
            Address base, size;
            unsigned prefix_tokens;
            require(bool(std::cin >> name >> base >> size >> path >> prefix_tokens) &&
                    size && base == offset && base < local_weights && size <= local_weights-base &&
                    (name.rfind("prefix.", 0) == 0) == bool(prefix_tokens) &&
                    (!prefix_tokens || (prefix_tokens < 40960 && size == layers*2*prefix_tokens*kv_vector_bytes)),
                    "Invalid immutable object allocation");
            const auto object_route = parse_route(path);
            const auto reserved = page_aligned(size);
            const auto address = object_route == Route::hbm ? kv_end+base : next_hbf;
            require(objects.emplace(name, ImmutableObject{{object_route, address, size}, prefix_tokens}).second,
                    "Duplicate immutable object");
            if (object_route != Route::hbm) {
                next_hbf += reserved;
                remote_reserved += reserved;
                (prefix_tokens ? remote_prefix : remote_bytes) += size;
                staged |= object_route == Route::staged;
            } else if (prefix_tokens) {
                local_prefix += size;
            }
            offset += reserved;
        }
        require(offset == local_weights, "Immutable object registry does not cover the allocation");
    }
    std::set<unsigned> trace_layers;
    std::map<std::pair<unsigned, unsigned>, attention_trace::Program> trace_programs;
    if (attention_trace_mode) {
        unsigned selected, files;
        require(bool(std::cin >> selected >> files) && selected && selected <= layers && files,
                "Invalid Attention template configuration");
        for (unsigned i = 0; i < selected; ++i) {
            unsigned layer;
            require(bool(std::cin >> layer) && layer < layers && trace_layers.insert(layer).second,
                    "Invalid Attention template layer");
        }
        for (unsigned i = 0; i < files; ++i) {
            std::string filename;
            require(bool(std::cin >> std::quoted(filename)), "Missing Attention template file");
            std::ifstream file(filename, std::ios::binary);
            require(bool(file), "Could not open Attention template file");
            auto program = attention_trace::read(file);
            const auto shape = std::make_pair(program.tokens, program.past);
            require(trace_programs.emplace(shape, std::move(program)).second,
                    "Multiple Attention templates share a shape");
        }
    }
    const ForwardBuffers buffers(local_weights_end, ceiling.m, workspace, max_attention_splits,
                                 service && std::getenv("V3_NORM_IN_PLACE"), service && input_copy_replay,
                                 service && scalar_scan);
    const auto trace_stack_base = buffers.end + 2*page_bytes + page_aligned(static_cast<Address>(kv_capacity)*8);
    const auto decode_indices = attention_trace_mode ? trace_stack_base + hardware.sms*attention_trace::stack_slot_bytes
                              : service ? buffers.end : page_aligned(local_weights_end + workspace);
    constexpr auto index_bytes = 40960ULL * sizeof(std::int64_t);
    const auto slot_table = decode_indices + (decode_stream || metadata_replay ? page_aligned(index_bytes) : 0);
    const auto local_end = slot_table + (metadata_replay ? page_aligned(40960ULL * sizeof(std::int32_t)) : 0);
    config.hbm_local_bytes = local_end;
    const auto resident = local_end - remote_reserved;
    require(resident <= hbm_capacity, "HBM cannot hold the local weights, KV pool and workspace");
    const auto staged_capacity = std::min(replicas, (hbm_capacity - resident)/page_bytes*page_bytes);
    require(!staged || staged_capacity, "HBM has no full page available for staged replicas");
    config.hbm_capacity = hbm_capacity;
    config.hbm_local_reserved = resident;
    config.max_replica_bytes = staged_capacity;
    config.lhb_capacity = lhb_pages*page_bytes;
    config.sram_capacity = config.lhb_capacity + config.rx_capacity;
    std::unique_ptr<SystemCDevice> device;
    if (remote_reserved) device = std::make_unique<SystemCDevice>();
    std::unordered_map<std::string, double> decode_return_rates;
    if (const char* profile = std::getenv("V3_DECODE_HBM_RETURN_PROFILE")) {
        require(!(config.hbm_topology && config.hbm_topology->effective_read_service),
                "Effective HBM read service and per-kernel return profiles are mutually exclusive");
        require(service && !device && config.gpu_return.max_in_flight,
                "Decode HBM return profile needs local service with tracked in-flight returns");
        std::ifstream input(profile);
        std::string role;
        double rate;
        while (input >> role) {
            require(bool(input >> rate) && (role == "gate_up" || role == "oproj" || role == "down") &&
                    std::isfinite(rate) && rate > 0 && rate <= config.hbm.bytes_per_ns &&
                    decode_return_rates.emplace(role, rate).second, "Invalid Decode HBM return profile");
        }
        require(input.eof() && !decode_return_rates.empty(), "Missing Decode HBM return profile");
    }
    unsigned iteration = 0;
    std::ofstream page_trace;
    std::ofstream prefetch_trace;
    std::ofstream receiver_trace;
    std::unordered_set<std::uint64_t> receiver_reads;
    if (prefetch_enabled) {
        prefetch_trace.open(std::string(argv[5]) + "/prefetch_events.csv");
        require(bool(prefetch_trace), "Could not open prefetch trace");
        prefetch_trace << "step,event,route,page,bytes,time_fs\n";
    }
    GpuReplaySupply::Observer observe;
    if (grouped_hbm && device) {
        page_trace.open(std::string(argv[5]) + "/sdk_pages.csv");
        require(bool(page_trace), "Could not open SDK page trace");
        page_trace << "step,event,request_id,page,bytes,time_fs\n";
        if (std::getenv("V3_HBF_RECEIVER_TRACE")) {
            receiver_trace.open(std::string(argv[5]) + "/hbf_receiver.csv");
            require(bool(receiver_trace), "Could not open HBF receiver trace");
            receiver_trace << "step,event,route,time_fs,source_page,target_page,generation,address,bytes,request_id\n";
        }
        observe = [&](const TraceEvent& event) {
            const std::string_view kind(event.event);
            if (kind == "sdk_accept" || kind == "sdk_complete" || kind == "sdk_failure") {
                page_trace << iteration << ',' << kind << ',' << event.request_id << ','
                           << event.address << ',' << event.bytes << ',' << event.time << '\n';
            }
            if (prefetch_enabled && kind.substr(0, 9) == "prefetch_") {
                prefetch_trace << iteration << ',' << kind << ','
                               << (event.route == Route::staged ? "staged" : "direct") << ','
                               << event.address << ',' << event.bytes << ',' << event.time << '\n';
            }
            if (receiver_trace.is_open() && event.route != Route::hbm &&
                (kind == "sdk_accept" || kind == "sdk_complete" || kind == "hbf_return_start" || kind == "hbf_return_end" ||
                 kind == "rx_filled" || kind == "hbm_replica_write_submit" || kind == "hbm_replica_ready" ||
                 kind == "lhb_page_ready" || kind == "gpu_data_ready")) {
                if (kind == "gpu_data_ready" && event.replica &&
                    !receiver_reads.insert(event.replica->generation).second) return;
                receiver_trace << iteration << ',' << kind << ','
                               << (event.route == Route::staged ? "staged" : "direct") << ',' << event.time << ',';
                if (event.replica)
                    receiver_trace << event.replica->source_page << ',' << event.replica->target_page << ','
                                   << event.replica->generation;
                else receiver_trace << event.address << ",,";
                receiver_trace << ',' << event.address << ',' << event.bytes << ',';
                if (kind == "sdk_accept" || kind == "sdk_complete") receiver_trace << event.request_id;
                receiver_trace << '\n';
            }
        };
    }
    GpuReplaySupply supply(config, device.get(), device ? route : Route::hbm, ceiling.a_bytes(), weights,
                           std::move(observe),
                           ceiling.c_bytes());
    for (const auto& [name, object] : objects) {
        if (object.access.route != Route::hbm)
            supply.register_source(object.access.address, object.access.span_bytes);
    }
    auto geometry = a100_l2_geometry();
    if (const char* mapping = std::getenv("V3_L2_MAPPING")) {
        const std::string_view mode(mapping);
        if (mode == "page2") geometry.page_placement_seed = 2;
        else if (mode == "accelsim") {
            geometry.accelsim_a100 = true;
            geometry.partition_xor_mask = 0;
        } else throw std::invalid_argument("Invalid experimental GPU L2 mapping");
    }
    const bool no_peer_copy = std::getenv("V3_ATTENTION_NO_PEER_COPY");
    const bool measured_dispatch = std::getenv("V3_ATTENTION_AFFINITY");
    std::vector<unsigned> slot_partitions;
    if (const char* filename = std::getenv("V3_ATTENTION_SLOT_PARTITIONS")) {
        std::ifstream stream(filename);
        unsigned partition;
        while (stream >> partition) {
            require(partition < 2, "Invalid Attention slot partition");
            slot_partitions.push_back(partition);
        }
        require(stream.eof() && !slot_partitions.empty(), "Invalid Attention slot partition file");
    }
    const auto peer_hit_ns = a100_l2_peer_hit_cycles * 1000 / hardware.sm_mhz;
    const auto slice_timing = l2_slices(&geometry);
    Cache cache(a100_l2_bytes, hardware.l2_lookup, hardware.l2_rate, supply, service, false, service,
                geometry, peer_hit_ns, l2_write_back, hbm_sector_fill, slice_timing);
    QkvPrefetch prefetch(supply, prefetch_config, layer_routes, address_qkv, ceiling.b_bytes());
    std::vector<unsigned> slots;
    std::vector<bool> active_slot(kv_capacity);
    std::vector<LayerKv> kv;
    kv.reserve(layers);
    for (unsigned i = 0; i < layers; ++i) {
        kv.emplace_back(supply, cache, slots, scratch_end + i*layer_bytes, kv_capacity, ceiling.m);
    }
    struct RequestState {
        const ImmutableObject* prefix;
        std::vector<unsigned> slots;
    };
    std::unordered_map<std::uint64_t, RequestState> requests;
    const auto release_request = [&](std::uint64_t id) {
        const auto previous = requests.extract(id);
        if (previous.empty()) return;
        for (const auto slot : previous.mapped().slots) {
            active_slot[slot] = false;
            for (auto& entry : kv) entry.release(slot);
        }
    };
    std::ofstream trace(std::string(argv[5]) + "/model_nodes.csv");
    const bool overlap_split_epilogue = std::getenv("V3_OVERLAP_SPLIT_EPILOGUE") != nullptr;
    std::ofstream qkv_panel_trace;
    if (std::getenv("V3_QKV_PANEL_TRACE")) {
        qkv_panel_trace.open(std::string(argv[5]) + "/decode_qkv_layer0_panels.csv");
        require(qkv_panel_trace.is_open(), "Could not open Decode QKV panel trace");
    }
    unsigned decode_loop_ldmatrix = 0, decode_prologue_ldmatrix = 0;
    if (const auto* counts = std::getenv("V3_DECODE_QKV_LDSM_PROFILE")) {
        std::istringstream input(counts);
        std::string extra;
        require(bool(input >> decode_loop_ldmatrix >> decode_prologue_ldmatrix) &&
                decode_loop_ldmatrix && decode_prologue_ldmatrix && !(input >> extra),
                "Invalid Decode QKV loop/prologue instruction profile");
    }
    require(bool(trace), "Could not open model trace");
    trace << "step,phase,layer," << node_header
          << ",aggregate_hbm_read,aggregate_hbm_write,aggregate_weight_read,host_release_ns,host_wait_ns,"
          << "aggregate_k_panels";
    if (calibrated_attention) trace << ",attention_l2_read_bytes";
    if (advanced) trace << ",qkv_address,qkv_logical_read_bytes,qkv_l2_miss_bytes,qkv_l2_merged_bytes,host_sync_wait_ns";
    if (dispatch) trace << ",qkv_explicit_dispatch";
    if (prefetch_enabled) trace << ",prefetch_issued,prefetch_ready,prefetch_hit,prefetch_late";
    if (service) trace << ",pipeline_groups,node_l2_hit_bytes,node_l2_merged_bytes,node_l2_miss_bytes,"
                          "node_l2_remote_hit_sectors";
    if (demand) trace << ",attention_head_mode,attention_heads_per_wave,gate_up_k_panels,gate_up_m_tiles,"
                         "node_l2_request_sectors,node_l2_lookup_miss_sectors,"
                         "node_l2_new_hbm_sectors,node_cache_bypass_bytes";
    if (hbm_sector_fill) trace << ",node_l2_hbm_refill_extra_bytes";
    if (attention_resident) trace << ",attention_resident_ctas,gpu_l2_capacity_bytes";
    if (attention_trace_mode) trace << ",attention_trace_used,attention_trace_l2_stack_sectors,"
        "attention_k_hbm_bytes,attention_v_hbm_bytes,attention_stack_hbm_bytes,attention_other_hbm_bytes,"
        "attention_key_wait_cta_ns,attention_value_wait_cta_ns,attention_post_pv_wait_cta_ns";
    if (local_l1) trace << ",attention_trace_l1_stack_requests,attention_trace_l1_stack_hits";
    if (config.hbm_topology) trace << ",hbm_wire_read_bytes,hbm_wire_write_bytes";
    if (l2_write_back) trace << ",hbm_l2_writeback_submitted_bytes,hbm_l2_writeback_completed_bytes,hbm_l2_writeback_read_deferrals";
    trace << '\n' << std::setprecision(15);
    std::ofstream budget(std::string(argv[5]) + "/memory_budget.json");
    const auto hbm_weight_bytes = weights + local_weights - remote_reserved - local_prefix;
    budget << "{\n  \"hbm_capacity_bytes\": " << hbm_capacity
           << ",\n  \"gpu_l2_capacity_bytes\": " << cache.capacity_bytes()
           << ",\n  \"gpu_l2_model\": \"explicit-tags\""
           << ",\n  \"gpu_l2_partitions\": " << geometry.partitions
           << ",\n  \"gpu_l2_ways\": " << geometry.ways
           << ",\n  \"gpu_l2_partition_xor_mask\": " << geometry.partition_xor_mask
           << ",\n  \"gpu_l2_replication\": \"" << replication_name(geometry.replication) << "\""
           << ",\n  \"gpu_l2_peer_hit_ns\": " << std::setprecision(15) << peer_hit_ns
           << ",\n  \"hbm_resident_bytes\": " << resident
           << ",\n  \"hbm_weight_bytes\": " << hbm_weight_bytes
           << ",\n  \"hbf_weight_bytes\": " << remote_bytes
           << ",\n  \"hbm_prefix_bytes\": " << local_prefix
           << ",\n  \"hbf_prefix_bytes\": " << remote_prefix
           << ",\n  \"online_kv_bytes\": " << 2*kv_vector_bytes*kv_capacity*layers
           << ",\n  \"workspace_bytes\": " << resident - hbm_weight_bytes - local_prefix
                                               - 2*kv_vector_bytes*kv_capacity*layers
           << ",\n  \"staged_capacity_bytes\": " << ((advanced ? staged : route == Route::staged) ? staged_capacity : 0)
           << ",\n  \"lhb_capacity_bytes\": " << config.lhb_capacity << "\n}\n";
    require(bool(budget.flush()), "Could not write model memory budget");
    std::cout << "READY "
              << (attention_trace_mode ? 15 : attention_resident ? 14 : demand ? 10 :
                  service ? 9 : prefetch_enabled ? 6 : dispatch ? 5 :
                  advanced ? 4 : calibrated_attention ? 3 : 2)
              << std::endl;

    std::string command;
    while (std::cin >> command && command != "QUIT") {
        if (service && command == "DROP") {
            std::uint64_t id;
            require(bool(std::cin >> id) && id > 0, "Invalid request release");
            release_request(id);
            std::cout << "DROPPED " << id << std::endl;
            continue;
        }
        Time start;
        unsigned reset, past, nodes;
        std::string phase;
        require(command == "RUN" && bool(std::cin >> start >> reset >> phase >> past >> nodes) &&
                (phase == "prefill" || phase == "decode") && reset < 2 && nodes > 0, "Invalid model step");
        std::uint64_t request = 0;
        std::string prefix_name = "-";
        if (service) require(bool(std::cin >> request >> prefix_name) && request > 0, "Invalid request identity");
        auto shape = read_layout();
        const auto hw = read_hardware();
        if (dispatch) read_dispatch(shape);
        const bool decode = phase == "decode";
        require(shape.n == ceiling.n && shape.k == ceiling.k && shape.m <= ceiling.m &&
                (service || shape.gz == 1) && shape.slots >= 2 && (grouped_hbm || shape.tk == ceiling.tk) &&
                (!decode || shape.m == 1), "Unsupported Qwen3 launch");
        const auto before_step = supply.counters();
        supply.advance_to(start);
        const ImmutableObject* prefix = nullptr;
        if (prefix_name != "-") {
            const auto entry = objects.find("prefix." + prefix_name);
            require(reset && entry != objects.end() && entry->second.prefix_tokens == past, "Invalid prefix binding");
            prefix = &entry->second;
        }
        if (reset) {
            require(!decode && (past == 0 || prefix), "A fresh request needs Prefill and a matching prefix");
            if (service) {
                release_request(request);
                requests.emplace(request, RequestState{prefix, {}});
            } else {
                cache.discard(scratch_end, kv_end);
                slots.clear();
                std::fill(active_slot.begin(), active_slot.end(), false);
                for (auto& entry : kv) entry.reset();
            }
        }
        if (service) {
            const auto active = requests.find(request);
            require(active != requests.end(), "Unknown request history");
            prefix = active->second.prefix;
            slots = active->second.slots;
        }
        const auto local_past = slots.size();
        require(past == local_past + (prefix ? prefix->prefix_tokens : 0) && past < 40960 &&
                shape.m <= 40960-past && shape.m <= kv_capacity-local_past, "Discontinuous request KV context");
        for (unsigned i = 0; i < shape.m; ++i) {
            unsigned slot;
            require(bool(std::cin >> slot) && slot < kv_capacity && !active_slot[slot], "Invalid new KV slot");
            slots.push_back(slot);
            active_slot[slot] = true;
        }
        std::vector<unsigned> token_ids(service ? shape.m : 0);
        for (auto& token : token_ids)
            require(bool(std::cin >> token) && token < vocabulary, "Invalid Qwen3 token id");
        if (service) cache.discard(buffers.indices, buffers.metadata);
        if (decode && decode_stream && !metadata_replay) {
            const Address bytes = slots.size()*sizeof(std::int64_t) +
                (prefix ? prefix->prefix_tokens*sizeof(std::int64_t) : 0);
            // eager backend 在前向元数据初始化时发布本步的 KV 槽位表。
            cache.discard(decode_indices, decode_indices + bytes);
            cache.prime({Route::hbm, decode_indices, bytes});
        }

        const auto start_count = prefetch_enabled ? before_step : supply.counters();
        prefetch.begin_step(shape, hw.sms);
        unsigned projections = 0, stores = 0, attentions = 0;
        std::vector<bool> qkv_seen(layers), stored(layers), attended(layers);
        std::vector<Address> partial_bytes(layers);
        Time previous_release = 0;
        Time previous_submit = 0;
        std::vector<Time> finishes;
        if (host_events) finishes.reserve(nodes);
        for (unsigned i = 0; i < nodes; ++i) {
            int index;
            std::string role;
            Time release;
            double delay;
            Address read, write, weight_offset, weight_read, accumulator_read;
            unsigned panels;
            require(bool(std::cin >> index >> role >> release >> delay >> read >> write >> weight_offset >>
                         weight_read >> panels >> accumulator_read) &&
                    index >= -1 && index < static_cast<int>(layers) && std::isfinite(delay) && delay >= 0 &&
                    read <= workspace && write <= workspace - read && weight_offset <= local_weights &&
                    weight_read <= local_weights - weight_offset && accumulator_read <= read &&
                    release >= previous_release && release < no_deadline - start && panels > 0 &&
                    (panels == 1 || (!decode && (role == "oproj" || role == "gate_up" || role == "down")) ||
                     (grouped_hbm && role == "qkv") ||
                     (service && qk_grid_stride && role == "qknorm") ||
                     (service && elementwise_operands && role == "activation")),
                    "Invalid model graph node");
            Address attention_l2 = 0, attention_read = 0, attention_write = 0;
            const bool use_attention = calibrated_attention && !decode && role == "prefill_attention";
            if (calibrated_attention) {
                require(bool(std::cin >> attention_l2 >> attention_read >> attention_write) &&
                        (use_attention ? attention_l2 > 0 :
                         !(attention_l2 || attention_read || attention_write)),
                        "Invalid Prefill Attention service");
            }
            previous_release = release;
            std::string_view metadata_kernel;
            constexpr std::string_view prefix_role = "infrastructure_kernel:";
            if (role.compare(0, prefix_role.size(), prefix_role) == 0) {
                // Keep role and kernel as separate identities in the node ledger.
                metadata_kernel = std::string_view(role).substr(prefix_role.size());
                const bool scalar_kernel = metadata_kernel == "DeviceScanInitKernel" || metadata_kernel == "DeviceScanKernel" ||
                                           metadata_kernel == "get_num_kv_splits_triton";
                require(metadata_replay || (service && input_copy_replay && metadata_kernel == "_small_copy_kernel") ||
                        (service && scalar_scan && scalar_kernel),
                        "Metadata kernel requires its replay option");
            }
            Time host_sync_wait = 0;
            if (advanced) {
                Time before, after;
                int gate;
                require(bool(std::cin >> before >> gate >> after) && gate >= -1 &&
                        (gate == -1 || static_cast<unsigned>(gate) < i), "Invalid host synchronization event");
                if (host_events) {
                    require(before < no_deadline - start - previous_submit, "Host work overflows model clock");
                    const Time ready = previous_submit + before;
                    if (gate >= 0 && finishes[gate] > ready) host_sync_wait = finishes[gate] - ready;
                    require(after < no_deadline - start - ready - host_sync_wait,
                            "Host release overflows model clock");
                    release = previous_submit = ready + host_sync_wait + after;
                }
            }
            unsigned groups = 1;
            if (service) require(bool(std::cin >> groups) && groups > 0, "Invalid GPU pipeline groups");
            unsigned head_mode = 0, heads_in_wave = 1;
            GemmGeometry gemm;
            unsigned async_gemm_stages = 0, async_gemm_splits = 0;
            bool async_gemm_stream_weights = false;
            if (demand) {
                require(bool(std::cin >> head_mode >> heads_in_wave >> gemm.tm >> gemm.tn >> gemm.tk >> gemm.gx >> gemm.gy >>
                             gemm.ctas >> gemm.k_panels >> gemm.m_group >> gemm.wave_depth >> gemm.wave_partitions) && head_mode <= 2 &&
                        (heads_in_wave == 1 || (head_mode == 2 && (heads_in_wave == 2 || heads_in_wave == 4))) &&
                        (!attention_resident || !head_mode) &&
                        (!head_mode || (!decode && role == "prefill_attention")) &&
                        (!gemm.tm || (!decode && (role == "gate_up" || role == "oproj" || role == "down") &&
                                     (!accumulator_read || role == "down")) ||
                                     (decode && role == "gate_up" && accumulator_read && gemm.wave_depth) ||
                                     (decode && (role == "oproj" || role == "down") && !gemm.k_panels &&
                                      !accumulator_read)) &&
                        (!gemm.wave_depth || ((role == "oproj" || (decode && role == "gate_up")) &&
                                              gemm.k_panels && gemm.wave_depth <= 16)) &&
                        (!gemm.wave_partitions || (gemm.wave_depth && !decode)),
                        "Invalid memory replay node");
                if (gemm.tm && !gemm.k_panels) {
                    require(bool(std::cin >> async_gemm_stages >> async_gemm_splits >> async_gemm_stream_weights) &&
                            async_gemm_stages >= 2 && async_gemm_splits && (!accumulator_read) &&
                            (async_gemm_splits == 1 || role == "down"), "Invalid async GEMM pipeline");
                }
            }
            AttentionCtas attention_ctas;
            bool traced_attention = false;
            Address traced_stack_reads = 0;
            Address traced_stack_l1_requests = 0, traced_stack_l1_hits = 0;
            if (attention_resident) {
                const bool prefill_attention = !decode && role == "prefill_attention";
                double legacy_panel_ns, legacy_v_issue_ns;
                // 保留现有节点协议。块内周期由 worker 的 SM80 SASS 模型换算。
                require(bool(std::cin >> attention_ctas.resident >> legacy_panel_ns >>
                             legacy_v_issue_ns >> attention_ctas.entry_ns) &&
                        (prefill_attention == bool(attention_ctas.resident)) &&
                        std::isfinite(legacy_panel_ns) && legacy_panel_ns >= 0 &&
                        std::isfinite(legacy_v_issue_ns) && legacy_v_issue_ns >= 0 &&
                        legacy_v_issue_ns <= legacy_panel_ns &&
                        std::isfinite(attention_ctas.entry_ns) && attention_ctas.entry_ns >= 0,
                        "Invalid resident CTA Attention node");
            }
            const auto available = supply.now_fs();
            // 后台读在主机等待期间也可以提交，计入随后节点的事件区间。
            const auto before_wait = prefetch_enabled && i == 0 ? start_count : supply.counters();
            const auto wait = start + release > available ? start + release - available : 0;
            if (wait) supply.advance_to(start + release);
            auto* layer_kv = index < 0 ? nullptr : &kv[index];
            if (role == "qkv") {
                require(layer_kv && index == static_cast<int>(projections) && !qkv_seen[index],
                        "QKV projections must follow layer order");
                if (!service) cache.discard(weights, scratch_end);
                supply.select_weight(index*ceiling.b_bytes(), layer_routes[index]);
                qkv_seen[index] = true;
                ++projections;
            } else if (role == "kv_store") {
                require(layer_kv && qkv_seen[index] && !stored[index], "Missing producer for the KV append");
                stored[index] = true;
                ++stores;
            } else if (role == "prefill_attention" || role == "decode_attention_tiles") {
                require(layer_kv && stored[index] && !attended[index], "Attention requires the current KV append");
                attended[index] = true;
                ++attentions;
            }
            if (buffers.norm_in_place && role == "norm1") {
                supply.select_activation(index == 0 ? std::nullopt : std::optional{buffers.down_output()});
            }
            const auto before = prefetch_enabled ? before_wait : supply.counters();
            const auto begin = supply.now();
            prefetch.on_node(index);
            const auto return_rate = decode ? decode_return_rates.find(role) : decode_return_rates.end();
            if (return_rate != decode_return_rates.end()) supply.set_hbm_gpu_return_rate(return_rate->second);
            NodeStats result;
            const bool grouped_qkv = grouped_hbm && role == "qkv";
            const bool replay_qkv = grouped_qkv && (address_qkv[index] || (prefill_qkv_all && !decode));
            const auto node_replay = chain_roles.empty() || chain_roles.count(role) ?
                chain_replay : ChainReplay::legacy;
            CountersGpu qkv_counts{};
            GpuCacheStats node_cache{};
            std::array<GpuCacheStats, attention_trace::objects> by_object{};
            attention_trace::Result attention_timing{};
            if (metadata_kernel == "_small_copy_kernel") {
                require(input_copy_replay && read == (3 * shape.m + 2) * sizeof(std::int64_t) && write == read,
                        "Invalid eager input copy shape");
                run_input_copy(supply, cache, buffers, shape.m, delay, node_cache);
            } else if (metadata_kernel == "create_flashinfer_kv_indices_triton") {
                const auto entries = kv_index_replay && !decode ? past : past + shape.m;
                require(read == entries * sizeof(std::int32_t) &&
                        write == entries * sizeof(std::int64_t), "Invalid KV index table shape");
                if (write) cache.discard_packet({Route::hbm, decode_indices, write});
                unsigned header = 0;
                group_read(cache, local_view(buffers.metadata, 16), false, node_cache, header);
                supply.run_until([&] { return header == 0; });
                const auto payload = local_view(slot_table, read);
                const auto indices = local_view(decode_indices, write);
                groups = std::max<Address>(1, ceil_div(entries, 512));
                const auto chunk = [](GpuAccess range, unsigned g, Address bytes) {
                    const auto offset = g * bytes;
                    return local_view(range.address + offset, std::min(range.span_bytes - offset, bytes));
                };
                run_groups(supply, groups, divided_compute(delay, groups),
                    [&](unsigned g, unsigned& pending) {
                        group_read(cache, chunk(payload, g, 512 * sizeof(std::int32_t)), false, node_cache, pending);
                    },
                    [&](unsigned g, unsigned& pending) {
                        group_write(supply, cache, chunk(indices, g, 512 * sizeof(std::int64_t)), pending);
                    }, stream_read_depth);
            } else if (scalar_scan && metadata_kernel == "DeviceScanInitKernel") {
                require(!read && write == scalar_scan_status_bytes, "Invalid CUB scalar initialization");
                run_tensor_groups(supply, cache, {}, {local_view(buffers.scan_status, write)},
                                  std::nullopt, 1, delay, node_cache);
            } else if (scalar_scan && metadata_kernel == "get_num_kv_splits_triton") {
                require(decode && read == sizeof(std::int64_t) && write == 2 * sizeof(std::int32_t),
                        "Invalid Decode split metadata");
                run_tensor_groups(supply, cache, {local_view(buffers.split_length, read)},
                                  {local_view(buffers.split_count, sizeof(std::int32_t)),
                                   local_view(buffers.uneven_batch, sizeof(std::int32_t))},
                                  std::nullopt, 1, delay, node_cache);
            } else if (!metadata_kernel.empty()) {
                require(read <= 8 && write == 8, "Invalid scalar metadata kernel");
                const auto scan_init = metadata_kernel == "DeviceScanInitKernel";
                const auto scan = metadata_kernel == "DeviceScanKernel";
                const auto src = local_view(buffers.metadata + (scan ? (scalar_scan ? 8 : 16) : 0), read);
                const auto dst = local_view(buffers.metadata + (scan_init ? 16 : scan ? 24 : 0), write);
                run_tensor_groups(supply, cache, {src}, {dst}, std::nullopt, 1, delay, node_cache);
            } else if (use_attention) {
                layer_kv->require_visible();
                const Address tiles = ceil_div(shape.m, prefill_attention_tile);
                run_prefill_attention(supply, local_weights_end, workspace, attention_read, attention_write, delay);
                Address panels_read = 0;
                for (unsigned tile = 1; tile <= tiles; ++tile)
                    panels_read += ceil_div(past + std::min(shape.m, tile * prefill_attention_tile),
                                            prefill_attention_tile);
                result.kv_read = panels_read * 2 * prefill_attention_tile * q_vector_bytes;
            } else if (replay_qkv) {
                groups = 1;
                require(!(read || write || weight_read), "Address-level QKV already supplies its own traffic");
                supply.advance_by(GpuReplaySupply::ticks(delay));
                const bool panel_trace = qkv_panel_trace.is_open() && decode && iteration == 1 && index == 0;
                auto compute_hw = hw;
                unsigned prologue_ldmatrix = 0;
                if (decode && decode_loop_ldmatrix) {
                    require(shape.gz == 1 && decode_loop_ldmatrix <= hw.ldmatrix &&
                            decode_prologue_ldmatrix == hw.ldmatrix - decode_loop_ldmatrix,
                            "Decode QKV launch does not match its instruction profile");
                    compute_hw.ldmatrix = decode_loop_ldmatrix;
                    prologue_ldmatrix = decode_prologue_ldmatrix;
                }
                Replay replay(shape, compute_hw, supply, cache, panel_trace ? &qkv_panel_trace : nullptr,
                              panel_trace, prologue_ldmatrix);
                replay.run();
                qkv_counts = replay.total;
                node_cache = replay.total;
                result.weight_hit = qkv_counts.weight_hit;
            } else if (grouped_qkv) {
                groups = panels;
                const auto src = supply.address_of({0, Tensor::a, 0, 0, 0, 0});
                const auto weight = supply.address_of({0, Tensor::b, 0, 0, 0, 0});
                const auto output = supply.address_of({0, Tensor::c, 0, 0, 0, 0});
                if (service) {
                    run_bound_gemm(supply, cache, local_view(src, shape.a_bytes()),
                                   {layer_routes[index], weight, shape.b_bytes()}, local_view(output, shape.c_bytes()),
                                   shape.gz, panels, delay, node_cache,
                                   decode && node_replay != ChainReplay::legacy && chain_roles.count(role));
                } else {
                    stream_gemm_inputs(supply, src, shape.a_bytes(), weight, shape.b_bytes(), panels, delay, true);
                    local_transfer(supply, output, shape.c_bytes(), true);
                }
            } else if (service && qk_grid_stride && role == "qknorm") {
                run_qknorm_iterations(supply, cache, shape, find_object(objects, index, role).access,
                                      groups, panels, delay, node_cache);
            } else if (service && elementwise_operands && role == "activation") {
                run_activation_tiles(supply, cache, buffers, shape.m, groups, panels, delay, node_cache);
            } else if (service && (role == "kv_store" || role == "kv_pack_k" || role == "kv_pack_v")) {
                require(layer_kv && !write && !weight_read, "Invalid grouped KV write");
                groups = std::min(groups, shape.m);
                layer_kv->copy_groups(local_past, shape.m, shape.n * element_bytes, role != "kv_store",
                                      role == "kv_pack_v", groups, delay, local_view(buffers.kv_indices, read),
                                      node_cache, node_replay);
                if (role == "kv_store") result.kv_write = shape.m * 2 * kv_vector_bytes;
            } else if (service && (role == "decode_attention_tiles" || role == "prefill_attention")) {
                if (!decode) groups = ceil_div(shape.m, prefill_attention_tile);
                if (decode) {
                    if (buffers.split_count) {
                        unsigned pending = 0;
                        group_read(cache, local_view(buffers.split_count, sizeof(std::int32_t)), false, node_cache, pending);
                        supply.run_until([&] { return !pending; });
                    }
                    require(groups <= max_attention_splits && write == groups*attention_partial_per_split,
                            "Invalid Decode Attention partial result size");
                    const auto split_tokens = 32*ceil_div(past + 1, 32*groups);
                    partial_bytes.at(index) = decode_stream ? ceil_div(past + 1, split_tokens)*attention_partial_per_split
                                                            : write;
                }
                const auto output = local_view(decode ? buffers.partial : buffers.attention, write);
                const auto query = qkv_columns(supply, shape, 0, q_vector_bytes);
                auto plan = trace_programs.end();
                if (attention_ctas.resident && trace_layers.count(index)) {
                    plan = trace_programs.find({shape.m, past});
                    require(attention_trace_fallback || plan != trace_programs.end(),
                            "No compatible Attention trace for this Prefill shape");
                }
                if (plan != trace_programs.end()) {
                    auto timing = attention_trace::a100_timing(
                        attention_ctas.resident, attention_ctas.entry_ns, hw.sm_mhz, hw.warp_issue);
                    if (local_l1) timing.local_l1 = a100_attention_local_l1(hw.sm_mhz);
                    if (no_peer_copy) cache.set_replication(GpuL2Replication::none);
                    const auto traced = layer_kv->attend_trace(index, query, output, prefix, node_cache, plan->second,
                        std::move(timing), buffers.end, trace_stack_base, slot_partitions, measured_dispatch, by_object);
                    if (no_peer_copy) cache.set_replication(geometry.replication);
                    attention_timing = traced;
                    const auto& reads = traced.read_sectors;
                    result.kv_read = (reads[attention_trace::k] + reads[attention_trace::v] +
                                      reads[attention_trace::prefix_k] + reads[attention_trace::prefix_v]) *
                                     attention_trace::sector_bytes;
                    traced_attention = true;
                    traced_stack_l1_requests = traced.local_l1_requests;
                    traced_stack_l1_hits = traced.local_l1_hits;
                    traced_stack_reads = reads[attention_trace::stack] - traced_stack_l1_hits;
                } else if (attention_ctas.resident) {
                    const auto timing = attention_trace::a100_timing(
                        attention_ctas.resident, attention_ctas.entry_ns, hw.sm_mhz, hw.warp_issue);
                    result.kv_read = layer_kv->attend_resident(index, past, shape.m, groups, query, output,
                        prefix, node_cache, timing);
                } else if (decode && decode_stream) {
                    result.kv_read = layer_kv->attend_decode_panels(index, past, groups, delay, query, output,
                                                                  decode_indices, prefix, node_cache);
                } else {
                    result.kv_read = layer_kv->attend_groups(index, past, shape.m, decode, groups, delay,
                        query, output, prefix, node_cache, head_mode, heads_in_wave);
                }
            } else if (async_gemm_stages) {
                const auto projection = role == "oproj";
                const auto down = role == "down";
                const auto parallel = async_gemm_splits > 1;
                const auto input = projection ? buffers.attention : down ? buffers.activated : buffers.gate_input();
                const auto output = parallel ? buffers.metadata : projection ? buffers.projection : down ? buffers.down_output() : buffers.gate;
                const auto input_bytes = down ? ffn_vector_bytes : q_vector_bytes;
                const auto output_bytes = projection || down ? q_vector_bytes : 2*ffn_vector_bytes;
                const auto expected_write = shape.m * output_bytes * async_gemm_splits * (parallel ? 2 : 1);
                require(write == expected_write, "Invalid async GEMM output size");
                groups = run_single_wave_gemm(supply, cache, local_view(input, shape.m*input_bytes),
                    find_object(objects, index, role).access, local_view(output, write),
                    shape.m, output_bytes/element_bytes, input_bytes/element_bytes, async_gemm_splits,
                    gemm, async_gemm_stages, async_gemm_stream_weights && !address_dependent_hbm, delay, node_cache);
            } else if (decode && gemm.tm) {
                const auto bytes_per_split = 2*ffn_vector_bytes;
                require(!(accumulator_read % bytes_per_split) && write == bytes_per_split + accumulator_read,
                        "Invalid Decode Split-K output size");
                groups = run_decode_splitk(supply, cache, local_view(buffers.gate_input(), q_vector_bytes),
                    find_object(objects, index, role).access, local_view(buffers.gate, bytes_per_split),
                    bytes_per_split/element_bytes, q_vector_bytes/element_bytes, write/bytes_per_split,
                    gemm, hw.sms, address_dependent_hbm, delay, node_cache);
            } else if (gemm.tm) {
                const auto projection = role == "oproj";
                const auto down = role == "down";
                const auto input = projection ? buffers.attention : down ? buffers.activated : buffers.gate_input();
                const auto output = projection ? buffers.projection : down ? buffers.down_output() : buffers.gate;
                const auto input_bytes = down ? ffn_vector_bytes : q_vector_bytes;
                const auto output_bytes = projection || down ? q_vector_bytes : 2*ffn_vector_bytes;
                const auto& weight = find_object(objects, index, role).access;
                const auto bytes_per_split = shape.m*output_bytes;
                require(!(accumulator_read % bytes_per_split) && write == bytes_per_split + accumulator_read,
                        "Invalid tiled GEMM output size");
                const unsigned splits = write/bytes_per_split;
                groups = run_gemm_tiles(supply, cache, local_view(input, shape.m*input_bytes), weight,
                                        local_view(output, bytes_per_split), shape.m, output_bytes/element_bytes,
                                        input_bytes/element_bytes, splits, gemm, delay, node_cache, projection || down,
                                        cold_weight_waves && !gemm.wave_partitions, overlap_split_epilogue);
            } else if (service) {
                if (role == "decode_attention_reduce") {
                    if (buffers.split_count) {
                        unsigned pending = 0;
                        group_read(cache, local_view(buffers.split_count, sizeof(std::int32_t)), false, node_cache, pending);
                        supply.run_until([&] { return !pending; });
                    }
                    read = partial_bytes.at(index);
                    require(read, "Decode reduction has no partial result");
                }
                run_bound_node(supply, cache, objects, buffers, role, index, shape, past, decode, groups, delay,
                               read, write, accumulator_read, token_ids, node_cache, decode_stream, activation_stream,
                               node_replay, rope_fp32_table, elementwise_operands);
            } else if (panels == 1) {
                local_transfer(supply, kv_end + weight_offset, weight_read, false);
                local_transfer(supply, local_weights_end, read, false);
                result = run_node(role, shape, hw, supply, cache, layer_kv, past, decode, delay, nullptr, grouped_hbm);
            } else {
                const auto input_bytes = read - accumulator_read;
                stream_gemm_inputs(supply, local_weights_end, input_bytes, kv_end + weight_offset,
                                   weight_read, panels, delay);
                local_transfer(supply, local_weights_end + input_bytes, accumulator_read, false);
            }
            if (!grouped_qkv && !use_attention && !service)
                local_transfer(supply, local_weights_end + read, write, true);
            if (return_rate != decode_return_rates.end()) supply.set_hbm_gpu_return_rate(config.gpu_return.bytes_per_ns);
            if (service) {
                const auto& after = supply.counters();
                require(node_cache.misses + node_cache.hbm_refill_extra_bytes ==
                            (after.hbm_local_read - before.hbm_local_read) +
                            (after.hbm_replica_read - before.hbm_replica_read) + (after.lhb_read - before.lhb_read),
                        "GPU read misses do not match Hybrid demand bytes");
                result.weight_hit = node_cache.weight_hit;
            }
            if (host_events) finishes.push_back(supply.now_fs() - start);
            trace << iteration << ',' << phase << ',' << index << ','
                  << (metadata_kernel.empty() ? std::string_view(role) : "infrastructure_kernel") << ',';
            write_node_stats(trace, begin, supply.now(), result, before, supply.counters());
            trace << ',' << (use_attention ? attention_read : read + weight_read)
                  << ',' << (use_attention ? attention_write : write) << ',' << weight_read << ','
                  << static_cast<double>(release)/fs_per_ns << ',' << static_cast<double>(wait)/fs_per_ns
                  << ',' << panels;
            if (calibrated_attention) trace << ',' << attention_l2;
            if (advanced) {
                trace << ',' << replay_qkv << ',' << qkv_counts.activation + qkv_counts.weights << ','
                      << qkv_counts.misses << ',' << qkv_counts.merged << ','
                      << static_cast<double>(host_sync_wait)/fs_per_ns;
            }
            if (dispatch) trace << ',' << (replay_qkv && !shape.dispatch.empty());
            if (prefetch_enabled) {
                const auto& after = supply.counters();
                trace << ',' << after.prefetch_issued - before.prefetch_issued
                      << ',' << after.prefetch_ready - before.prefetch_ready
                      << ',' << after.prefetch_hit - before.prefetch_hit
                      << ',' << after.prefetch_late - before.prefetch_late;
            }
            if (service) trace << ',' << groups << ',' << node_cache.hit << ',' << node_cache.merged
                               << ',' << node_cache.misses << ',' << node_cache.remote_hit_sectors;
            if (demand) trace << ',' << head_mode << ',' << heads_in_wave
                              << ',' << (role == "gate_up" ? gemm.k_panels : 0)
                              << ',' << (role == "gate_up" ? gemm.m_group : 0)
                              << ',' << node_cache.request_sectors << ','
                              << node_cache.lookup_miss_sectors << ',' << node_cache.new_hbm_sectors << ','
                              << node_cache.bypass_bytes;
            if (hbm_sector_fill) trace << ',' << node_cache.hbm_refill_extra_bytes;
            if (attention_resident) trace << ',' << attention_ctas.resident << ',' << cache.capacity_bytes();
            if (attention_trace_mode) {
                namespace tr = attention_trace;
                const auto k_bytes = by_object[tr::k].misses + by_object[tr::prefix_k].misses;
                const auto v_bytes = by_object[tr::v].misses + by_object[tr::prefix_v].misses;
                const auto stack_bytes = by_object[tr::stack].misses;
                trace << ',' << traced_attention << ',' << traced_stack_reads << ',' << k_bytes << ',' << v_bytes
                      << ',' << stack_bytes << ',' << (traced_attention ? node_cache.misses - k_bytes - v_bytes - stack_bytes : 0)
                      << ',' << attention_timing.key_phase_wait_ns << ',' << attention_timing.value_phase_wait_ns
                      << ',' << attention_timing.post_pv_wait_ns;
            }
            if (local_l1) trace << ',' << traced_stack_l1_requests << ',' << traced_stack_l1_hits;
            if (config.hbm_topology) {
                const auto& after = supply.counters();
                trace << ',' << (after.hbm_read_bursts - before.hbm_read_bursts) * HbmTopology::burst_bytes
                      << ',' << (after.hbm_write_bursts - before.hbm_write_bursts) * HbmTopology::burst_bytes;
            }
            if (l2_write_back) {
                const auto& after = supply.counters();
                trace << ',' << after.hbm_l2_writeback_submitted_bytes - before.hbm_l2_writeback_submitted_bytes
                      << ',' << after.hbm_l2_writeback_completed_bytes - before.hbm_l2_writeback_completed_bytes
                      << ',' << after.hbm_l2_writeback_read_deferrals - before.hbm_l2_writeback_read_deferrals;
            }
            trace << '\n';
        }
#ifdef V3_OPROJ_PREFIX_PROBE
        require(projections && projections == stores && stores == attentions,
                "The prefix probe requires a complete set of QKV, KV and Attention nodes");
#else
        require(projections == layers && stores == layers && attentions == layers,
                "The request did not execute QKV, KV and Attention for each layer");
#endif
        require(bool(trace.flush()), "Could not write model trace");
        if (service) requests.at(request).slots = slots;
        prefetch.end_step();
        ++iteration;
        std::cout << "OK " << supply.now_fs() << ' '
                  << supply.counters().hbf_submitted - start_count.hbf_submitted << ' ' << nodes << std::endl;
    }
    supply.drain();
    if (page_trace.is_open()) require(bool(page_trace.flush()), "Could not write SDK page trace");
    if (receiver_trace.is_open()) require(bool(receiver_trace.flush()), "Could not write HBF receiver trace");
    if (prefetch_enabled) require(bool(prefetch_trace.flush()), "Could not write prefetch trace");
    const auto& counts = supply.counters();
    std::ofstream resources(std::string(argv[5]) + "/memory_usage.json");
    resources << "{\n  \"peak_replica_bytes\": " << counts.peak_replica_bytes
              << ",\n  \"peak_lhb_bytes\": " << counts.peak_lhb_bytes
              << ",\n  \"peak_rx_bytes\": " << counts.peak_rx_bytes
              << ",\n  \"hbm_evictions\": " << counts.hbm_evictions
              << ",\n  \"lhb_evictions\": " << counts.lhb_evictions
              << ",\n  \"capacity_stalls\": " << counts.capacity_stalls
              << ",\n  \"peak_pending_pages\": " << counts.peak_pending_pages
              << ",\n  \"pending_page_admissions\": " << counts.pending_page_admissions
              << ",\n  \"pending_page_merges\": " << counts.pending_page_merges
              << ",\n  \"read_batches\": " << counts.read_batches
              << ",\n  \"read_input_spans\": " << counts.read_input_spans
              << ",\n  \"read_segments\": " << counts.read_segments
              << ",\n  \"port_transfers\": " << counts.port_transfers
              << ",\n  \"port_events\": " << counts.port_events;
    if (config.hbm_topology) {
        resources << ",\n  \"hbm_read_bursts\": " << counts.hbm_read_bursts
                  << ",\n  \"hbm_write_bursts\": " << counts.hbm_write_bursts
                  << ",\n  \"hbm_staged_write_bursts\": " << counts.hbm_staged_write_bursts
                  << ",\n  \"hbm_upstream_wait_bursts\": " << counts.hbm_upstream_wait_bursts
                  << ",\n  \"hbm_direction_switches\": " << counts.hbm_direction_switches
                  << ",\n  \"peak_hbm_read_queue\": " << counts.peak_hbm_read_queue
                  << ",\n  \"peak_hbm_write_queue\": " << counts.peak_hbm_write_queue
                  << ",\n  \"hbm_gpu_read_wire_fs\": " << counts.hbm_gpu_read_wire_fs
                  << ",\n  \"hbm_gpu_read_overlaps_staged_fs\": " << counts.hbm_gpu_read_overlaps_staged_fs;
        if (config.hbm_topology->data_bus_gbps)
            resources << ",\n  \"hbm_data_bus_gbps\": " << *config.hbm_topology->data_bus_gbps;
        if (config.hbm_topology->data_pin_gbps) {
            const auto rate = *config.hbm_topology->data_pin_gbps * HbmTopology::pseudo_channel_bytes_per_beat;
            resources << ",\n  \"hbm_data_pin_gbps\": " << *config.hbm_topology->data_pin_gbps
                      << ",\n  \"hbm_data_pseudo_channel_gbps\": " << rate
                      << ",\n  \"hbm_data_bus_gbps\": " << rate * 2 * config.hbm_topology->channels;
        }
        if (config.hbm_topology->credit_until_completion)
            resources << ",\n  \"hbm_credit_wait_intervals\": " << counts.hbm_credit_wait_intervals;
        if (const auto& bank = config.hbm_topology->bank_timing)
            resources << ",\n  \"hbm_banks_per_pseudo_channel\": " << bank->banks
                      << ",\n  \"hbm_row_bytes\": " << bank->row_bytes
                      << ",\n  \"hbm_bank_activations\": " << counts.hbm_bank_activations
                      << ",\n  \"hbm_bank_precharges\": " << counts.hbm_bank_precharges
                      << ",\n  \"hbm_bank_row_hits\": " << counts.hbm_bank_row_hits
                      << ",\n  \"hbm_bank_early_activations\": " << counts.hbm_bank_early_activations
                      << ",\n  \"hbm_bank_early_precharges\": " << counts.hbm_bank_early_precharges;
    }
    resources << ",\n  \"separate_hbm_gpu_return\": " << (config.separate_hbm_gpu_return &&
                  !(config.hbm_topology && config.hbm_topology->effective_read_service) ? "true" : "false");
    if (l2_write_back) {
        resources << ",\n  \"gpu_l2_store_payload_bytes\": " << cache.stored_bytes()
                  << ",\n  \"gpu_l2_dirty_resident_sectors\": " << cache.dirty_sectors()
                  << ",\n  \"hbm_l2_writeback_submitted_bytes\": " << counts.hbm_l2_writeback_submitted_bytes
                  << ",\n  \"hbm_l2_writeback_completed_bytes\": " << counts.hbm_l2_writeback_completed_bytes
                  << ",\n  \"hbm_l2_writeback_read_deferrals\": " << counts.hbm_l2_writeback_read_deferrals
                  << ",\n  \"peak_hbm_l2_writeback_in_flight_bytes\": " << counts.peak_hbm_l2_writeback_in_flight_bytes;
    }
    if (geometry.a100_slices) {
        resources << ",\n  \"gpu_l2_slice_mapping\": \"xor\""
                  << ",\n  \"gpu_l2_slice_return\": " << (slice_timing.independent_return ? "true" : "false")
                  << ",\n  \"gpu_l2_cross_slice_merge_ns\": ";
        if (slice_timing.cross_slice_merge_ns) resources << *slice_timing.cross_slice_merge_ns;
        else resources << "null";
        resources << ",\n  \"gpu_l2_late_cross_slice_refills\": " << cache.late_cross_slice_refills()
                  << ",\n  \"gpu_l2_peak_slice_return_bytes\": " << cache.peak_slice_return_bytes()
                  << ",\n  \"gpu_l2_slice_return_wait_ns\": " << cache.slice_return_wait_ns();
    }
    if (prefetch_enabled) {
        resources << ",\n  \"prefetch_issued\": " << counts.prefetch_issued
                  << ",\n  \"prefetch_ready\": " << counts.prefetch_ready
                  << ",\n  \"prefetch_hit\": " << counts.prefetch_hit
                  << ",\n  \"prefetch_late\": " << counts.prefetch_late
                  << ",\n  \"prefetch_evicted_unused\": " << counts.prefetch_evicted_unused
                  << ",\n  \"prefetch_failed\": " << counts.prefetch_failed
                  << ",\n  \"prefetch_present\": " << prefetch.present()
                  << ",\n  \"prefetch_unissued\": " << prefetch.unissued()
                  << ",\n  \"prefetch_blocked_attempts\": " << prefetch.blocked();
    }
    resources << "\n}\n";
    require(bool(resources.flush()), "Could not write model memory usage");
    return 0;
}

int attention_kernel(int argc, char** argv) {
    const bool local_l1 = std::string_view(argv[argc - 1]) == "--local-l1";
    argc -= local_l1;
    std::optional<std::string_view> replication;
    if (argc >= 2 && std::string_view(argv[argc - 2]) == "--l2-replication") {
        replication = argv[argc - 1];
        argc -= 2;
    }
    require(argc == 6 || (argc >= 9 && argc <= 12), "Invalid isolated Attention arguments");
    const unsigned tokens = std::stoul(argv[2]);
    require(tokens && tokens <= 40960, "Invalid Attention kernel shape");
    const std::string_view demand_source(argv[3]);
    require(demand_source == "constructed" || demand_source == "trace", "Invalid Attention demand source");
    const auto use_trace = demand_source == "trace";
    require(!local_l1 || use_trace, "Local L1 requires an Attention trace");
    std::optional<attention_trace::Program> program;
    if (use_trace) {
        std::ifstream stream(argv[4], std::ios::binary);
        require(bool(stream), "Could not open Attention demand file");
        program.emplace(attention_trace::read(stream));
        require(program->tokens == tokens && !program->past,
                "Isolated Attention replay needs a matching cold, prefix-free trace");
    }
    std::ofstream output(argv[5]);
    require(bool(output), "Could not write Attention counters");
    const unsigned resident = std::min(108u, ceil_div(tokens, prefill_attention_tile) * query_heads);
    constexpr double sm_mhz = 1410, sm_warp_issue = 4, entry_ns = 1024;
    constexpr Address q_base = 1 << 20, packed = 512 << 20, o_base = 1 << 30, metadata = 1280ULL << 20;
    constexpr Address q_stride = q_vector_bytes + 2 * kv_vector_bytes;
    const auto stack_base = metadata + 4 * page_bytes;
    std::array<Address, attention_trace::objects> bases{
        q_base, packed, packed + tokens * kv_vector_bytes, o_base, 0, 0,
        metadata, metadata + page_bytes, metadata + 2 * page_bytes, stack_base
    };
    auto local_end = 2 * o_base;
    std::optional<GpuL2Geometry> geometry = a100_l2_geometry();
    bool standard_geometry = true;
    std::vector<int> partitions;
    bool partition_by_slot = false;
    auto timing = attention_trace::a100_timing(resident, entry_ns, sm_mhz, sm_warp_issue);
    if (local_l1) timing.local_l1 = a100_attention_local_l1(sm_mhz);
    if (argc >= 9) {
        require(use_trace, "Captured Attention layout and dispatch require a trace");
        const std::string_view l2 = argv[6];
        standard_geometry = l2 == "a100";
        if (l2 == "shared") {
            require(std::string_view(argv[7]) == "0", "Shared L2 has no configurable ways");
            geometry.reset();
        } else if (l2 == "a100") {
            require(std::string_view(argv[7]) == "16", "The A100 L2 standard uses 16 ways");
        } else {
            const auto mask = std::stoull(argv[6], nullptr, 0);
            geometry = GpuL2Geometry{mask ? 2u : 1u, unsigned(std::stoul(argv[7])), mask};
        }
        int next = 9;
        const char* placement_path = nullptr;
        if (next < argc && std::string_view(argv[next]).substr(0, 2) != "--") placement_path = argv[next++];
        if (next < argc) {
            require(bool(geometry), "An address-map option requires explicit L2 geometry");
            const std::string_view option = argv[next];
            if (option == "--l2-accelsim-a100") {
                require(argc - next == 1 && !geometry->partition_xor_mask,
                        "--l2-accelsim-a100 requires a zero partition XOR mask");
                geometry->partitions = 2;
                geometry->accelsim_a100 = true;
            } else if (option == "--l2-map" && argc - next == 2) {
                std::ifstream map(argv[next + 1]);
                require(bool(map), "Could not open the GPU L2 address map");
                geometry->address_map = read_gpu_l2_address_map(map);
            } else if (option == "--l2-page-placement" && argc - next == 2) {
                const std::string seed = argv[next + 1];
                std::size_t consumed;
                geometry->page_placement_seed = std::stoull(seed, &consumed, 0);
                require(!seed.empty() && seed.front() >= '0' && seed.front() <= '9' && consumed == seed.size(),
                        "Invalid GPU L2 page placement seed");
            } else {
                throw std::invalid_argument("Expected --l2-map FILE, --l2-page-placement SEED or --l2-accelsim-a100");
            }
        }
        if (std::string_view(argv[8]) != "-") {
            std::ifstream captured(argv[8]);
            Address last_byte = 0;
            for (unsigned i = 0; i < attention_trace::stack; ++i) {
                require(bool(captured >> bases[i]) && bases[i] % attention_trace::sector_bytes == 0,
                        "Invalid captured Attention tensor address");
                last_byte = std::max(last_byte, bases[i] + program->bounds[i]);
            }
            bases[attention_trace::stack] = page_aligned(last_byte) + (16ULL << 20);
            local_end = bases[attention_trace::stack] + resident * attention_trace::stack_slot_bytes;
        }
        if (placement_path) {
            std::ifstream placement(placement_path);
            std::string format;
            require(bool(placement >> format) && (format == "partitions" || format == "slots" || format == "affinity"),
                    "Expected a CTA or SM slot partition table");
            partition_by_slot = format != "partitions";
            auto read_partition = [&] {
                int partition;
                const auto partitions = geometry ? geometry->partitions : 2u;
                require(bool(placement >> partition) && partition >= 0 && unsigned(partition) < partitions,
                        "Invalid Attention partition");
                return partition;
            };
            if (format == "affinity") {
                timing.dispatch.resize(resident);
                partitions.resize(resident, -1);
                for (unsigned i = 0; i < program->cta_count(); ++i) {
                    unsigned cta, slot;
                    require(bool(placement >> cta >> slot) && slot < resident, "Invalid Attention SM slot");
                    const auto partition = read_partition();
                    require(partitions[slot] < 0 || partitions[slot] == partition, "SM belongs to different partitions");
                    partitions[slot] = partition;
                    timing.dispatch[slot].push_back(cta);
                }
            } else {
                partitions.resize(partition_by_slot ? resident : program->cta_count());
                for (auto& partition : partitions) partition = read_partition();
            }
        }
    }

    if (replication) {
        require(geometry && geometry->partitions == 2, "--l2-replication requires two L2 partitions");
        if (*replication == "both") geometry->replication = GpuL2Replication::both;
        else if (*replication == "peer-hits") geometry->replication = GpuL2Replication::peer_hits;
        else if (*replication == "fills") geometry->replication = GpuL2Replication::fills;
        else if (*replication == "none") geometry->replication = GpuL2Replication::none;
        else throw std::invalid_argument("Expected --l2-replication both, peer-hits, fills or none");
    }

    Config config{};
    config.hbm = {1766, GpuReplaySupply::ticks(191)};
    config.sram = {512, 0};
    config.gpu_return = {1280, GpuReplaySupply::ticks(10), 128};
    config.hbm_local_bytes = config.hbm_capacity = local_end;
    GpuReplaySupply supply(config, nullptr, Route::hbm, 1, 1, {});
    const double remote_hit_ns = geometry && geometry->partitions == 2 ? a100_l2_peer_hit_cycles * 1000 / sm_mhz : 0;
    const auto slice_timing = l2_slices(geometry ? &*geometry : nullptr, standard_geometry);
    Cache cache(a100_l2_bytes, 165, 5000, supply, true, true, true, geometry, remote_hit_ns, false, false, slice_timing);
    const std::vector<unsigned> slots;
    LayerKv layer(supply, cache, slots, packed, 0, tokens);
    GpuCacheStats stats;
    std::array<GpuCacheStats, attention_trace::objects> per_object{};
    attention_trace::Result observed;
    if (program) {
        require(program->strides[attention_trace::q] == q_stride &&
                program->strides[attention_trace::k] == kv_vector_bytes &&
                program->strides[attention_trace::v] == kv_vector_bytes &&
                program->strides[attention_trace::out] == q_vector_bytes, "Trace tensor stride differs from v3");
        attention_trace::L2Requester requester;
        if (geometry) requester = [&](unsigned cta, unsigned slot) {
            return partitions.empty() ? cache.requester_partition(slot) : partitions[partition_by_slot ? slot : cta];
        };
        attention_trace::Replay replay(supply, cache, stats, *program, std::move(timing),
            [&](attention_trace::Object object, ReadSpan span, unsigned slot) {
                return GpuAccess{Route::hbm, bases[object] + span.address +
                    (object == attention_trace::stack ? slot * attention_trace::stack_slot_bytes : 0), span.bytes};
            }, std::move(requester), &per_object);
        observed = replay.run();
        for (const auto& item : per_object) {
            stats.request_sectors += item.request_sectors;
            stats.lookup_miss_sectors += item.lookup_miss_sectors;
            stats.merged += item.merged;
            stats.new_hbm_sectors += item.new_hbm_sectors;
            stats.remote_hit_sectors += item.remote_hit_sectors;
        }
    } else {
        unsigned groups;
        layer.attend_resident(0, 0, tokens, groups, {Route::hbm, q_base, q_vector_bytes, tokens, q_stride},
            {Route::hbm, o_base, tokens * q_vector_bytes}, nullptr, stats, timing);
    }

    const auto& bus = supply.counters();
    require(stats.new_hbm_sectors * 32 == bus.hbm_local_read, "Attention L2 and HBM counters disagree");
    output << "tokens,demand,l2_requests,l2_lookup_misses,merged_bytes,new_hbm_sectors,dram_read_bytes,"
              "dram_write_bytes,stack_l2_read_sectors,kernel_ms,remote_l2_hit_sectors,tag_evicted_sectors";
    for (const char* object : attention_trace::names) output << ',' << object << "_hbm_read_bytes";
    if (local_l1) output << ",stack_l1_requests,stack_l1_hits,stack_l1_misses,stack_l1_bypass";
    output << ",l2_model,l2_capacity_bytes,key_phase_wait_cta_ns,value_phase_wait_cta_ns,"
              "value_prepare_wait_cta_ns,l2_replication,post_pv_wait_cta_ns";
    if (geometry && geometry->a100_slices)
        output << ",l2_slice_mapping,l2_slice_merge_ns,l2_slice_return,late_cross_slice_refills,"
                  "peak_slice_return_bytes,slice_return_wait_ns";
    output << '\n';
    output << std::setprecision(15) << tokens << ',' << demand_source << ',' << stats.request_sectors << ','
           << stats.lookup_miss_sectors << ',' << stats.merged << ',' << stats.new_hbm_sectors << ','
           << bus.hbm_local_read << ',' << bus.hbm_local_write << ','
           << observed.read_sectors[attention_trace::stack] - observed.local_l1_hits << ',' << supply.now() / 1e6 << ','
           << stats.remote_hit_sectors << ',' << cache.evicted_sectors();
    for (const auto& item : per_object) output << ',' << item.new_hbm_sectors * attention_trace::sector_bytes;
    if (local_l1) output << ',' << observed.local_l1_requests << ',' << observed.local_l1_hits << ','
                        << observed.local_l1_requests - observed.local_l1_hits << ',' << observed.local_l1_bypass;
    output << ',' << (geometry ? "explicit-tags" : "shared-sector-lru") << ',' << cache.capacity_bytes();
    if (program)
        output << ',' << observed.key_phase_wait_ns << ',' << observed.value_phase_wait_ns
               << ',' << observed.value_prepare_wait_ns;
    else output << ",,,";
    output << ',' << (geometry && geometry->partitions == 2 ? replication_name(geometry->replication) : "n/a") << ',';
    if (program) output << observed.post_pv_wait_ns;
    if (geometry && geometry->a100_slices) {
        output << ",xor,";
        if (slice_timing.cross_slice_merge_ns) output << *slice_timing.cross_slice_merge_ns;
        output << ',' << slice_timing.independent_return << ',' << cache.late_cross_slice_refills()
               << ',' << cache.peak_slice_return_bytes() << ',' << cache.slice_return_wait_ns();
    }
    output << '\n';
    require(bool(output.flush()), "Could not flush Attention counters");
    return 0;
}

}  // namespace

int sc_main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string_view(argv[1]) == "attention-kernel")
            return attention_kernel(argc, argv);
        const auto mode = argc >= 2 ? std::string_view(argv[1]) : std::string_view{};
        const bool traced_service = mode == "model-hybrid-service-attention-trace";
        if (argc >= 6 && (traced_service || mode == "model-hybrid-service" ||
                          mode == "model-hybrid-service-compact-l2" || mode == "model-hybrid-service-demand" ||
                          mode == "model-hybrid-service-resident-cta")) {
            bool local_l1 = false, allow_fallback = false, decode_stream = false, activation_stream = false;
            bool metadata_replay = false;
            for (int i = 6; i < argc; ++i) {
                const auto option = std::string_view(argv[i]);
                if (option == "--local-l1" && traced_service && !local_l1) local_l1 = true;
                else if (option == "--attention-trace-fallback" && traced_service && !allow_fallback) allow_fallback = true;
                else if (option == "--decode-stream" && !decode_stream) decode_stream = true;
                else if (option == "--activation-stream" && !activation_stream) activation_stream = true;
                else if (option == "--metadata-replay" && !metadata_replay) metadata_replay = true;
                else throw std::invalid_argument("Invalid Hybrid service worker option");
            }
            return model(argv, true, false, true, local_l1, allow_fallback, decode_stream, activation_stream,
                         metadata_replay);
        }
        if (argc == 6 && std::string_view(argv[1]) == "layer") return layer(argv);
        if (argc == 6 && std::string_view(argv[1]) == "model") return model(argv, false);
        if (argc == 6 && std::string_view(argv[1]) == "model-hbm-capture") return model(argv, true);
        if (argc == 6 && std::string_view(argv[1]) == "model-hbm-attention") return model(argv, true, true);
        if (argc == 6 && std::string_view(argv[1]) == "model-hybrid-read") return model(argv, true, true, true);
        if (argc == 6 && std::string_view(argv[1]) == "model-hybrid-read-dispatch") return model(argv, true, true, true);
        if (argc == 6 && std::string_view(argv[1]) == "model-hybrid-read-prefetch") return model(argv, true, true, true);
        auto layout = read_layout();
        if (argc == 2 && std::string_view(argv[1]) == "inspect") {
            inspect(layout);
            return 0;
        }
        const bool demand = argc == 7 && std::string_view(argv[6]) == "dispatch-demand";
        const bool dispatch = demand || (argc == 7 && std::string_view(argv[6]) == "dispatch");
        require((argc == 6 || dispatch) && layout.slots >= 2, "Invalid QKV replay arguments");
        const auto hw = read_hardware();
        if (dispatch) read_dispatch(layout);
        const auto route = parse_route(argv[1]);
        const std::string_view state(argv[2]);
        require(state == "cold" || state == "warm", "Invalid QKV cache preparation");
        const unsigned credits = std::stoul(argv[3]);
        const Address replica_bytes = std::stoull(argv[4]) * page_bytes;
        require(credits > 0 && replica_bytes > 0, "Invalid supply capacity");
        std::ofstream trace(argv[5]);
        require(bool(trace), "Could not open QKV event output");
        auto config = memory_config(hw, layout.a_bytes() + layout.b_bytes() + layout.c_bytes(), replica_bytes, credits);
        if (demand) {
            require(bool(std::cin >> config.hbm.bytes_per_ns >> config.hbm.propagation >>
                         config.gpu_return.bytes_per_ns >> config.gpu_return.propagation >>
                         config.gpu_return.max_in_flight), "Missing QKV demand replay ports");
        }
        std::unique_ptr<SystemCDevice> device;
        if (route != Route::hbm) device = std::make_unique<SystemCDevice>();
        GpuReplaySupply supply(config, device.get(), route, layout.a_bytes(), layout.b_bytes(), {}, layout.c_bytes());
        auto geometry = a100_l2_geometry();
        const auto slice_timing = l2_slices(&geometry);
        Cache cache(a100_l2_bytes, hw.l2_lookup, hw.l2_rate, supply, demand, false, true,
                    geometry, a100_l2_peer_hit_cycles * 1000 / hw.sm_mhz, false, false, slice_timing);
        Replay replay(layout, hw, supply, cache, &trace);
        if (state == "warm") {
            if (route == Route::staged) {
                supply.prepare_weights(std::min(replica_bytes, layout.b_bytes()) / page_bytes, 0);
                supply.drain();
            }
            replay.prime_weights();
        }
        const auto initial_weights = cache.resident_bytes();
        const auto before = supply.counters();
        const double time = replay.run();
        supply.drain();
        const auto& gpu = replay.total;
        auto mem = supply.counters();
        mem.gpu_return -= before.gpu_return;
        mem.hbm_local_read -= before.hbm_local_read;
        mem.hbm_local_write -= before.hbm_local_write;
        mem.hbm_replica_read -= before.hbm_replica_read;
        mem.hbm_replica_write -= before.hbm_replica_write;
        mem.lhb_read -= before.lhb_read;
        mem.lhb_write -= before.lhb_write;
        mem.hbf_submitted -= before.hbf_submitted;
        mem.hbf_read_bytes -= before.hbf_read_bytes;
        mem.page_merges -= before.page_merges;
        require(gpu.misses == mem.gpu_return && gpu.output == mem.hbm_local_write &&
                mem.gpu_return == mem.hbm_local_read + mem.hbm_replica_read + mem.lhb_read,
                "QKV GPU and Hybrid counters disagree");
        require(bool(trace.flush()), "Could not write QKV events");
        std::cout << "route,cache,kernel_us,initial_weight_l2_bytes,a_read_bytes,b_read_bytes,c_write_bytes,l2_hit_bytes,"
                     "l2_merged_bytes,l2_miss_bytes,hbm_local_read,hbm_local_write,hbm_replica_read,"
                     "hbm_replica_write,lhb_read,lhb_write,hbf_pages,hbf_bytes,page_merges";
        if (demand) std::cout << ",l2_request_sectors,l2_lookup_miss_sectors,l2_new_hbm_sectors";
        std::cout << ",l2_remote_hit_sectors,l2_capacity_bytes,l2_replication";
        std::cout << '\n' << argv[1] << ',' << state << ',' << std::setprecision(13) << time / 1000
                  << ',' << initial_weights << ',' << gpu.activation << ',' << gpu.weights << ',' << gpu.output << ',' << gpu.hit
                  << ',' << gpu.merged << ',' << gpu.misses << ',' << mem.hbm_local_read
                  << ',' << mem.hbm_local_write << ',' << mem.hbm_replica_read << ',' << mem.hbm_replica_write
                  << ',' << mem.lhb_read << ',' << mem.lhb_write << ',' << mem.hbf_submitted
                  << ',' << mem.hbf_read_bytes << ',' << mem.page_merges;
        if (demand) std::cout << ',' << gpu.request_sectors << ',' << gpu.lookup_miss_sectors << ',' << gpu.new_hbm_sectors;
        std::cout << ',' << gpu.remote_hit_sectors << ',' << cache.capacity_bytes() << ",peer-hits\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
