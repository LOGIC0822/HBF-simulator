// v5 executes a sequence of bound kernel graphs on one device timeline.
// Legacy single-plan inputs share the same issue, compute and memory paths.
// Only the graph is shared. Each output tile owns its dependency counters and
// each (x,y,z) CTA owns one SM slot until its final operation retires.
#include "gpu_l2.hpp"
#include "v5_pipeline.hpp"
#include "v5_kv_writeback.hpp"
#include "systemc_device.hpp"
#include <systemc>
#include <fstream>
#include <iostream>
#include <map>
#include <unordered_map>
#include <string>

namespace {
using namespace hbf_hybrid;
using U = std::uint64_t;
using Offsets = std::array<Address, 3>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Settings {
    Config memory{};
    KvLayout kv;
    GpuL2SliceTiming slices{};
    GpuMemoryIssueConfig issue{};
    U hz, l2_capacity;
    double lookup, l2_rate, remote_ns;
    unsigned residency, tensor, scalar, repeats, logged;
    Route route;
    // A, B and C have distinct virtual address intervals, shared across passes.
    Offsets base{}, bytes{};
    bool session=false, service=false, extended=false, budgets=false;
    unsigned write_back=0, dot_rate=0, panel_cycles=0;
    unsigned direction_run=0, entry_ns=0, merge_limit=0, special_rate=0, special_latency=0,
             shuffle_latency=0, barrier_fixed=0, barrier_warp=0, smem_rate=0, ldsm_latency=0;
    Address arena=0, direct_end=0;

    explicit Settings(std::istream& in) {
        std::string schema, path;
        in >> schema >> path >> repeats >> logged;
        budgets=schema=="v5-worker-7" || schema=="v5-worker-8" || schema=="v5-worker-9";
        extended=budgets || schema=="v5-worker-6";
        const bool partitioned=extended || schema=="v5-worker-5";
        service=partitioned || schema=="v5-worker-4";
        session=service || schema=="v5-worker-3";
        check((session || schema == "v5-worker-1" || schema == "v5-worker-2") && repeats && (path=="local" || path=="direct" || path=="staged"),
              "bad plan header");
        route = path=="local" ? Route::hbm : path=="direct" ? Route::direct : Route::staged;
        if (session) {
            // Immutable HBF pages occupy a prefix of the virtual arena.
            in >> bytes[1] >> arena;
            direct_end=route==Route::direct ? bytes[1] : 0;
            if (partitioned) {
                in >> direct_end;
                check(direct_end<=bytes[1] && direct_end%page_bytes==0 &&
                      (route==Route::direct)==bool(direct_end), "invalid HBF route boundary");
            }
            if (service) {
                in >> direction_run >> entry_ns >> merge_limit >> special_rate >> special_latency >>
                      shuffle_latency >> barrier_fixed >> barrier_warp >> smem_rate >> ldsm_latency;
                check(in && merge_limit<=page_bytes && special_rate && smem_rate,"invalid service profile");
            }
            if (extended) {
                in >> write_back >> dot_rate >> panel_cycles;
                check(in && write_back<=1 && panel_cycles<=65536, "invalid replay policy");
            }
            check(arena && arena<no_deadline && bytes[1]<arena && bytes[1]%page_bytes==0 &&
                  (route==Route::hbm)==(!bytes[1]),"invalid session address space");
        } else {
            for (unsigned i=0; i<3; ++i) in >> base[i] >> bytes[i];
            check(base[1]==0 && bytes[1] && bytes[1]<=base[0] && bytes[0] && base[0]<base[2] &&
              bytes[0]<=base[2]-base[0] && bytes[2] && base[2]<no_deadline-bytes[2] &&
              (route==Route::hbm || !(bytes[1]%page_bytes)), "invalid allocation");
            arena=base[2]+bytes[2];
        }
        unsigned gap, peer;
        in >> issue.sms >> hz >> residency >> tensor >> scalar >> issue.stream_credits >> issue.sm_credits
           >> gap >> issue.packet_bytes >> peer;
        check(issue.sms && hz && residency && tensor && scalar && issue.packet_bytes, "invalid GPU");
        check(dot_rate<=tensor,"effective shared dot rate exceeds peak");
        issue.stream_gap = issue.sm_gap = cycle_time(gap,hz);
        remote_ns = double(cycle_time(peer,hz)) / fs_per_ns;
        in >> l2_capacity >> lookup >> l2_rate >> slices.fills_per_slice >> slices.readers_per_fill
           >> slices.descriptors_per_slice;
        slices.independent_return = true;
        slices.timed_stores = write_back;
        auto port = [&]() {
            PortTiming p{};
            double ns;
            in >> p.bytes_per_ns >> ns >> p.max_in_flight;
            p.propagation = GpuReplaySupply::ticks(ns);
            return p;
        };
        memory.hbm = port();
        HbmChannelConfig channels{};
        double rw, wr;
        in >> channels.groups >> channels.stripe_bytes >> channels.service_quantum_bytes
           >> channels.queue_entries_per_direction >> rw >> wr;
        if (session || schema=="v5-worker-2") {
            std::string mapping;
            in >> mapping >> slices.fill_bytes_per_slice;
            check(mapping=="linear" || mapping=="xor","unknown HBM group mapping");
            channels.xor_stripes = mapping=="xor";
        }
        channels.read_to_write = GpuReplaySupply::ticks(rw);
        channels.write_to_read = GpuReplaySupply::ticks(wr);
        channels.direction_run_grants=direction_run;
        check(!direction_run || direction_run<=channels.queue_entries_per_direction,
              "direction batch exceeds queue depth");
        memory.hbm_channels = channels;
        memory.gpu_return = port();
        memory.hbf_return = port();
        memory.rx = port();
        memory.sram = port();
        in >> memory.device_credits >> memory.rx_capacity >> memory.address_receive_bytes
           >> memory.address_l2_fill_bytes >> memory.lhb_capacity;
        memory.sdk_accept_before_eviction = true;
        memory.batch_service = true;
        memory.hbm_local_bytes = arena;
        // HBF 源页只占虚拟地址。HBM 本地地址窗口和副本预留分别受物理容量约束。
        memory.hbm_local_reserved = arena - (route==Route::hbm ? 0 : bytes[1]);
        if (budgets) {
            in >> memory.max_replica_bytes >> memory.hbm_capacity >> memory.sram_capacity;
            check(in && !(memory.max_replica_bytes%page_bytes) && !(memory.lhb_capacity%page_bytes)
                  && memory.lhb_capacity<=memory.sram_capacity
                  && memory.rx_capacity<=memory.sram_capacity-memory.lhb_capacity,
                  "invalid physical memory budgets");
            check(!direct_end || memory.lhb_capacity>=page_bytes, "Direct needs a free LHB page");
            check(direct_end==bytes[1] || (memory.max_replica_bytes>=page_bytes
                  && memory.rx_capacity>=page_bytes), "Staged needs a replica and an RX page");
            if (schema=="v5-worker-8" || schema=="v5-worker-9") kv.read(in,memory,bytes[1],arena);
            if (schema=="v5-worker-9") kv.options(in,memory);
            const auto local=*memory.hbm_local_reserved;
            check(local<=memory.hbm_capacity && memory.max_replica_bytes<=memory.hbm_capacity-local,
                  "invalid physical memory budgets");
        } else {
            memory.max_replica_bytes = memory.lhb_capacity;
            memory.sram_capacity = memory.rx_capacity + memory.lhb_capacity;
            check(*memory.hbm_local_reserved<=no_deadline-memory.max_replica_bytes,"HBM capacity overflow");
            memory.hbm_capacity = *memory.hbm_local_reserved + memory.max_replica_bytes;
        }
    }
};

struct Op {
    std::string kind;
    std::string tensor;
    unsigned shift=0;
    U allocation=0;
    unsigned z, pending;
    U work, version, bytes = 0;
    Time sfu=0, tree=0, ldsm=0, stage=0;
    unsigned panels=0;
    Time dot_cycles=0, dependency=0;
    Address frame_bytes=0;
    bool merge=false;
    std::vector<GpuAccess> runs;
    std::vector<unsigned> successors;
};

struct Plan {
    struct View { Address base, bytes; U allocation; bool writable; };
    std::string name;
    std::map<std::string,View> views;
    // A variable graph uses one unshifted op array. Each z is an
    // independent CTA with its own operation list, SM slot and ready edges.
    bool variable=false, transfer=false;
    unsigned slots;
    // Optional fourth translation for the 32-bit Split-K semaphore of
    // each output tile. All z contributors share that physical word.
    std::vector<std::array<Address,4>> shifts;
    std::vector<Op> ops;
    std::map<Address,Address> kv_bytes;
    // 只为 M 尾块准备另一份有效地址。依赖、分区和计算图仍共用同一份。
    struct Edge {
        U bytes=0;
        std::vector<GpuAccess> runs;
    };
    std::vector<Edge> edge;
    Address last_a=0;
    const Edge* partial(unsigned tile,unsigned i) const {
        if (edge.empty() || shifts[tile][0]!=last_a) return nullptr;
        return ops[i].shift==0 || ops[i].shift==2 ? &edge[i] : nullptr;
    }
    std::vector<std::vector<unsigned>> by_z;

    // Prove disjoint accesses once on the shared tile, then prove disjoint
    // translated tile envelopes. A second launch may read warm lines.
    bool single_use_weights(const Settings& s) const {
        if ((!s.session && s.repeats!=1) || s.issue.packet_bytes<128) return false;
        std::vector<std::pair<Address,Address>> spans;
        for (const auto& op:ops) if (op.tensor=="B") for (const auto& a:op.runs) {
            if (a.address%32 || a.span_bytes%32 || a.span_bytes>128 ||
                (a.spans>1 && (a.stride%128 || a.stride<=a.span_bytes)) ||
                a.address%128+a.span_bytes>128) return false;
            for (unsigned i=0;i<a.spans;++i) {
                auto begin=a.address+i*a.stride;
                spans.emplace_back(begin,begin+a.span_bytes);
            }
        }
        if (spans.empty()) return false;
        std::sort(spans.begin(),spans.end());
        for (unsigned i=1;i<spans.size();++i)
            if (spans[i].first<spans[i-1].second) return false;
        std::vector<Address> bases;
        for (auto& row:shifts) {
            if (row[1]%128) return false;
            bases.push_back(row[1]);
        }
        std::sort(bases.begin(),bases.end());
        const auto extent=spans.back().second-spans.front().first;
        for (unsigned i=1;i<bases.size();++i)
            if (bases[i]-bases[i-1]<extent) return false;
        return true;
    }

    // A full line may share one state only when every request to this
    // immutable operand visits a complete line, including later launches.
    bool whole_lines(const Settings& s,unsigned t) const {
        const auto& v=views.at(std::string(1,char('A'+t)));
        if (s.issue.packet_bytes<128 || v.base%128 || v.bytes%128) return false;
        for (auto& row:shifts) if (row[t]%128) return false;
        for (const auto& op:ops) if (op.tensor.at(0)=='A'+t) for (const auto& a:op.runs)
            if (op.kind!="LOAD" || a.span_bytes!=128 || a.address%128 ||
                a.stride%128 || (a.spans>1 && a.stride<=128)) return false;
        return true;
    }

    void prepare_cache(const Settings& s,GpuL2& l2,bool exclusive=true) const {
        for (const auto& [_,v]:views)
            if (v.base>=s.bytes[1]) l2.prepare_view(v.base,v.bytes);
        if (variable || !exclusive) return;
        // A may be the output of an earlier kernel. Only this launch has
        // to read it exclusively, and all address aliases must be excluded.
        for (unsigned t:{1u,0u}) {
            const std::string name(1,char('A'+t));
            const auto& x=views.at(name);
            if (x.base<s.bytes[1] || (t==1 && x.writable)) continue;
            const auto overlap=[&](const auto& item) {
                const auto& [key,v]=item;
                return key!=name && x.base<v.base+v.bytes && v.base<x.base+x.bytes;
            };
            if (std::any_of(views.begin(),views.end(),overlap)) continue;
            const bool single=t==1 && single_use_weights(s);
            if (single || whole_lines(s,t)) l2.begin_read_pass(x.base,x.bytes,single);
        }
    }

    Plan(std::istream& in, const Settings& s) : slots(s.residency) {
        bool sm_frames=false, masked=false;
        if (s.session) {
            unsigned n;
            std::string form;
            in>>name>>form>>slots>>n;
            sm_frames=s.extended && form=="variable_sm_stack";
            masked=s.extended && form=="masked";
            check((form=="regular" || masked || form=="variable" || sm_frames || form=="transfer") && slots && n,"invalid kernel");
            transfer=form=="transfer";
            variable=form=="variable" || sm_frames || transfer;
            for (unsigned i=0;i<n;++i) {
                std::string key;
                View v{};
                in>>key>>v.base>>v.bytes>>v.allocation>>v.writable;
                check(key!="-" && v.bytes && v.allocation && v.base<s.arena && v.bytes<=s.arena-v.base &&
                      (v.base>=s.bytes[1] || (!v.writable && v.bytes<=s.bytes[1]-v.base)) &&
                      views.emplace(key,v).second,"invalid kernel buffer");
            }
        } else {
            for (unsigned t=0;t<3;++t)
                views.emplace(std::string(1,char('A'+t)),View{s.base[t],s.bytes[t],t+1,t==2});
        }
        U m=0,bm=0,bn=0,pa=0,pc=0;
        if (masked) {
            in>>m>>bm>>bn;
            check(in && m && bm && bn && m%bm && bm<=4096 && bn<=4096 &&
                  views.at("A").bytes%m==0 && views.at("C").bytes%m==0, "invalid masked rows");
            pa=views.at("A").bytes/m;
            pc=views.at("C").bytes/m;
            check(pa && pc && !(pa%2) && !(pc%(2*bn)) && pa<=UINT32_MAX && pc<=UINT32_MAX &&
                  views.at("B").bytes==(pc/2)*pa,"invalid masked GEMM dimensions");
            last_a=(m-m%bm)*pa;
        }
        unsigned tiles, depth, count;
        in >> tiles >> depth >> count;
        check(tiles && depth && count && U(tiles)*depth<=UINT32_MAX, "empty or oversized launch");
        check(!variable || tiles==1,"unexpected translation of a variable graph");
        if (sm_frames) {
            check(slots==1 && views.count("cta_stack"), "SM stack requires a single resident CTA and a local frame");
            const auto& v=views.at("cta_stack");
            check(v.writable && v.base%l2_sector_bytes==0 && v.bytes%depth==0 &&
                  (v.bytes/depth)%l2_sector_bytes==0, "invalid SM stack geometry");
        }
        if (masked) {
            check(tiles==(1+(m-1)/bm)*(pc/(2*bn)), "incomplete masked grid");
            edge.resize(count);
        }
        shifts.resize(tiles);
        by_z.resize(depth);
        const bool flags = !variable && views.count("S");
        if (flags) {
            const auto& v=views.at("S");
            check(s.extended && depth>1 && v.writable && v.base%4==0 && v.bytes==4ULL*tiles,
                  "invalid Split-K semaphore buffer");
        }
        std::vector<bool> assigned(flags ? tiles : 0);
        std::vector<bool> covered(masked ? tiles : 0);
        std::array<Address,4> highest{};
        for (auto& row: shifts) {
            for (unsigned t=0; t<3; ++t) {
                in >> row[t];
                check(variable ? !row[t] : row[t]<views.at(std::string(1,char('A'+t))).bytes,
                      "tile offset outside allocation");
                highest[t] = std::max(highest[t],row[t]);
            }
            if (masked) {
                const auto i=row[0]/pa, j=row[1]/pa;
                const auto key=(i/bm)*(pc/(2*bn))+j/bn;
                check(row[0]%pa==0 && row[1]%pa==0 && !(i%bm) && !(j%bn) && row[2]==i*pc+j*2 &&
                      key<tiles && !covered[key], "invalid masked tile translation");
                covered[key]=true;
            }
            if (flags) {
                in >> row[3];
                check(in && row[3]%4==0 && row[3]/4<tiles && !assigned[row[3]/4],
                      "invalid or aliased semaphore translation");
                assigned[row[3]/4]=true;
                highest[3]=std::max(highest[3],row[3]);
            }
        }
        ops.resize(count);
        for (unsigned i=0; i<count; ++i) {
            auto& op = ops[i];
            unsigned nr;
            in >> op.z >> op.kind >> op.tensor >> op.version >> op.work >> op.pending >> nr;
            if (s.service && variable && !nr) {
                unsigned special,width,across,warps,ld,st,panels;
                in >> special >> width >> across >> warps >> ld >> st >> panels;
                check(in && warps && warps<=32 && across && across<=warps && special<=1 &&
                      (!special || op.kind=="ELEMENTWISE") &&
                      (!width || op.kind=="REDUCE") &&
                      ((!ld && !st && !panels) || (op.kind=="MATMUL" && ld && panels && panels<=ld)),
                      "invalid SM service descriptor");
                if (special) op.sfu=std::max<Time>(s.special_latency,resource_cycles(op.work,s.special_rate));
                const Time barrier=s.barrier_fixed+s.barrier_warp*warps;
                if (width) {
                    // After register-local work, combine lanes and then warp partials.
                    for (unsigned lanes=std::min(width,32u);lanes>1;lanes=(lanes+1)/2)
                        op.tree+=s.shuffle_latency;
                    if (across>1) {
                        op.tree+=2*barrier;
                        for (;across>1;across=(across+1)/2) op.tree+=s.shuffle_latency;
                    }
                }
                if (ld) {
                    op.ldsm=resource_cycles(ld,s.smem_rate);
                    op.stage=resource_cycles(st,s.smem_rate)+barrier;
                    op.panels=panels;
                    // Only dots with explicit shared operands have a fragment
                    // schedule. Throughput and same-CTA latency overlap.
                    if (s.dot_rate) op.dot_cycles=resource_cycles(op.work,s.dot_rate);
                    op.dependency=Time(panels)*s.panel_cycles;
                }
            }
            check(op.z<depth && (!i || op.z>=ops[i-1].z), "invalid partition order");
            by_z[op.z].push_back(i);
            for (unsigned j=0; j<op.pending; ++j) {
                unsigned d;
                in >> d;
                check(d<i && (!variable || ops[d].z==op.z), "noncausal edge");
                ops[d].successors.push_back(i);
            }
            if (!nr) {
                check(op.tensor=="-" && op.work && (op.kind=="MATMUL" || op.kind=="ELEMENTWISE" ||
                      (variable && op.kind=="REDUCE")),
                      "invalid computation");
                continue;
            }
            const auto& v=views.at(op.tensor);
            check(!op.work && (op.kind=="LOAD" || (op.kind=="STORE" && v.writable)),
                  "invalid memory event");
            if (flags && op.tensor=="S") {
                check(nr==1,"non-scalar semaphore access");
                op.shift=3;
            } else if (!variable) {
                check(op.tensor.size()==1 && op.tensor[0]>='A' && op.tensor[0]<='C',"invalid GEMM operand");
                op.shift=op.tensor[0]-'A';
            }
            op.allocation=v.allocation;
            op.merge=s.service && variable && !v.writable && v.bytes<=s.merge_limit;
            const auto limit=v.base+v.bytes-highest[op.shift];
            for (unsigned j=0; j<nr; ++j) {
                GpuAccess a{};
                check(v.base>=s.direct_end || v.bytes<=s.direct_end-v.base,"view crosses HBF routes");
                // Only session headers encode HBF prefixes. In a single
                // GEMM, bytes[1] is B's size even when B is entirely local.
                if (s.session)
                    a.route = v.base<s.direct_end ? Route::direct :
                              v.base<s.bytes[1] ? Route::staged : Route::hbm;
                else
                    a.route = op.shift==1 ? s.route : Route::hbm;
                in >> a.address >> a.span_bytes >> a.spans >> a.stride;
                check(a.valid() && a.address>=v.base, "invalid strided address");
                const auto end=a.address+(a.spans-1)*a.stride+a.span_bytes;
                if (masked && (op.shift==0 || op.shift==2)) {
                    // A 和 C 按行裁剪。禁止把跨列或跨行的非法地址当作尾块屏蔽。
                    const U pitch=op.shift==0 ? pa : pc;
                    const U width=op.shift==0 ? pa : bn*2;
                    const auto offset=a.address-v.base;
                    check(end-v.base<=bm*pitch && offset%pitch+a.span_bytes<=width &&
                          (a.spans==1 || a.stride%pitch==0), "invalid masked row span");
                    const U extent=(m%bm)*pitch;
                    if (offset<extent) {
                        auto clip=a;
                        if (clip.spans>1)
                            clip.spans=std::min<U>(clip.spans,1+(extent-1-offset)/clip.stride);
                        edge[i].runs.push_back(clip);
                        edge[i].bytes+=clip.bytes();
                    }
                } else check(end<=limit, "invalid strided address");
                if (op.shift==3)
                    check(a.address==v.base && a.spans==1 && a.span_bytes==4,"bad semaphore word");
                if (sm_frames && op.tensor=="cta_stack") {
                    // Keep the logical per-CTA frame in the IR. Select its
                    // physical backing only once the dispatcher assigns an SM.
                    op.frame_bytes=v.bytes/depth;
                    const auto offset=op.frame_bytes*op.z;
                    const auto base=v.base+offset;
                    check(a.address>=base &&
                          a.address+(a.spans-1)*a.stride+a.span_bytes<=base+op.frame_bytes,
                          "stack access outside CTA frame");
                    a.address-=offset;
                }
                op.runs.push_back(a);
                op.bytes += a.bytes();
            }
        }
        for (auto& ids: by_z) check(!ids.empty(), "empty partition");

    }
};

struct Node {
    unsigned pending=0, fragments=0;
    bool issued=false, done=false;
    Time ready=0, start=0, tail=0;
};

struct Cta {
    unsigned sm=0, remaining=0;
    bool active=false;
    std::array<ComputePipeline::Cursor,2> cursors{};
    ComputePipeline::Cursor& cursor(SmEngine engine) { return cursors[engine==SmEngine::tensor]; }
};

class Launch {
    friend class ConcurrentGrid;
    std::vector<SmService>* shared=nullptr;
    bool isolated=false;
    std::function<void(unsigned)> release;
    SmService& port(unsigned sm) { return shared?shared->at(sm):sms[sm]; }
    const Settings& s;
    const Plan& p;
    GpuReplaySupply& supply;
    GpuL2& l2;
    std::vector<SmService> sms;
    // Same-SM fan-out is restricted to immutable, exactly equal spans.
    // Remove the flight before waking any dependent operation.
    struct ReadyRef { unsigned tile,op; };
    using SpanKey=std::array<U,5>;
    std::map<SpanKey,std::vector<ReadyRef>> broadcasts;
    std::vector<Cta> ctas;
    ComputePipeline pipe;
    std::vector<unsigned> residents;
    U publishes=0, synchronized=0, folded=0, inline_wakes=0;
    std::vector<std::vector<Node>> states;
    std::vector<unsigned> tile_retired;
    std::deque<unsigned> free_slots;
    unsigned pass, next=0, retired=0;
    Time origin, finish=0;
    std::ostream& trace;

    // One wakeup per causally contiguous batch. A freed slot is refilled
    // immediately: a slow CTA never holds up the rest of the wave.
    struct Ready { unsigned tile, op; };
    struct Batch {
        Ready first{};
        std::vector<Ready> tail;
        bool empty=true;
        void add(Ready r) {
            if (empty) { first=r; empty=false; }
            else tail.push_back(r);
        }
    };
    U batches=0, widest=0;

    void dispatch(Batch& batch) {
        while (next<ctas.size() && !free_slots.empty()) {
            if (!next) first_admit=supply.now_fs();
            const unsigned id=next++, tile=id%states.size(), z=id/states.size();
            auto& cta=ctas[id];
            cta={free_slots.front(), unsigned(p.by_z[z].size()), true};
            free_slots.pop_front();
            ++residents[cta.sm];
            auto& row=states[tile];
            if (!z) {
                row.resize(p.ops.size());
                for (unsigned i=0; i<row.size(); ++i) row[i].pending=p.ops[i].pending;
            }
            for (auto i:p.by_z[z]) if (!row[i].pending) eligible(batch,tile,i);
        }
    }

    void eligible(Batch& batch,unsigned tile, unsigned i) {
        const auto id = p.ops[i].z*states.size()+tile;
        if (!ctas[id].active) return;  // A prior C store may finish before this z is resident.
        auto& state=states[tile][i];
        check(!state.pending && !state.issued, "duplicate or premature issue");
        state.issued=true;
        state.ready=supply.now_fs();
        batch.add({tile,i});
    }

    // Only adjacent grants with identical stage and completion timestamps
    // can share one publication. Never gather across a memory operation.
    struct Releases {
        Ready first{};
        Time end=0;
        std::vector<unsigned> others;
    };

    void flush(Releases& r) {
        if (!r.end) return;
        ++publishes;
        if (r.others.empty()) {
            supply.schedule_fs(r.end,EventPhase::publish,[this,task=r.first] {
                complete(task.tile,task.op,true);
            });
        } else {
            synchronized+=r.others.size();
            supply.schedule_fs(r.end,EventPhase::publish,[this,task=r.first,others=std::move(r.others)] {
                // Publish in the original order, then arbitrate the members
                // that actually became ready. Stalled members rejoin only
                // on their own input callback. No implicit wave barrier.
                Batch batch;
                retire_node(task.tile,task.op,batch);
                for (auto tile:others) retire_node(tile,task.op,batch);
                wake(std::move(batch),true);
            });
        }
        r={};
    }

    void issue_batch(const Batch& batch) {
        Releases r;
        issue(batch.first,r,batch.tail.empty());
        for (auto task:batch.tail) issue(task,r,false);
        flush(r);
    }

    void wake(Batch batch, bool last_publish=false) {
        if (batch.empty) return;
        ++batches;
        widest=std::max<U>(widest,1+batch.tail.size());
        if (last_publish && supply.enter_idle_arbitration()) {
            ++inline_wakes;
            issue_batch(batch);
        } else if (batch.tail.empty()) {
            supply.schedule_fs(supply.now_fs(),EventPhase::arbitrate,[this,first=batch.first] {
                Releases r;
                issue(first,r,true);
                flush(r);
            });
        } else {
            supply.schedule_fs(supply.now_fs(),EventPhase::arbitrate,
                [this,b=std::move(batch)] { issue_batch(b); });
        }
    }

    void compute(Ready task,Cta& cta,Node& node,Releases& r,bool alone) {
        const auto i=task.op;
        const auto& step=pipe.step(i);
        auto& cursor=cta.cursor(step.engine);
        const auto now=supply.now_fs();
        Time end;
        if (!cursor.group) {
            // Other SM residents can become ready before our next issue.
            // Do not pre-book their service. A tail SM can regain exclusivity.
            const bool exclusive=!shared && residents[cta.sm]==1 &&
                                 (p.slots==1 || next==ctas.size());
            node.start=pipe.begin(cursor,port(cta.sm),i,now,exclusive,
                [&](unsigned j) { return states[task.tile][j].pending; });
            end=std::max(cursor.end(),node.tail);
            if (const auto dep=p.ops[i].dependency) {
                check(!cursor.group,"cannot fold a dependent dot");
                end=std::max(end,add_time(node.start,cycle_time(dep,s.hz)));
            }
        } else {
            check(cursor.op()==i && cursor.position>0,"out-of-order pipeline issue");
            node.start=cursor.start();
            check(node.start==now,"unexpected delay inside a reserved compute segment");
            end=cursor.end();
        }
        ++pipe.stats.compute;
        special_cycles+=p.ops[i].sfu;
        tree_cycles+=p.ops[i].tree;
        (step.engine==SmEngine::tensor?flops:adds)+=p.ops[i].work;

        // Elide internal accumulator boundaries only until the first external
        // observation. An earlier queued event could change equal-tick order.
        if (alone && cursor.group && (p.variable ? p.ops[i].z : task.tile)>=s.logged) {
            const auto& windows=cursor.group->windows;
            auto pos=cursor.position;
            while (pos+1<windows.size() && pipe.step(task.op).silent && supply.quiet_through(end)) {
                const auto& endpoint=windows[++pos];
                task.op=endpoint.op;
                end=add_time(cursor.begin,endpoint.end);
            }
        }
        if (r.end && (r.end!=end || r.first.op!=task.op)) flush(r);
        if (!r.end) { r.first=task; r.end=end; }
        else r.others.push_back(task.tile);
    }

    void issue(Ready task,Releases& r,bool alone) {
        const unsigned tile=task.tile, i=task.op;
        const auto id=p.ops[i].z*states.size()+tile;
        const auto& op=p.ops[i];
        auto& node=states[tile][i];
        const unsigned sm=ctas[id].sm;
        node.start=supply.now_fs();
        if (op.ldsm) {
            // Stage once on the SM shared-memory service. The first K fragment
            // releases MMA; the last fragment still bounds accumulator readiness.
            flush(r);
            const auto data=port(sm).reserve(SmEngine::shared,supply.now_fs(),op.stage+op.ldsm,s.hz);
            const auto first=op.stage+resource_cycles(op.ldsm,op.panels)+s.ldsm_latency;
            const auto tail=s.ldsm_latency+resource_cycles(pipe.step(i).cycles,op.panels);
            node.tail=add_time(data.end,cycle_time(tail,s.hz));
            shared_cycles+=op.stage+op.ldsm;
            supply.schedule_fs(add_time(data.begin,cycle_time(first,s.hz)),EventPhase::arbitrate,
                [this,task,id] {
                    Releases done;
                    compute(task,ctas[id],states[task.tile][task.op],done,true);
                    flush(done);
                });
            return;
        }
        if (op.runs.empty()) return compute(task,ctas[id],node,r,alone);
        flush(r);
        const unsigned t=op.shift;
        const auto* edge=p.partial(tile,i);
        const auto& runs=edge ? edge->runs : op.runs;
        // 全部被屏蔽的读写仍传递原图依赖，不产生访存或在途信用。
        if (runs.empty()) return complete(tile,i);
        node.fragments=runs.size();
        (op.kind=="LOAD"?reads:writes)+=edge ? edge->bytes : op.bytes;
        auto returned=[this,tile,i](double) { deliver(tile,i); };
        if (op.frame_bytes) check(sm<p.by_z.size(),"SM stack exceeds logical allocation");
        for (auto a:runs) {
            a.address+=p.shifts[tile][t]+op.frame_bytes*sm;
            const U issuer=(shared ? (U(pass+1)<<32) : 0) | (U(id)+1);
            a.issue_source=GpuIssueSource{sm,issuer,false};
            a.identity={issuer,i+1,op.allocation,op.version};
            if (op.kind=="LOAD") {
                if (op.merge && a.spans==1) {
                    const SpanKey key{sm,op.allocation,op.version,a.address,a.span_bytes};
                    auto [it,first]=broadcasts.try_emplace(key);
                    it->second.push_back({tile,i});
                    if (!first) {
                        broadcast_bytes+=a.span_bytes;
                        continue;
                    }
                    l2.read(a,false,stats,[this,key](double) {
                        auto waiters=broadcasts.extract(key);
                        check(!waiters.empty(),"missing SM fan-out");
                        for (auto target:waiters.mapped()) deliver(target.tile,target.op);
                    },1,l2.requester_partition(sm));
                } else {
                    l2.read(a,!p.variable && t==1,stats,returned,1,l2.requester_partition(sm));
                }
            } else {
                l2.gpu_write(a,[returned](double at,bool ok) {
                    check(ok,"GPU store failed");
                    returned(at);
                });
            }
        }
    }

    void deliver(unsigned tile,unsigned i) {
        auto& pending=states[tile][i].fragments;
        check(pending>0,"duplicate operand completion");
        if (!--pending) complete(tile,i);
    }

    void complete(unsigned tile, unsigned i, bool last_publish=false) {
        Batch batch;
        retire_node(tile,i,batch);
        wake(std::move(batch),last_publish);
    }

    void retire_node(unsigned tile, unsigned i, Batch& batch) {
        const auto& op=p.ops[i];
        auto& node=states[tile][i];
        const auto id=op.z*states.size()+tile;
        auto& cta=ctas[id];
        if (op.runs.empty()) {
            const auto engine=pipe.step(i).engine;
            auto& cursor=cta.cursor(engine);
            if (cursor.group) {
                while (cursor.op()!=i) {
                    const unsigned inner=cursor.op();
                    auto& before=states[tile][inner];
                    check(pipe.step(inner).silent && before.issued && !before.done &&
                          cursor.position+1<cursor.group->windows.size(),"visible operation inside a fold");
                    before.done=true;
                    ++events;
                    ++folded;
                    --cta.remaining;
                    const auto ready=cursor.end();
                    ComputePipeline::advance(cursor);
                    auto& after=states[tile][cursor.op()];
                    check(after.pending==1 && !after.issued,"unresolved folded input");
                    after.pending=0;
                    after.issued=true;
                    after.start=after.ready=ready;
                    ++pipe.stats.compute;
                    tree_cycles+=p.ops[cursor.op()].tree;
                    (engine==SmEngine::tensor?flops:adds)+=p.ops[cursor.op()].work;
                }
                check(cursor.end()==supply.now_fs(),"wrong compute release boundary");
                ComputePipeline::advance(cursor);
            }
        }
        check(cta.active && !node.done && !node.fragments && node.issued && supply.now_fs()>=node.start,
              "invalid event completion");
        node.done=true;
        ++events;
        if ((p.variable ? op.z : tile)<s.logged) {
            const auto* edge=p.partial(tile,i);
            const auto& runs=edge ? edge->runs : op.runs;
            const auto first=runs.empty()?0:runs.front().address+p.shifts[tile][op.shift]+op.frame_bytes*cta.sm;
            trace<<pass<<','<<tile<<','<<op.z<<','<<cta.sm<<','<<i<<','<<op.kind<<','<<op.tensor<<','
                 <<op.version<<','<<first<<','<<(edge ? edge->bytes : op.bytes)<<','<<op.work<<','<<node.ready-origin<<','
                 <<node.start-origin<<','<<supply.now_fs()-origin<<'\n';
        }
        for (auto j:op.successors) {
            auto& pending=states[tile][j].pending;
            check(pending>0, "dependency count underflow");
            if (!--pending) eligible(batch,tile,j);
        }
        if (!--cta.remaining) {
            check(!cta.cursors[0].group && !cta.cursors[1].group,"retiring a live pipeline");
            cta.active=false;
            --residents[cta.sm];
            ++retired;
            finish=supply.now_fs();
            if (writer && retired==ctas.size() && !p.kv_bytes.empty())
                writer->produced(p.kv_bytes,l2,supply);
            if (++tile_retired[tile]==p.by_z.size()) std::vector<Node>().swap(states[tile]);
            if (shared) release(cta.sm);
            else {
                free_slots.push_back(cta.sm);
                dispatch(batch);
            }
        }
    }

public:
    KvWriteback* writer=nullptr;
    Time ready_at() const { return origin; }
    Time first_admit=no_deadline;
    Time completed() const { return finish; }
    GpuCacheStats stats{};
    U reads=0, writes=0, events=0, flops=0, adds=0;
    U broadcast_bytes=0,shared_cycles=0,special_cycles=0,tree_cycles=0;

    Launch(const Settings& s,const Plan& p,GpuReplaySupply& supply,GpuL2& l2,unsigned pass,std::ostream& trace)
        :s(s),p(p),supply(supply),l2(l2),sms(s.issue.sms),ctas(p.shifts.size()*p.by_z.size()),
         pipe(p,s.tensor,s.scalar,s.hz),residents(s.issue.sms),
         states(p.shifts.size()),tile_retired(p.shifts.size()),pass(pass),origin(supply.now_fs()),trace(trace) {}

    Time run() {
        for (unsigned slot=0;slot<p.slots;++slot)
            for (unsigned sm=0;sm<sms.size();++sm) free_slots.push_back(sm);
        auto start=[this] {
            Batch initial;
            dispatch(initial);
            wake(std::move(initial));
        };
        if (s.entry_ns && !p.transfer) supply.schedule_fs(add_time(origin,Time(s.entry_ns)*fs_per_ns),
                                         EventPhase::arbitrate,start);
        else start();
        if (writer) supply.drain_gpu([this]{return retired==ctas.size() && l2.gpu_idle();});
        else supply.drain();
        validate();
        return finish-origin;
    }

    void validate() const {
        std::cout << "pass=" << pass << " ready_nodes=" << events << " ready_batches=" << batches
                  << " max_ready_batch=" << widest << '\n';
        check(retired==ctas.size() && events==p.ops.size()*states.size() &&
              l2.memory_issue()->idle() && !l2.descriptors_in_use(), "incomplete launch or outstanding requests");
        check(broadcasts.empty() && stats.hit+stats.merged+stats.misses+broadcast_bytes==reads,
              "unaccounted GPU read or outstanding SM fan-out");
        const auto& a=pipe.stats;
        check(a.compute==a.grants-a.segments+a.staged_ops && a.compute==publishes+synchronized+folded,
              "pipeline accounting mismatch");
        std::cout<<"compute_ops="<<a.compute<<" sm_grants="<<a.grants<<" segments="<<a.segments
                 <<" segment_ops="<<a.staged_ops<<" group_joins="<<a.joined
                 <<" max_steps="<<a.max_steps<<" max_members="<<a.max_members
                 <<" dependency_cuts="<<a.dependency_cuts<<" shared_sm_grants="<<a.contention
                 <<" compute_publications="<<publishes<<" same_time_members="<<synchronized
                 <<" silent_steps="<<folded<<" inline_wakes="<<inline_wakes<<'\n';
    }
    // 物理资源的增量只能按整组结算。各核保留独立的逻辑计数和时间。
    void include(const Launch& b) {
        events+=b.events; reads+=b.reads; writes+=b.writes; flops+=b.flops; adds+=b.adds;
        broadcast_bytes+=b.broadcast_bytes; shared_cycles+=b.shared_cycles;
        special_cycles+=b.special_cycles; tree_cycles+=b.tree_cycles;
        stats.hit+=b.stats.hit; stats.merged+=b.stats.merged; stats.misses+=b.stats.misses;
        stats.request_sectors+=b.stats.request_sectors;
        stats.lookup_miss_sectors+=b.stats.lookup_miss_sectors;
        stats.new_hbm_sectors+=b.stats.new_hbm_sectors;
    }
};

// 同组 Kernel 各自保留 CTA 依赖，共用整张卡的 SM、发射端口和供数系统。
// 资源向量依次为 CTA、warp、寄存器、共享内存。只在 CTA 退役时归还。
class ConcurrentGrid {
    using Budget=std::array<U,4>;
    Budget limit{};
    std::vector<Budget> costs, used;
    std::vector<SmService> ports;
    std::vector<Launch*> kernels;
    std::vector<std::vector<unsigned>> residents;
    unsigned turn=0;
    // 图内只有依赖满足且到达提交时刻的内核才可申请 SM。
    std::vector<Time> offsets;
    std::vector<std::vector<unsigned>> consumers;
    std::vector<unsigned> pending;
    std::vector<bool> enabled;
    std::vector<std::vector<bool>> ancestors;
    Time start=0, entry_delay=0;

    void refill() {
        bool any;
        do {
            any=false;
            for (unsigned sm=0;sm<ports.size();++sm) any|=grant(sm);
            if (any) turn=(turn+1)%kernels.size();
        } while (any);
    }

    void activate(unsigned k) {
        auto& l=*kernels[k];
        check(!pending[k] && !enabled[k],"early or duplicate kernel admission");
        l.origin=std::max(add_time(start,offsets[k]),l.supply.now_fs());
        auto when=add_time(l.origin,l.p.transfer ? Time(0) : entry_delay);
        l.supply.schedule_fs(when,EventPhase::arbitrate,[this,k] {
            // 就绪后再判断冷热。前驱可能已逐出上轮残留的权重。
            auto& launch=*kernels[k];
            launch.p.prepare_cache(launch.s,launch.l2,launch.isolated);
            enabled[k]=true;
            refill();
        });
    }

public:
    bool ordered(unsigned a,unsigned b) const {
        return !ancestors.empty() && ancestors.at(b).at(a);
    }
    unsigned peak_blocks=0, peak_kernels=0;
    ConcurrentGrid(std::istream& in,unsigned sms,unsigned n,bool dag=false)
        : costs(n),used(sms),ports(sms),residents(sms,std::vector<unsigned>(n)),enabled(n,!dag) {
        for (auto& x:limit) { in>>x; check(in && x && x<=UINT32_MAX,"invalid SM limit"); }
        if (dag) {
            offsets.resize(n);
            pending.resize(n);
            consumers.resize(n);
            ancestors.assign(n,std::vector<bool>(n,false));
            for (unsigned k=0;k<n;++k) {
                in>>offsets[k]>>pending[k];
                check(in && offsets[k]<no_deadline && pending[k]<=k,"invalid kernel dependency count");
                unsigned prev=0;
                for (unsigned j=0;j<pending[k];++j) {
                    unsigned a=0;
                    in>>a;
                    check(in && a<k && (!j || prev<a),"non-topological kernel dependency");
                    prev=a;
                    consumers[a].push_back(k);
                    ancestors[k][a]=true;
                    for (unsigned i=0;i<a;++i)
                        if (ancestors[a][i]) ancestors[k][i]=true;
                }
            }
        }
        for (auto& r:costs) {
            r[0]=1;
            for (unsigned i=1;i<4;++i) {
                in>>r[i];
                check(in && r[i]<=limit[i] && (r[i] || i==3),"invalid CTA cost");
            }
        }
    }

    void attach(Launch& l) {
        auto k=kernels.size();
        const auto& r=costs.at(k);
        U slots=limit[0];
        for (unsigned i=1;i<4;++i) if (r[i]) slots=std::min(slots,limit[i]/r[i]);
        check((!l.p.transfer || !pending.empty()) && l.p.slots==slots, "invalid concurrent kernel occupancy");
        // 仅当图中其余节点都是该节点的祖先或后继时，整个执行区间
        // 才能独占读优化状态。无序分支仍逐扇区处理，不增加同步边。
        if (!ancestors.empty()) {
            l.isolated=true;
            for (unsigned i=0;i<costs.size();++i)
                if (i!=k && !ordered(i,k) && !ordered(k,i)) { l.isolated=false; break; }
        }
        l.shared=&ports;
        l.release=[this,k](unsigned sm) {
            check(residents[sm][k]>0,"unexpected CTA release");
            --residents[sm][k];
            for (unsigned i=0;i<4;++i) used[sm][i]-=costs[k][i];
            auto& done=*kernels[k];
            if (!pending.empty() && done.retired==done.ctas.size()) {
                enabled[k]=false;
                // 最后一个 CTA 退役，仅结束主机侧压缩，保留真实标签和 LRU。
                if (done.isolated) done.l2.end_read_pass();
                // 末个 CTA 的写回可见后释放后继。其他流的事务继续在途。
                for (auto dest:consumers[k]) {
                    check(pending[dest]>0,"duplicate kernel completion");
                    if (!--pending[dest]) activate(dest);
                }
            }
            while (grant(sm)) {}
        };
        kernels.push_back(&l);
    }

    bool grant(unsigned sm) {
        for (unsigned j=0;j<kernels.size();++j) {
            const unsigned k=(turn+j)%kernels.size();
            auto& l=*kernels[k];
            if (!enabled[k] || l.next==l.ctas.size()) continue;
            const auto& r=costs[k];
            bool fits=true;
            for (unsigned i=0;i<4;++i) if (used[sm][i]+r[i]>limit[i]) fits=false;
            if (!fits) continue;
            for (unsigned i=0;i<4;++i) used[sm][i]+=r[i];
            ++residents[sm][k];
            peak_blocks=std::max(peak_blocks,unsigned(used[sm][0]));
            unsigned active=0;
            for (auto x:residents[sm]) active+=bool(x);
            peak_kernels=std::max(peak_kernels,active);
            turn=(k+1)%kernels.size();
            l.free_slots.push_back(sm);
            Launch::Batch batch;
            l.dispatch(batch);
            l.wake(std::move(batch));
            return true;
        }
        return false;
    }

    void run(GpuReplaySupply& supply,Time entry) {
        // 首轮按 SM 轮转，后续优先检查刚释放的 SM，不为慢 CTA 设置整波屏障。
        if (pending.empty()) {
            supply.schedule_fs(add_time(supply.now_fs(),entry),EventPhase::arbitrate,[this] { refill(); });
        } else {
            start=supply.now_fs();
            entry_delay=entry;
            for (unsigned k=0;k<kernels.size();++k) if (!pending[k]) activate(k);
        }
        if (kernels.front()->writer) supply.drain_gpu([this]{
            return std::all_of(kernels.begin(),kernels.end(),
                               [](auto* k){return k->retired==k->ctas.size();}) && kernels.front()->l2.gpu_idle();
        });
        else supply.drain();
        for (const auto& r:used) check(r==Budget{},"SM capacity leak");
        for (auto* l:kernels) l->validate();
    }
};

// 共享 KV 视图允许非连续槽位。仅在两个无序节点的视图相交时展开，
// 并在 HBF 重映射之前检查实际地址。平移式 GEMM 和 SM 栈仍用完整视图。
using Intervals=std::vector<std::pair<Address,Address>>;
Intervals touched_ranges(const Plan& p,const std::string& key) {
    const auto& v=p.views.at(key);
    if (!p.variable || key=="cta_stack") return {{v.base,v.base+v.bytes}};
    Intervals spans;
    for (const auto& op:p.ops) if (op.tensor==key)
        for (const auto& a:op.runs)
            for (unsigned i=0;i<a.spans;++i) {
                const auto lo=a.address+i*a.stride;
                spans.emplace_back(lo,lo+a.span_bytes);
            }
    std::sort(spans.begin(),spans.end());
    return spans;
}

bool intersects(const Intervals& a,const Intervals& b) {
    size_t i=0,j=0;
    while (i<a.size() && j<b.size()) {
        if (a[i].second<=b[j].first) ++i;
        else if (b[j].second<=a[i].first) ++j;
        else return true;
    }
    return false;
}

// 根据解析后的真实读写独立检查依赖图。相交写必须已有可达的因果路径。
void check_independent(const std::vector<const Plan*>& plans,const ConcurrentGrid& grid) {
    struct Access {Address lo,hi;bool store;unsigned id;std::string key;};
    std::map<std::pair<unsigned,std::string>,Intervals> cache;
    auto spans=[&](unsigned id,const std::string& key)->const Intervals& {
        auto [it,inserted]=cache.try_emplace({id,key});
        if (inserted) it->second=touched_ranges(*plans[id],key);
        return it->second;
    };
    std::vector<Access> prior;
    for (unsigned id=0;id<plans.size();++id) {
        const auto* p=plans[id];
        std::map<std::string,bool> writes;
        for (const auto& op:p->ops) if (!op.runs.empty())
            writes[op.tensor]|=op.kind=="STORE";
        const auto n=prior.size();
        for (const auto& [key,store]:writes) {
            const auto& v=p->views.at(key);
            for (size_t i=0;i<n;++i) {
                const auto& old=prior[i];
                check(!(store||old.store) || v.base>=old.hi || v.base+v.bytes<=old.lo || grid.ordered(old.id,id) ||
                      !intersects(spans(old.id,old.key),spans(id,key)),
                      "overlapping writable views in parallel kernels");
            }
            prior.push_back({v.base,v.base+v.bytes,store,id,key});
        }
    }
}

// Attribute one dirty lifetime to the first store that opened it. Later
// overwrites remain visible as touches, even when the writer changes.
// Only resident dirty sectors are tracked. No synthetic flush at shutdown.
class WriteLedger {
    struct Origin { U allocation; unsigned pass; unsigned mask; };
    struct Counts { U stores=0, touched=0, opened=0, wb=0, payload=0; };
    std::unordered_map<Address,Origin> dirty;
    std::map<std::pair<U,unsigned>,Counts> rows;
    std::ofstream csv;
    const Plan* plan=nullptr;
    const bool reusable_workspace;
    unsigned pass=0;

    U allocation(Address addr) const {
        for (const auto& [_,v]:plan->views)
            if (v.writable && addr>=v.base && addr-v.base<v.bytes) return v.allocation;
        throw std::logic_error("dirty sector outside writable view");
    }

    void record(Address addr, unsigned mask, bool wb) {
        check(plan && mask,"write ledger outside launch");
        if (wb) {
            auto i=dirty.find(addr);
            check(i!=dirty.end() && i->second.mask==mask,"unmatched dirty eviction");
            auto& row=rows[{i->second.allocation,i->second.pass}];
            row.wb+=l2_sector_bytes;
            row.payload+=__builtin_popcount(mask);
            dirty.erase(i);
            return;
        }
        const auto id=allocation(addr+__builtin_ctz(mask));
        auto [i,created]=dirty.try_emplace(addr,Origin{id,pass,0});
        auto& o=i->second;
        // 前向完成后可以重用物理页。重写计入当前分配，首次置脏和最终写回仍归原分配。
        check(o.allocation==id || (reusable_workspace && o.pass<pass && o.allocation<id),
              "different allocations share a dirty sector");
        auto& row=rows[{id,o.pass}];
        row.stores+=__builtin_popcount(mask);
        row.touched+=l2_sector_bytes;
        if (created) row.opened+=l2_sector_bytes;
        o.mask|=mask;
    }
public:
    WriteLedger(GpuL2& l2, bool reuse) : reusable_workspace(reuse) {
        csv.exceptions(std::ios::badbit|std::ios::failbit);
        csv.open("write_ledger.csv");
        csv<<"pass,allocation,first_dirty_pass,store_B,touched_B,new_dirty_B,writeback_B,dirty_payload_B\n";
        l2.observe_writes([this](Address a,unsigned mask,bool wb){record(a,mask,wb);});
    }
    void begin(unsigned k,const Plan& p) {pass=k; plan=&p;}
    void end(U stores,U opened,U wb,U remaining) {
        for (auto& [key,c]:rows) {
            csv<<pass<<','<<key.first<<','<<key.second<<','<<c.stores<<','<<c.touched<<','
               <<c.opened<<','<<c.wb<<','<<c.payload<<'\n';
            check(c.stores<=stores && c.opened<=opened && c.wb<=wb,"write ledger overflow");
            stores-=c.stores; opened-=c.opened; wb-=c.wb;
        }
        check(!stores && !opened && !wb && dirty.size()==remaining,"write ledger imbalance");
        rows.clear();
        plan=nullptr;
    }
    void close() {csv.close();}
};

void execute(const Settings& s,std::istream& in, bool stream, bool audit_writes, bool parallel) {
    std::unique_ptr<SystemCDevice> device;
    if (s.route!=Route::hbm || s.memory.tx_capacity) device=std::make_unique<SystemCDevice>();
    std::optional<KvWriteback> kv;
    if (s.memory.tx_capacity) {
        check(stream,"KV writeback requires a streaming worker");
        kv.emplace(s.kv,s.bytes[1],device->capacity(),s.memory.tx_capacity);
    }
    GpuReplaySupply supply(s.memory,device.get(),s.route,s.bytes[0],s.bytes[1],{},s.bytes[2],true);
    GpuL2Geometry geo{2,16,0x122000};
    geo.a100_slices=true;
    geo.compact_tags=true;
    geo.replication=GpuL2Replication::peer_hits;
    GpuL2 l2(s.l2_capacity,s.lookup,s.l2_rate,supply,true,false,true,geo,s.remote_ns,s.write_back,s.slices);
    l2.configure_memory_issue(s.issue);
    std::optional<WriteLedger> ledger;
    if (audit_writes) {
        check(s.extended && s.write_back,"write ledger requires sector writeback");
        ledger.emplace(l2,s.budgets);
    }
    std::optional<Plan> current;
    std::ofstream timeline, capacity, members;
    unsigned op_index=0;
    if (parallel) {
        check(stream && s.budgets && !audit_writes,"parallel mode requires an unaudited v7 stream");
        members.exceptions(std::ios::badbit|std::ios::failbit);
        members.open("kernels.csv");
        members<<"pass,group,kernel,start_fs,first_cta_fs,finish_fs,group_drained_fs,events,read_B,write_B,"
                  "flops,adds,hit_B,merged_B,miss_B,sm_joined_B,ctas,peak_blocks_sm,peak_kernels_sm\n";
    }
    if (s.budgets) {
        capacity.exceptions(std::ios::badbit|std::ios::failbit);
        capacity.open("capacity.csv");
        capacity<<"pass,kernel,peak_lhb_B,peak_replica_B,peak_rx_B,peak_device_reads,"
                  "lhb_evictions,replica_evictions,rx_write_B,rx_read_B\n";
    }
    if (s.session) {
        timeline.exceptions(std::ios::badbit|std::ios::failbit);
        timeline.open("timeline.csv");
        timeline<<"pass,kernel,start_fs,finish_fs,drained_fs,initial_resident_B,slots_per_sm\n";
    } else {
        current.emplace(in,s);
        const auto& p=*current;
        if (p.single_use_weights(s)) l2.declare_single_use_weights(s.route,s.bytes[1]);
        else if (p.whole_lines(s,1)) l2.declare_whole_lines(s.route,s.base[1],s.bytes[1]);
        if (p.whole_lines(s,0)) l2.declare_whole_lines(Route::hbm,s.base[0],s.bytes[0]);
    }

    std::ofstream csv("summary.csv"), trace("events.csv");
    csv.exceptions(std::ios::badbit|std::ios::failbit);
    trace.exceptions(std::ios::badbit|std::ios::failbit);
    trace<<"pass,tile,z,sm,event,kind,tensor,version,first_address,bytes,work,ready_fs,enqueue_or_service_fs,done_fs\n";
    csv<<"pass,tiles,ctas,events,elapsed_fs,drained_fs,flops,adds,read_B,write_B,hit_B,merged_B,miss_B,"
          "l2_sectors,l2_lookup_miss_sectors,l2_new_hbm_sectors,hbm_read_B,hbm_write_B,replica_read_B,"
          "replica_write_B,lhb_read_B,lhb_write_B,hbf_read_B,hbf_submitted,gpu_return_B,page_merges,"
          "hbm_queue_stalls,issue_packets,issue_blocked,issue_queue_wait_fs,l2_resident_B";
    if (s.service) csv<<",sm_joined_B,hbm_grants,hbm_turns,shared_cycles,sfu_cycles,tree_cycles,entry_ns";
    if (s.extended) csv<<",l2_new_dirty_B,l2_dirty_B,l2_writeback_B";
    if (s.slices.dirty_ways) csv<<",l2_early_writeback_B";
    if (kv) csv<<",hbf_write_submitted,hbf_write_B,kv_valid_B,kv_remote_load_B,kv_clean_B,kv_save_fs,"
                 "writeback_hbm_read_B,tx_write_B,tx_read_B,peak_tx_B";
    if (s.kv.managed()) csv<<",kv_overlap_fs,kv_tail_fs,kv_hbm_released_B,hbf_live_B,hbf_peak_B,"
                              "kv_reused_pages,sdk_mixed_admissions,peak_sdk_transactions,kv_source_waits";
    csv<<'\n';
    // A batch is one ordered group of launches. Acknowledge only after all
    // counters and completion times have been published. No cache reset.
    unsigned k=0;
    for (;;) {
      unsigned count=s.repeats;
      bool checkpoint=false;
      if (stream) {
          if (s.kv.managed() && (in>>std::ws).peek()=='R') {
              in.get();
              const auto freed=kv->retire(in,supply,l2);
              std::cout<<"v5-released "<<freed<<' '<<kv->used()<<' '<<l2.resident_bytes()<<std::endl;
              continue;
          }
          if (s.kv.managed() && (in>>std::ws).peek()=='B') {
              in.get();
              kv->begin(in);
          }
          if (kv && (in>>std::ws).peek()=='K') {
              in.get();
              kv->expect(in);
              checkpoint=true;
          }
          check(bool(in >> count), "missing batch header or shutdown");
          if (!count) {
              check(!kv || kv->empty(),"unfinished KV checkpoint");
              break;
          }
          if (parallel) {
              Time at=0;
              in>>at;
              check(in && at>=supply.now_fs() && at<no_deadline,"invalid stream clock");
              if (at>supply.now_fs()) supply.advance_to(at);
          }
          check(count<=UINT32_MAX-k, "session too long");
      }
      for (unsigned j=0; j<count; ++j,++k) {
        // Only the launch-local graph and retired SM reservations expire.
        // The issue ports, caches, replicas and device clock remain live.
        unsigned width=1;
        bool dag=false;
        std::optional<ConcurrentGrid> grid;
        std::vector<Plan> others;
        if (parallel) {
            in>>width;
            dag=width==0;
            if (dag) in>>width;
            check(in && width && width<=(dag?256:32) && width<=UINT32_MAX-op_index,"invalid parallel width");
            if (width>1 || dag) grid.emplace(in,s.issue.sms,width,dag);
        }
        if (s.session) {
            current.emplace(in,s);
            if (kv) kv->reset_stats();
            if (!grid) {
                if (kv) kv->bind(*current);
                current->prepare_cache(s,l2);
            }
            else {
                others.reserve(width-1);
                std::vector<const Plan*> plans{&*current};
                for (unsigned i=1;i<width;++i) plans.push_back(&others.emplace_back(in,s));
                check_independent(plans,*grid);
                if (kv) {
                    kv->bind(*current);
                    for (auto& plan:others) kv->bind(plan);
                }
                // 旧式并行组无依赖图，始终按可能并发处理。DAG 在节点准入时准备。
                if (!dag) for (auto* plan:plans) plan->prepare_cache(s,l2,false);
            }
        }
        if (!stream && k+1==s.repeats) {
            in>>std::ws;
            check(in.eof(),"unexpected trailing input");
        }
        const auto& p=*current;
        const auto initial=l2.resident_bytes();
        const auto early_start=l2.early_writebacks();
        const auto stored=l2.stored_bytes(), allocated=l2.dirty_allocations(), dirty=l2.dirty_sectors();
        auto start=supply.now_fs();
        auto before=supply.counters();
        auto was=l2.memory_issue()->counters();
        if (ledger) ledger->begin(k,p);
        Launch launch(s,p,supply,l2,parallel?op_index:k,trace);
        if (s.kv.background) launch.writer=&*kv;
        std::vector<std::unique_ptr<Launch>> rest;
        Time elapsed=0;
        if (grid) {
            grid->attach(launch);
            for (const auto& q:others) {
                rest.emplace_back(std::make_unique<Launch>(s,q,supply,l2,op_index+rest.size()+1,trace));
                rest.back()->writer=launch.writer;
                grid->attach(*rest.back());
            }
            grid->run(supply,Time(s.entry_ns)*fs_per_ns);
        } else elapsed=launch.run();
        if (checkpoint && j+1==count) kv->commit(l2,supply);
        U tiles=p.shifts.size(),ctas=tiles*p.by_z.size();
        const auto label=grid ? "group."+std::to_string(k) : p.name;
        if (parallel) {
            auto record=[&](const Launch& item,const Plan& plan) {
                check(start<=item.ready_at() && item.ready_at()<=item.first_admit && item.first_admit<=item.completed() &&
                      item.completed()<=supply.now_fs(),"invalid kernel retirement");
                elapsed=std::max(elapsed,item.completed()-start);
                members<<op_index++<<','<<k<<','<<plan.name<<','<<item.ready_at()<<','<<item.first_admit<<','
                       <<item.completed()<<','<<supply.now_fs()<<','<<item.events<<','<<item.reads<<','
                       <<item.writes<<','<<item.flops<<','<<item.adds<<','<<item.stats.hit<<','
                       <<item.stats.merged<<','<<item.stats.misses<<','<<item.broadcast_bytes<<','
                       <<plan.shifts.size()*plan.by_z.size()<<','<<(grid?grid->peak_blocks:0)
                       <<','<<(grid?grid->peak_kernels:0)<<'\n';
            };
            record(launch,p);
            for (unsigned i=0;i<rest.size();++i) {
                record(*rest[i],others[i]);
                launch.include(*rest[i]);
                tiles+=others[i].shifts.size();
                ctas+=others[i].shifts.size()*others[i].by_z.size();
            }
        }
        if (kv) kv->account(add_time(start,elapsed),supply.now_fs());
        if (s.session)
            timeline<<k<<','<<label<<','<<start<<','<<add_time(start,elapsed)<<','<<supply.now_fs()
                    <<','<<initial<<','<<(grid?0:p.slots)<<'\n';
        check(l2.deliveries_drained(),"live L2 delivery packets after launch");
        if (s.session) l2.end_read_pass();
        const auto& st=launch.stats;
        const auto& end=supply.counters();
        const auto& sent=l2.memory_issue()->counters();
        const auto hbf=end.hbf_read_bytes-before.hbf_read_bytes;
        const auto hbm=end.hbm_local_read-before.hbm_local_read;
        check(end.sdk_failures==0 && hbf==(end.hbf_submitted-before.hbf_submitted)*page_bytes,
              "HBF page accounting mismatch");
        if (s.budgets) {
            // 峰值自会话开始累计。逐出页数和 RX 字节只统计本次启动。
            check(end.peak_lhb_bytes<=s.memory.lhb_capacity &&
                  end.peak_replica_bytes<=s.memory.max_replica_bytes &&
                  end.peak_rx_bytes<=s.memory.rx_capacity &&
                  end.peak_device_reads<=s.memory.device_credits, "capacity exceeded");
            const auto rx=end.rx_write-before.rx_write;
            check(rx==end.rx_read-before.rx_read && rx==end.hbm_replica_write-before.hbm_replica_write &&
                  rx+end.lhb_write-before.lhb_write==hbf, "HBF fill conservation failed");
            capacity<<k<<','<<label<<','<<end.peak_lhb_bytes<<','<<end.peak_replica_bytes
                    <<','<<end.peak_rx_bytes<<','<<end.peak_device_reads
                    <<','<<end.lhb_evictions-before.lhb_evictions<<','<<end.hbm_evictions-before.hbm_evictions
                    <<','<<rx<<','<<end.rx_read-before.rx_read<<'\n';
        }
        const auto physical=end.hbm_local_write-before.hbm_local_write;
        const auto wb=end.hbm_l2_writeback_completed_bytes-before.hbm_l2_writeback_completed_bytes;
        const auto made_dirty=(l2.dirty_allocations()-allocated)*l2_sector_bytes;
        if (s.write_back) {
            check(l2.stored_bytes()-stored==launch.writes,"L2 store accounting mismatch");
            check(physical==wb && end.hbm_l2_writeback_submitted_bytes==end.hbm_l2_writeback_completed_bytes &&
                  dirty*l2_sector_bytes+made_dirty==wb+l2.dirty_sectors()*l2_sector_bytes,
                  "dirty sector conservation failed");
        } else check(launch.writes==physical && !wb,"write-through mismatch");
        check(sent.enqueued-was.enqueued==sent.issued-was.issued && sent.issued-was.issued==sent.completed-was.completed,
              "issue packets left in flight");
        csv<<k<<','<<tiles<<','<<ctas<<','<<launch.events<<','
           <<elapsed<<','<<supply.now_fs()-start<<','<<launch.flops<<','<<launch.adds<<','
           <<launch.reads<<','<<launch.writes<<','<<st.hit<<','<<st.merged<<','<<st.misses<<','
           <<st.request_sectors<<','<<st.lookup_miss_sectors<<','<<st.new_hbm_sectors<<','
           <<hbm<<','<<end.hbm_local_write-before.hbm_local_write<<','
           <<end.hbm_replica_read-before.hbm_replica_read<<','<<end.hbm_replica_write-before.hbm_replica_write<<','
           <<end.lhb_read-before.lhb_read<<','<<end.lhb_write-before.lhb_write<<','<<hbf<<','
           <<end.hbf_submitted-before.hbf_submitted<<','<<end.gpu_return-before.gpu_return<<','
           <<end.page_merges-before.page_merges<<','<<end.fast_hbm_queue_stalls-before.fast_hbm_queue_stalls<<','
           <<sent.issued-was.issued<<','<<sent.backpressure_intervals-was.backpressure_intervals<<','
           <<sent.queue_wait-was.queue_wait<<','<<l2.resident_bytes();
        const auto entries=dag ? unsigned(!p.transfer)+std::count_if(others.begin(),others.end(),
            [](const Plan& plan){return !plan.transfer;}) : unsigned(!p.transfer);
        if (s.service) csv<<','<<launch.broadcast_bytes<<','<<end.fast_hbm_service_grants-before.fast_hbm_service_grants
                 <<','<<end.fast_hbm_direction_switches-before.fast_hbm_direction_switches
                 <<','<<launch.shared_cycles<<','<<launch.special_cycles<<','<<launch.tree_cycles<<','<<entries*U(s.entry_ns);
        if (ledger) ledger->end(l2.stored_bytes()-stored,made_dirty,wb,l2.dirty_sectors());
        if (s.extended) csv<<','<<made_dirty<<','<<l2.dirty_sectors()*l2_sector_bytes<<','<<wb;
        if (s.slices.dirty_ways) {
            const auto early=(l2.early_writebacks()-early_start)*l2_sector_bytes;
            check(early<=wb,"early writeback exceeds physical traffic");
            csv<<','<<early;
        }
        if (kv) {
            const auto writes=end.hbf_write_submitted-before.hbf_write_submitted;
            const auto bytes=end.hbf_write_bytes-before.hbf_write_bytes;
            const auto from_hbm=end.writeback_hbm_read-before.writeback_hbm_read;
            const auto to_tx=end.tx_write-before.tx_write, from_tx=end.tx_read-before.tx_read;
            check(kv->clean<=wb && end.peak_tx_bytes<=s.memory.tx_capacity &&
                  end.peak_sdk_transactions<=s.memory.device_credits, "KV resource limit exceeded");
            if (checkpoint && j+1==count)
                check(end.hbf_write_bytes==end.hbf_write_submitted*page_bytes &&
                      end.hbf_write_bytes==end.writeback_hbm_read && end.tx_write==end.tx_read &&
                      end.tx_read==end.hbf_write_bytes, "KV transfer conservation failed");
            csv<<','<<writes<<','<<bytes<<','<<kv->valid<<','<<kv->remote_load<<','<<kv->clean
               <<','<<kv->duration<<','<<from_hbm<<','<<to_tx<<','<<from_tx<<','<<end.peak_tx_bytes;
            if (s.kv.managed())
                csv<<','<<kv->overlap<<','<<kv->duration-kv->overlap<<','<<kv->released
                   <<','<<kv->used()<<','<<kv->peak<<','<<kv->reused
                   <<','<<end.sdk_mixed_admissions-before.sdk_mixed_admissions
                   <<','<<end.peak_sdk_transactions<<','<<end.writeback_source_waits-before.writeback_source_waits;
        }
        csv<<'\n';
        if (stream && ((k+1)%16)==0) {csv.flush(); timeline.flush();}
      }
      if (!stream) break;
      csv.flush();
      trace.flush();
      timeline.flush();
      if (s.budgets) capacity.flush();
      if (parallel) members.flush();
      std::cout<<"v5-complete "<<k<<' '<<supply.now_fs()<<std::endl;
    }
    const auto& totals=supply.counters();
    std::cout << "events=" << totals.scheduled_events << " same_tick=" << totals.same_tick_events
              << " packed_fills=" << totals.packed_fills << " reserved_returns=" << totals.reserved_returns
              << " single_use_rows=" << l2.single_use_rows() << " shared_rows=" << l2.whole_rows()
              << " collapsed_rows=" << l2.collapsed_rows()
              << " restored_sectors=" << l2.restored_sectors()
              << " delivery_packets=" << l2.delivery_packets() << " delivery_rows=" << l2.delivery_rows()
              << " consecutive_returns=" << totals.consecutive_returns
              << " return_runs=" << totals.return_runs << " max_return_run=" << totals.max_return_run
              << " batched_slice_rows=" << totals.batched_slice_rows
              << " batched_hbm_grants=" << totals.batched_hbm_grants
              << " batched_descriptor_wakes=" << totals.batched_descriptor_wakes
              << " hbm_grants=" << totals.fast_hbm_service_grants
              << " group_stalls=" << totals.fast_hbm_queue_stalls
              << " direction_switches=" << totals.fast_hbm_direction_switches
              << " peak_fills=" << l2.peak_fills()
              << " peak_fill_bytes=" << l2.peak_fill_bytes()
              << " peak_descriptors=" << l2.peak_descriptors()
              << " port_events=" << totals.port_events << '\n';
    if (ledger) ledger->close();
    if (s.session) timeline.close();
    csv.close();
    trace.close();
}
}  // namespace

int sc_main(int argc,char** argv) {
    try {
        if (argc==2 && std::string(argv[1])=="--sdk-capacity") {
            SystemCDevice device;
            std::cout<<"v5-sdk-bytes "<<device.capacity()<<std::endl;
            return 0;
        }
        bool stream=false, audit=false, specified=false, parallel=false, idle_fast=true;
        unsigned ways=0;
        for (int i=1;i<argc;++i) {
            const std::string flag=argv[i];
            if (flag=="--stream" && !stream) stream=true;
            else if (flag=="--no-idle-sdk-fastpath") idle_fast=false;
            else if (flag=="--parallel" && !parallel) parallel=true;
            else if (flag=="--audit-writes" && !audit) audit=true;
            else if (flag=="--dirty-ways" && !specified && i+1<argc) {
                specified=true;
                const std::string value=argv[++i];
                check(!value.empty() && value.size()<=2 &&
                      value.find_first_not_of("0123456789")==std::string::npos && std::stoul(value)<16,
                      "expected dirty ways in [0,15]");
                ways=std::stoul(value);
            } else throw std::invalid_argument("expected [--stream] [--parallel] [--audit-writes] [--dirty-ways N]");
        }
        std::ifstream in("plan.txt");
        in.exceptions(std::ios::badbit|std::ios::failbit);
        Settings settings(in);
        check(!ways || (settings.extended && settings.write_back),"early cleaning requires sector writeback");
        settings.slices.dirty_ways=ways;
        settings.memory.speed_idle_sdk=idle_fast;
        if (stream) {
            check(settings.session,"stream requires a session header");
            in>>std::ws;
            check(in.eof(),"unexpected commands in stream header");
            std::cin.tie(nullptr);
        }
        execute(settings,stream ? std::cin : in,stream,audit,parallel);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr<<"v5 replay: "<<ex.what()<<'\n';
        return 1;
    }
}
