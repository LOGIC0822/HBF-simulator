#pragma once
#include "gpu_l2.hpp"
#include <fstream>
#include <deque>
#include <map>
#include <set>
#include <unordered_map>

namespace hbf_hybrid {

// Qwen3-8B 的 K 和 V 分开存放。每个槽各有 8 个 KV 头，每头 128 个 BF16。
struct KvLayout {
    static constexpr Address row = 8*128*2;
    static_assert(page_bytes==2*row);
    std::string mode;
    Address capacity=0, slots=0;
    std::map<Address,Address> bases;  // allocation id -> HBM base

    void read(std::istream& in, Config& mem, Address remote, Address arena) {
        unsigned n=0;
        in>>mode>>mem.tx_capacity>>capacity>>slots>>n;
        if (!in || (mode!="save" && mode!="direct" && mode!="staged") ||
            !mem.tx_capacity || mem.tx_capacity%page_bytes ||
            mem.tx_capacity>mem.sram_capacity-mem.lhb_capacity-mem.rx_capacity ||
            (mode=="direct" && mem.lhb_capacity<page_bytes) ||
            (mode=="staged" && std::min(mem.rx_capacity,mem.max_replica_bytes)<page_bytes) ||
            capacity<remote || !slots || slots>arena/row || !n || n%2 || n>1024)
            throw std::invalid_argument("invalid online KV writeback profile");
        const auto bytes=((slots+1)/2)*page_bytes;
        Address previous=remote;
        for (unsigned i=0;i<n;++i) {
            Address id=0,base=0;
            in>>id>>base;
            if (!in || !id || (!bases.empty() && id<=bases.rbegin()->first) ||
                base%page_bytes || base<previous || base>=arena ||
                bytes>arena-base || !bases.emplace(id,base).second)
                throw std::invalid_argument("invalid KV tensor binding");
            previous=base+bytes;
        }
    }

    bool background=false,offload=false;
    Address virtual_bytes=0, arena_end=0;

    void options(std::istream& in,Config& mem) {
        unsigned async=0,drop=0;
        in>>async>>drop;
        if (!in || async>1 || drop>1 || (!async && !drop) || (drop && mode=="save"))
            throw std::invalid_argument("invalid KV lifecycle policy");
        background=async;
        offload=drop;
        arena_end=mem.hbm_local_bytes;
        if (offload) {
            virtual_bytes=bases.size()*((slots+1)/2)*page_bytes;
            if (virtual_bytes>*mem.hbm_local_reserved)
                throw std::invalid_argument("invalid KV virtual reservation");
            *mem.hbm_local_reserved-=virtual_bytes;
        }
    }
    bool managed() const { return background || offload; }
};

// 以一次前向为发布单位，支持同步保存与生产者完成后后台传输。
class KvWriteback {
    static constexpr Address row=KvLayout::row;
    const KvLayout& layout;
    Address next,limit,window,step=0;
    std::unordered_map<Address,Address> published;  // HBM row -> acknowledged HBF row
    using Range=std::pair<Address,Address>;
    std::vector<Range> stores;
    std::set<Address> expected;
    std::ofstream journal{"kv_pages.csv"};

    struct Page {
        Address target=0,remaining=0;
        unsigned mask=0;
        Time start=0,ack=0;
    };
    std::map<Address,Page> work;  // 直到整轮 ACK，回调引用的页描述符始终有效。
    std::set<Address> free_pages;
    std::map<Address,unsigned> owners; // HBF 页仍被哪些半页引用
    std::deque<Address> ready;
    Address pending=0,initial=0;
    bool failed=false;
    Time active_since=0;
    std::vector<std::pair<Time,Time>> intervals;
    std::ofstream lifecycle;

    std::set<Address> read_slots(std::istream& in) const {
        Address n=0;
        std::set<Address> slots;
        if (!(in>>n) || !n || n>layout.slots) throw std::runtime_error("invalid KV checkpoint size");
        for (Address i=0;i<n;++i) {
            Address slot=0;
            if (!(in>>slot) || slot>=layout.slots || !slots.insert(slot).second)
                throw std::runtime_error("duplicate or out-of-range KV slot");
        }
        return slots;
    }

    void reserve() {
        for (auto [id,base]:layout.bases) for (Address slot:expected) {
            const auto key=base+slot*row;
            if (layout.managed() && published.count(key))
                throw std::runtime_error("cannot overwrite a live KV slot");
            auto& p=work[key/page_bytes*page_bytes];
            p.mask|=1u<<(slot%2);
            p.remaining+=row;
        }
        if (work.size()>free_pages.size()+(limit-next)/page_bytes)
            throw std::runtime_error("HBF KV capacity exhausted before submission");
        for (auto& [source,p]:work) {
            if (!free_pages.empty()) {
                p.target=*free_pages.begin();
                free_pages.erase(free_pages.begin());
                ++reused;
            } else {
                p.target=next;
                next+=page_bytes;
            }
        }
        peak=std::max(peak,used());
    }

    void verify_coverage() {
        std::sort(stores.begin(),stores.end());
        std::size_t i=0;
        for (auto [id,base]:layout.bases) for (Address slot:expected) {
            Address pos=base+slot*row,end=pos+row;
            while (pos<end) {
                if (i>=stores.size() || stores[i].first!=pos)
                    throw std::runtime_error("KV store coverage disagrees with scheduled slots");
                pos=stores[i++].second;
            }
            if (pos!=end) throw std::logic_error("KV store crosses a row");
        }
        if (i!=stores.size()) throw std::runtime_error("unexpected KV store outside checkpoint");
    }

    // 不阻塞事件引擎。TX 信用随 ACK 归还，随即尝试下一页。
    void pump(GpuReplaySupply& supply) {
        while (!failed && pending<window && !ready.empty()) {
            const auto source=ready.front();
            ready.pop_front();
            auto& p=work.at(source);
            p.start=supply.now_fs();
            if (!pending++) active_since=p.start;
            supply.writeback_page(source,p.target,[this,&supply,source](Time at,bool ok) {
                work.at(source).ack=at;
                failed|=!ok;
                if (!--pending) intervals.emplace_back(active_since,at);
                pump(supply);
            });
        }
    }

    void prepare_page(Address source,GpuL2& l2,GpuReplaySupply& supply) {
        const auto before=supply.counters().hbm_l2_writeback_submitted_bytes;
        l2.clean_local_page(source);
        clean+=supply.counters().hbm_l2_writeback_submitted_bytes-before;
        ready.push_back(source);
    }

public:
    Address remote_load=0,valid=0,clean=0,released=0,reused=0,peak=0;
    Time duration=0,overlap=0;
    Address used() const { return next-free_pages.size()*page_bytes; }
    KvWriteback(const KvLayout& kv, Address remote, Address capacity, Address tx)
        :layout(kv),next(remote),limit(std::min(capacity,kv.capacity)),window(tx/page_bytes),
         initial(remote),peak(remote) {
        if (next>limit) throw std::runtime_error("static sources exceed HBF capacity");
        journal.exceptions(std::ios::failbit|std::ios::badbit);
        journal<<"step,hbm_page,hbf_page,valid_half_mask,begin_fs,ack_fs,published_fs\n";
        if (layout.managed()) {
            lifecycle.exceptions(std::ios::failbit|std::ios::badbit);
            lifecycle.open("kv_release.csv");
            lifecycle<<"time_fs,slot,hbm_row,hbf_page,remaining_mask\n";
        }
    }

    void reset_stats() { remote_load=valid=clean=duration=overlap=released=0; }
    bool idle() const { return expected.empty() && stores.empty() && !pending && work.empty(); }
    bool empty() const { return idle() && (!layout.managed() || used()==initial); }
    void begin(std::istream& in) {
        if (!layout.managed() || !idle()) throw std::runtime_error("unexpected KV admission");
        expected=read_slots(in);
        reserve();
    }
    void expect(std::istream& in) {
        auto slots=read_slots(in);
        if (layout.managed() && expected!=slots)
            throw std::runtime_error("KV checkpoint differs from admission");
        expected=std::move(slots);
    }

    // 在请求退出且设备排空后逐半页解除引用。最后一个引用退出后才允许重用页地址。
    Address retire(std::istream& in,GpuReplaySupply& supply,GpuL2& l2) {
        if (!layout.managed() || !idle()) throw std::runtime_error("premature KV retirement");
        const auto slots=read_slots(in);
        for (auto [id,base]:layout.bases) for (auto slot:slots)
            if (!published.count(base+slot*row)) throw std::runtime_error("unknown retired KV slot");
        const auto before=used();
        for (auto [id,base]:layout.bases) for (auto slot:slots) {
            const auto key=base+slot*row;
            const auto address=published.extract(key).mapped();
            const auto page=address/page_bytes*page_bytes;
            auto& mask=owners.at(page);
            mask&=~(1u<<(slot%2));
            lifecycle<<supply.now_fs()<<','<<slot<<','<<key<<','<<page<<','<<mask<<'\n';
            if (!mask) {
                // L2 的只读行可以比 LHB 或 HBM 副本保留更久。源地址重新分配前
                // 必须按路由和地址显式撤销旧数据，不能只依赖副本逐出回调。
                supply.release_source_page(page);
                if (layout.mode!="save")
                    l2.discard_packet({layout.mode=="direct"?Route::direct:Route::staged,page,page_bytes});
                owners.erase(page);
                if (!free_pages.insert(page).second) throw std::logic_error("duplicate KV release");
            }
        }
        lifecycle.flush();
        return before-used();
    }

    // 最后一个生产者结束后启动本页。当前轮消费者仍读本地 KV。
    void produced(const std::map<Address,Address>& bytes,GpuL2& l2,GpuReplaySupply& supply) {
        for (auto [source,n]:bytes) {
            auto& p=work.at(source);
            if (n>p.remaining) throw std::runtime_error("duplicate KV production");
            p.remaining-=n;
            if (!p.remaining) prepare_page(source,l2,supply);
        }
        pump(supply);
    }

    void account(Time finish,Time end) {
        if (!layout.background) return;
        if (pending) {
            intervals.emplace_back(active_since,end);
            active_since=end;
        }
        for (auto [start,stop]:intervals) {
            duration+=stop-start;
            if (finish>start) overlap+=std::min(finish,stop)-start;
        }
        intervals.clear();
    }
    // 用持久分配 ID 识别在线 KV，保留原图的依赖、逻辑读量和有序跨度。
    template<class Plan> void bind(Plan& plan) {
        if (layout.managed() && expected.empty()) throw std::runtime_error("missing KV admission");
        if (layout.offload) {
            const auto charged=work.size()*page_bytes;
            for (const auto& [name,v]:plan.views)
                if (v.base+v.bytes>layout.arena_end-charged)
                    throw std::runtime_error("HBM workspace overlaps KV reservation");
        }
        for (auto& op:plan.ops) {
            auto tensor=layout.bases.find(op.allocation);
            if (tensor==layout.bases.end()) continue;
            if (!plan.variable || op.frame_bytes)
                throw std::runtime_error("unsupported KV address translation");
            bool store=op.kind=="STORE";
            if (!store && !layout.managed() && published.empty()) continue;
            std::vector<GpuAccess> runs;
            const auto base=tensor->second;
            bool changed=false;
            for (auto a:op.runs) {
                // 一个原始跨度发生地址跳转时才拆包。整段平移仍按原步长发射。
                const auto begin=runs.size();
                for (unsigned j=0;j<a.spans;++j) {
                    Address pos=a.address+j*a.stride,end=pos+a.span_bytes;
                    if (a.route!=Route::hbm || pos<base || end>base+layout.slots*row)
                        throw std::runtime_error("invalid live KV span");
                    const auto span=runs.size();
                    while (pos<end) {
                        Address key=pos/row*row, stop=std::min(end,key+row);
                        const auto slot=(key-base)/row;
                        if (store) {
                            if (layout.managed() && !expected.count(slot))
                                throw std::runtime_error("KV store outside admitted slots");
                            if (layout.background) plan.kv_bytes[key/page_bytes*page_bytes]+=stop-pos;
                            // hisim 可复用已退役请求的槽位。新版本写入后不可再读旧副本。
                            published.erase(key);
                            stores.emplace_back(pos,stop);
                        } else {
                            auto piece=a;
                            piece.address=pos;
                            piece.spans=1;
                            piece.stride=0;
                            piece.span_bytes=stop-pos;
                            auto old=published.find(key);
                            if (layout.managed() && old==published.end() && !expected.count(slot))
                                throw std::runtime_error("KV load outside live slots");
                            if (layout.mode!="save" && old!=published.end()) {
                                piece.route=layout.mode=="direct" ? Route::direct : Route::staged;
                                piece.address=old->second+pos-key;
                                remote_load+=piece.span_bytes;
                                changed=true;
                            }
                            if (runs.size()>span && runs.back().route==piece.route &&
                                runs.back().address+runs.back().span_bytes==piece.address)
                                runs.back().span_bytes+=piece.span_bytes;
                            else runs.push_back(piece);
                        }
                        pos=stop;
                    }
                    // 只有相邻的两个完整跨度仍满足原来的 stride 才可以合并。
                    if (span>begin && runs.size()==span+1 && runs.back().span_bytes==a.span_bytes) {
                        auto& prev=runs[span-1];
                        if (prev.route==runs.back().route && prev.span_bytes==a.span_bytes &&
                            prev.address+prev.spans*a.stride==runs.back().address) {
                            prev.stride=a.stride;
                            ++prev.spans;
                            runs.pop_back();
                        }
                    }
                }
            }
            if (changed) {
                op.runs=std::move(runs);
                op.merge=false; // 相同数值的 HBM/HBF 地址属于不同空间。
            }
        }
    }

    void commit(GpuL2& l2,GpuReplaySupply& supply) {
        verify_coverage();
        if (!layout.managed()) reserve();
        const auto start=supply.now_fs();
        if (!layout.background) {
            for (auto& [source,p]:work) prepare_page(source,l2,supply);
            supply.drain();
            pump(supply);
        }
        supply.drain();
        if (failed || pending || !ready.empty())
            throw std::runtime_error("HBF KV write failed, checkpoint not published");
        for (auto& [source,p]:work)
            if (!p.ack || (layout.background && p.remaining))
                throw std::runtime_error("unacknowledged KV page");
        // 分配器先取升序空闲页，再扩展尾部。连续页一次注册，回收时按页拆开。
        Address begin=work.begin()->second.target,end=begin;
        for (auto& [source,p]:work) {
            if (p.target!=end) {
                supply.register_source(begin,end-begin);
                begin=p.target;
            }
            end=p.target+page_bytes;
        }
        supply.register_source(begin,end-begin);
        for (auto& [source,p]:work) {
            if (layout.managed()) owners.emplace(p.target,p.mask);
            for (unsigned h=0;h<2;++h) if (p.mask&(1u<<h)) {
                valid+=row;
                if (layout.managed() || layout.mode!="save") published[source+h*row]=p.target+h*row;
            }
            if (layout.offload) {
                // 此时当前轮的所有消费者均已完成，源页也已写净。
                l2.discard_packet({Route::hbm,source,page_bytes});
                released+=page_bytes;
            }
            journal<<step<<','<<source<<','<<p.target<<','<<p.mask<<','<<p.start<<','
                   <<p.ack<<','<<supply.now_fs()<<'\n';
        }
        journal.flush();
        if (!layout.background) {
            intervals.clear();
            duration=supply.now_fs()-start;
        }
        ++step;
        stores.clear();
        expected.clear();
        work.clear();
    }
};

} // namespace hbf_hybrid
