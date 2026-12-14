#include "memory.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <tuple>

using namespace hbf_hybrid;

namespace {

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Config setup(bool grouped) {
    Config config{};
    config.hbm = {10, 0};
    config.sram = {10, 0};
    config.hbm_capacity = config.hbm_local_bytes = page_bytes;
    if (grouped) config.hbm_channels = HbmChannelConfig{2, 256, 11 * fs_per_ns, 7 * fs_per_ns};
    return config;
}

std::array<Time, 2> mixed(bool grouped, Address write_address) {
    Memory memory(setup(grouped), nullptr);
    std::array<Time, 2> finish{};
    memory.write_local(write_address, 256, [&](Time at, bool ok) {
        check(ok && !finish[0], "Local write did not complete exactly once");
        finish[0] = at;
    });
    memory.read(Route::hbm, 0, 256, [&](Time at, bool ok) {
        check(ok && !finish[1], "Local read did not complete exactly once");
        finish[1] = at;
    });
    memory.run();
    check(memory.counters().hbm_local_read == 256 && memory.counters().hbm_local_write == 256 &&
          memory.counters().gpu_return == 256, "Grouped HBM lost or duplicated bytes");
    return finish;
}

// Force each return queue through wrap-around and growth. A callback can
// wait for exactly one other receiver and inject a competing publication.
void return_stream() {
    using Record=std::pair<unsigned,Time>;
    const auto replay=[](bool projected,unsigned limit) {
        auto c=setup(false);
        c.gpu_return={32,5*fs_per_ns,limit};
        c.batch_service=projected;
        c.address_receive_bytes=128*page_bytes;
        Memory m(c,nullptr);
        std::vector<Record> seen;
        Address bytes=0;
        std::function<void(unsigned)> submit;
        submit=[&](unsigned i) {
            const Address width=(i%5+1)*32;
            bytes+=width;
            m.return_from_l2(Route::hbm,0,width,[&,i](Time at,bool ok) {
                check(ok && at==m.now(),"Invalid GPU delivery time");
                seen.emplace_back(i,at);
                if (!i) {
                    m.run_until([&] { return seen.size()>=2; });
                    check(seen.size()==2,"Nested wait crossed its consumer boundary");
                }
                if (i==19) for (unsigned j=70;j<602;++j) submit(j);
                if (i%23==5) {
                    m.schedule(at,EventPhase::notify,[&,i]{ seen.emplace_back(i+1000,m.now()); });
                    m.schedule(at+2*fs_per_ns,EventPhase::publish,[&,i]{
                        seen.emplace_back(i+2000,m.now());
                    });
                }
            });
        };
        for (unsigned i=0;i<70;++i) submit(i);
        m.run();
        check(seen.size()==602+2*26,"Return callback lost or duplicated");
        check(bool(m.counters().consecutive_returns)==projected,"Streaming not exercised");
        m.set_hbm_gpu_return_rate(64);
        submit(602);
        m.run();
        check(m.counters().gpu_return==bytes,"Receiver credits or bytes were lost");
        return seen;
    };
    for (unsigned depth:{0u,1u,7u,17u,128u})
        check(replay(true,depth)==replay(false,depth),"Return stream changed a callback or barrier");
}

// Local single-grant handles and multi-grant payloads share bounded queues.
// The partial runner uses the original completion path on every local read.
void mixed_handles() {
    const auto replay=[](bool full) {
        auto cfg=setup(true);
        cfg.batch_service=true;
        cfg.hbm={128,9*fs_per_ns};
        cfg.hbm_channels=HbmChannelConfig{4,256,5*fs_per_ns,7*fs_per_ns,64,2,true};
        cfg.address_l2_fill_bytes=8192;
        Memory m(cfg,nullptr);
        std::vector<std::pair<unsigned,Time>> log;
        Address reads=0,writes=0;
        m.schedule(0,[&] {
            for (unsigned i=0;i<120;++i) {
                const Address addr=(i%8)*256;
                const Address n=i%3==0 ? 128 : 32;
                reads+=n;
                Memory::ReadFragment done=[&,i,addr,n](ReadSpan span,Time at,bool ok,auto) {
                    check(ok && at==m.now() && span.address==addr && span.bytes==n,"Wrong fill payload");
                    log.emplace_back(i,at);
                };
                check(m.queue_fill(Route::hbm,{addr,n},done),"Cannot queue HBM fill");
                if (i%5==0) {
                    writes+=192;
                    m.write_local(2048+addr,192,[&,i](Time at,bool ok) {
                        check(ok && at==m.now(),"Wrong write completion");
                        log.emplace_back(120+i,at);
                    });
                }
            }
        });
        if (!full) m.run_until([&]{return log.size()==144;});
        m.run();
        const auto& stats=m.counters();
        check(log.size()==144 && stats.hbm_local_read==reads && stats.hbm_local_write==writes &&
              stats.fast_hbm_queue_stalls && stats.fast_hbm_direction_switches,
              "Missing HBM bytes, queue stalls or direction switches");
        return std::make_tuple(log,stats.fast_hbm_service_grants,stats.fast_hbm_queue_stalls,
                               stats.fast_hbm_direction_switches);
    };
    check(replay(false)==replay(true),"Queue handles changed HBM timing or arbitration");
}

// Queue completions must not retrigger a direction change per 32 B burst.
// The bound applies only during contention, with no read or write starvation.
void bounded_turns() {
    for (const unsigned run : {0u, 1u, 4u}) {
        auto cfg=setup(true);
        cfg.batch_service=true;
        cfg.hbm={32,0};
        cfg.hbm_channels=HbmChannelConfig{1,256,5*fs_per_ns,7*fs_per_ns,32,4,false,run};
        cfg.address_l2_fill_bytes=4096;
        Memory m(cfg,nullptr);
        std::vector<int> order;
        m.schedule(0,[&] {
            for (int i=1;i<=12;++i) {
                // Inject both directions at the same controller boundary.
                m.replay_local_hbm_offer(AccessOperation::read,32*i,32,[&,i](Time,bool ok) {
                    check(ok,"Missing contending read");
                    order.push_back(i);
                });
                m.replay_local_hbm_offer(AccessOperation::write,2048+32*i,32,[&,i](Time,bool ok) {
                    check(ok,"Missing contending write");
                    order.push_back(-i);
                });
            }
        });
        m.run();
        const int limit=run ? int(run) : 1;
        unsigned pos=0;
        for (int start=1;start<=12;start+=limit)
            for (int sign:{1,-1})
                for (int i=start;i<start+limit;++i)
                    check(order.at(pos++)==sign*i,"Arbitration or FIFO order changed");
        const auto& c=m.counters();
        check(order.size()==24 && c.fast_hbm_service_grants==24 &&
              c.fast_hbm_direction_switches==24u/limit-1,"Unbounded grant count");
        check(m.now()==(24+5*(12/limit)+7*(12/limit-1))*fs_per_ns,
              "Wire time or turnaround charged incorrectly");
    }
}

}  // namespace

int main() {
    bounded_turns();
    return_stream();
    mixed_handles();
    // A power-of-two row stride cannot fan out with low stripe bits alone.
    auto hashed=setup(true);
    auto& channels=*hashed.hbm_channels;
    channels.groups=8;
    channels.xor_stripes=true;
    std::array<unsigned,8> hits{};
    for (unsigned i=0; i<32; ++i) ++hits.at(channels.group_of(i*8192/256));
    for (auto n:hits) check(n==4,"Strided mapping did not spread the rows");
    // Compare real grants against a per-byte oracle across a permutation
    // boundary, one complete aligned row and two partial edge stripes.
    std::array<Address,8> expected{},served{};
    for (Address a=240; a<3800; ++a) ++expected.at(channels.group_of(a/256));
    Memory striped(hashed,nullptr,[&](const TraceEvent& event) {
        if (std::string_view(event.event)=="hbm_group_end") served.at(event.request_id)+=event.bytes;
    });
    unsigned delivered=0;
    striped.read(Route::hbm,240,3560,[&](Time,bool ok){ check(ok,"XOR read failed"); ++delivered; });
    striped.run();
    check(served==expected && delivered==1,"Incorrect XOR stripe accounting");
    channels.groups=3;
    bool rejected=false;
    try { Memory invalid(hashed,nullptr); } catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"Accepted an invalid XOR group count");

    const auto legacy_same = mixed(false, 512);
    const auto legacy_separate = mixed(false, 256);
    const auto grouped_same = mixed(true, 512);
    const auto grouped_separate = mixed(true, 256);
    check(legacy_same == legacy_separate, "Legacy HBM must remain address-independent");
    check(grouped_same[1] - grouped_same[0] - grouped_separate[1] == 7 * fs_per_ns,
          "Missing write-to-read turnaround");
    check(grouped_separate[0] == grouped_separate[1], "Separate HBM groups failed to run concurrently");

    std::array<Address, 2> bytes{};
    Memory memory(setup(true), nullptr, [&](const TraceEvent& event) {
        if (std::string_view(event.event) == "hbm_group_end") bytes.at(event.request_id) += event.bytes;
    });
    Time read_finish = 0;
    memory.read(Route::hbm, 240, 64, [&](Time at, bool ok) {
        check(ok && !read_finish, "Split read did not join exactly once");
        read_finish = at;
    });
    memory.run();
    check(bytes == std::array<Address, 2>{16, 48} && read_finish > 0, "Stripe byte mapping is incorrect");
    // The idle interval already covered the direction turnaround.
    const auto start = read_finish + 100 * fs_per_ns;
    memory.run(start);
    Time write_finish = 0;
    memory.write_local(0, 256, [&](Time at, bool ok) {
        check(ok, "Idle write failed");
        write_finish = at;
    });
    memory.run();
    check(write_finish - start == grouped_separate[0], "An idle channel charged an extra turnaround");
    std::cout << "variant,layout,write_ns,read_ns\n";
    const auto report = [](const char* variant, const char* layout, std::array<Time, 2> finish) {
        std::cout << variant << ',' << layout << ','
                  << static_cast<double>(finish[0]) / fs_per_ns << ','
                  << static_cast<double>(finish[1]) / fs_per_ns << '\n';
    };
    report("legacy", "same", legacy_same);
    report("legacy", "separate", legacy_separate);
    report("groups", "same", grouped_same);
    report("groups", "separate", grouped_separate);
}
