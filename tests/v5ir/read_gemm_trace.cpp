// Offline evidence reader. Input is the local NVBit tracer v5 text format.
// Check vector addresses exactly (including duplicates) before compressing.
// Restricted to contiguous, full BF16 TN tiles, K-major operands, no Split-K.
#include <algorithm>
#include <array>
#include <string>
#include <charconv>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using U = uint64_t;
static void check(bool ok,const char* msg){ if(!ok) throw std::runtime_error(msg); }

struct Line {
    const char *p,*end;
    std::string_view next(){
        while(p<end && *p==' ') ++p;
        auto a=p;
        while(p<end && *p>' ') ++p;
        check(a<p,"short record");
        return {a,size_t(p-a)};
    }
    U number(int base=10){
        auto s=next();
        if(base==16 && s.starts_with("0x"))s.remove_prefix(2);
        U n=0;
        auto [q,ec]=std::from_chars(s.begin(),s.end(),n,base);
        check(ec==std::errc() && q==s.end(),"integer");
        return n;
    }
    int delta(){
        auto s=next();int n=0;
        const auto [q,ec]=std::from_chars(s.begin(),s.end(),n);
        check(ec==std::errc() && q==s.end(),"stride");
        return n;
    }
};

struct Step {
    char tag;
    int index,slot,hmma;
    bool operator==(const Step&) const=default;
};
struct Warp {
    int mma=0,pc=-1,slot=-1;
    int issued[2]={};
    std::vector<Step> events;
    void add(char tag,int index=-1,int s=-1){events.push_back({tag,index,s,mma});}
};
struct Footprint {
    std::vector<U> bits;
    size_t count=0;
    int tile=-1;
    void record(int tile_id, int ordinal, int total){
        if(tile<0){tile=tile_id;bits.resize((total+63)/64);}
        check(tile_id==tile && ordinal>=0 && ordinal<total,"outside one expected tile");
        auto &word=bits[ordinal/64]; U bit=U{1}<<(ordinal%64);
        check(!(word&bit),"duplicate operand vector");
        word|=bit;
        ++count;
    }
};
struct CTA {
    Footprint a,b,c;
    std::array<Warp,8> warps;
};
int main(int argc,char**argv) try {
    check(argc==8||argc==9,"reader M N K A B C output_prefix [columns]");
    int m=std::stoi(argv[1]),n=std::stoi(argv[2]),k=std::stoi(argv[3]);
    U A=std::stoull(argv[4]),B=std::stoull(argv[5]),C=std::stoull(argv[6]);
    const std::string out=argv[7];
    const int bn=argc==9?std::stoi(argv[8]):256;
    check(bn==128||bn==256,"unverified orientation");
    const int bm=32768/bn,bk=64;
    const int span=(bm+bn)*bk*2;
    const std::string symbol="-kernel name = ampere_bf16_s16816gemm_bf16_"+
        std::to_string(bn)+"x"+std::to_string(bm)+"_ldg8_f2f_stages_64x3_tn\n";
    check(m>0 && n>0 && k>0 && m%bm==0 && n%bn==0 && k%bk==0,"unsupported tail");
    check(1LL*m*n<=2147483647 && 1LL*std::max(m,n)*k<=2147483647,"matrix extent");
    int gx=n/bn,gy=m/bm;
    std::vector<CTA> ctas(gx*gy);
    char buf[4096];
    bool kernel=false,grid=false,block=false;
    size_t lines=0;
    while(fgets(buf,sizeof(buf),stdin)){
        size_t len=strlen(buf);
        check(len && buf[len-1]=='\n',"truncated line");
        if(buf[0]=='-'){
            int x,y,z;
            if(strncmp(buf,"-kernel name =",14)==0)
                kernel=std::string_view(buf)==symbol;
            if(sscanf(buf,"-grid dim = (%d,%d,%d)",&x,&y,&z)==3)grid=x==gx&&y==gy&&z==1;
            if(sscanf(buf,"-block dim = (%d,%d,%d)",&x,&y,&z)==3)block=x==256&&y==1&&z==1;
            continue;
        }
        if(buf[0]<'0'||buf[0]>'9')continue;
        check(kernel&&grid&&block,"wrong launch");
        ++lines;
        Line l{buf,buf+len};
        auto x=l.number(),y=l.number(),z=l.number(),w=l.number();
        check(x<U(gx)&&y<U(gy)&&z==0&&w<8,"bad block");
        auto& cta=ctas[x+gx*y];auto& warp=cta.warps[w];
        int pc=l.number(16);
        auto mask=l.number(16);
        if(!mask)continue;
        for(auto d=l.number();d;--d)l.next();
        auto code=l.next();
        if(code=="HMMA.16816.F32.BF16"){check(mask==0xffffffff,"mma mask"); ++warp.mma;continue;}
        if(code.starts_with("BAR.SYNC")){warp.add('B');continue;}
        if(code=="LDGDEPBAR"){warp.add('G');continue;}
        if(code=="DEPBAR.LE"){
            check(l.number()==0 && l.number()==0,"unexpected depbar");
            warp.add('W',l.number());continue;
        }
        bool copy=code.starts_with("LDGSTS."),store=code.starts_with("STG."),ldsm=code.starts_with("LDSM.");
        if(!(copy||store||ldsm)){
            check(!code.starts_with("LDG")&&!code.starts_with("HMMA")&&!code.starts_with("ATOM")
                &&!code.starts_with("RED."),"unhandled memory/math instruction");
            continue;
        }
        for(auto d=l.number();d;--d)l.next();
        int width=l.number(),mode=l.number();
        U base=l.number(16);
        if(ldsm){warp.add('L',-1,base/span);continue;}
        check(mask==0xffffffff && (mode==2||mode==1),"unsupported lanes");
        if(copy && base<U(3*span)){
            check(warp.pc<0,"unpaired shared address");
            warp.pc=pc;warp.slot=base/span;continue;
        }
        bool a=(A<=base && base<A+2ULL*m*k);
        check(width==(store?8:16) && (store || warp.pc==pc),"unmatched LDGSTS pair");
        U ptr=store?C:(a?A:B);
        U bytes=2ULL*(store?U(m)*n:(a?U(m):U(n))*k);
        int stride=mode==1?l.delta():0;
        int group=-1;
        int serial=store?0:warp.issued[a?0:1]++;
        int packs=(a?bm:bn)/32;
        for(int lane=0;lane<32;lane++){
            if(lane)base+=(mode==1?stride:l.delta());
            check(base>=ptr && base-ptr<=bytes-width && (base-ptr)%width==0,"tensor bounds");
            int pos=(base-ptr)/2;
            if(store){
                int r=pos/n,col=pos%n;
                cta.c.record((r/bm)*gx+col/bn,((r%bm)*bn+col%bn)/4,bm*bn/4);
            }else{
                int dim=a?bm:bn;
                (a?cta.a:cta.b).record((pos/k)/dim,(pos%(k*dim))/8,dim*k/8);
                int step=pos%k/bk;
                // A 16-byte lane covers eight BF16 values. Check all 32 lanes
                // in each Warp before treating a round of eight Warps as 4 KiB.
                check(step==serial/packs && (pos/k)%dim==(serial%packs)*32+int(w)*4+lane/8
                      && pos%bk==lane%8*8,"different operand stripe order");
                check(group<0||group==step,"straddled K panel");
                group=step;
            }
        }
        if(store)warp.add('S');
        else{
            warp.add(a?'A':'T',group,warp.slot);
            warp.pc=-1;warp.slot=-1;
        }
    }
    check(feof(stdin)&&lines,"missing trace");
    const auto& first=ctas.front().warps[0];
    std::ofstream table(out+".map.csv"),order(out+".order.csv");
    table<<"x,y,m_tile,n_tile\n";
    order<<"event,index,slot,hmma_before\n";
    int different=0;
    for(int id=0;id<gx*gy;id++){
        const auto& c=ctas[id];
        check(c.a.count==U(bm*k/8)&&c.b.count==U(bn*k/8)&&c.c.count==U(bm*bn/4),"missing vectors");
        check(c.c.tile==c.a.tile*gx+c.b.tile,"inconsistent operand placement");
        table<<id%gx<<','<<id/gx<<','<<c.a.tile<<','<<c.b.tile<<'\n';
        for(const auto& w:c.warps){
            check(w.pc<0 && w.mma==bm*bn*k/(8*16*8*16),"warp mma total");
            different+=w.events!=first.events;
        }
    }
    for(const auto& e:first.events)order<<e.tag<<','<<e.index<<','<<e.slot<<','<<e.hmma<<'\n';
    table.close();order.close();
    check(table.good()&&order.good(),"output");
    std::cout<<"{\"ctas\":"<<ctas.size()<<",\"warps\":"<<ctas.size()*8
             <<",\"stripe_rows\":32,\"instructions\":"<<lines<<",\"order_mismatches\":"<<different
             <<",\"hmma_per_warp\":"<<first.mma<<"}\n";
    check(!different,"warp signatures differ");
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
