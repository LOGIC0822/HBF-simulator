// Offline check of SM80 BF16 narrow GEMMs. Compare every warp's
// relevant program exactly after removing its CTA's column offset. The trace
// may expose out-of-view addresses in masked or zero-filled tail tiles.
#include <algorithm>
#include <bit>
#include <map>
#include <sstream>
#include <string>
#include <array>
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



struct Row {
    char kind;
    int pc,h,extra,mask_width;
    U addr,mask;
    int pattern;
    bool operator==(const Row&) const=default;
};
struct Warp {
    std::vector<Row> rows;
    int h=0,pc=-1,shared=-1;
};
struct CTA {
    std::array<Warp,4> warps;
    int column=-1;
    void match(int tile,int n) {
        if(column<0) column=tile;
        check(column==tile&&tile>=0&&tile<n,"inconsistent weight or output tile");
    }
};

int main(int argc,char**argv) try {
    check((argc>=10&&argc<=12),"reader prefix gx gy k A B C depth cutlass [columns [rows]]");
    std::string prefix=argv[1];
    int gx=std::stoi(argv[2]),gy=std::stoi(argv[3]),k=std::stoi(argv[4]);
    U A=std::stoull(argv[5]),B=std::stoull(argv[6]),C=std::stoull(argv[7]);
    int depth=std::stoi(argv[8]),cutlass=std::stoi(argv[9]);
    const int m=argc==12?std::stoi(argv[11]):1;
    check(m==1||m==2||m==3||m==4,"unsupported live rows");
    const int columns=argc>=11?std::stoi(argv[10]):64;
    check(columns==64 || (columns==128 && !cutlass && (depth==6 || (depth==3 && (m==2||m==3||m==4)))),"unsupported tile");
    const int slot=(columns+64)*64*2;
    const U result_bytes=2*columns;
    check(gx>0&&gx<8192&&gy>0&&gy<=128&&gx*gy<=8192&&k>0&&k<=65536&&k%64==0
          &&(depth==5||depth==6||((m==2||m==3||m==4)&&depth==3&&columns==128))&&(!cutlass||depth==6),"unsupported shape");
    std::vector<CTA> ctas(gx*gy);
    std::map<std::vector<int>,int> patterns;
    U span=result_bytes*k;
    char buf[4096];
    size_t lines=0;
    while(fgets(buf,sizeof(buf),stdin)){
        auto n=strlen(buf);
        check(n&&buf[n-1]=='\n',"incomplete record");
        if(buf[0]<'0'||buf[0]>'9') continue;
        ++lines;
        Line l{buf,buf+n};
        auto x=l.number(),y=l.number(),z=l.number(),w=l.number();
        check(x<U(gx)&&y<U(gy)&&z==0&&w<4,"invalid PID");
        auto& cta=ctas[x+y*gx];
        auto& a=cta.warps[w];
        int pc=l.number(16); U mask=l.number(16);
        if(!mask)continue;
        check(mask<=0xffffffff,"invalid mask");
        for(auto i=l.number();i;--i)l.next();
        auto op=l.next();
        auto mark=[&](char kind,int extra=0){
            a.rows.push_back({kind,pc,a.h,extra,0,0,mask,-1});
        };
        if(op=="HMMA.16816.F32.BF16"){check(mask==0xffffffff,"predicated HMMA");++a.h;continue;}
        if(op=="LDGDEPBAR"){mark('G');continue;}
        if(op=="DEPBAR.LE"){
            check(l.number()==0&&l.number()==0,"unexpected depbar");
            mark('W',int(l.number()));continue;
        }
        if(op.starts_with("BAR.SYNC")){mark('B');continue;}
        if(op=="SHFL.IDX"){mark('X');continue;}
        if(op=="FADD"){mark('F',std::popcount(mask));continue;}
        bool cp=op.starts_with("LDGSTS."),st=op.starts_with("STG.");
        bool mat=op.starts_with("LDSM."),rd=op.starts_with("LDS."),wr=op=="STS"||op.starts_with("STS.");
        if(!cp&&!st&&!rd&&!wr&&!mat){
            if(op.starts_with("LD")||op.starts_with("ST")||op.starts_with("ATOM")||
               op.starts_with("RED.")||op.starts_with("HMMA")||op.starts_with("SHFL"))
                throw std::runtime_error("unclassified access: "+std::string(buf));
            continue;
        }
        for(auto i=l.number();i;--i)l.next();
        int width=l.number(),mode=l.number();
        U addr=l.number(16);
        if(rd||wr||mat){
            check(addr<U(depth*slot),"shared bounds");
            mark(mat?'L':rd?'D':'U',int(addr));
            continue;
        }
        if(cp&&addr<0x100000){
            check(a.pc<0&&addr<U(depth*slot),"unpaired shared address");
            a.pc=pc;a.shared=int(addr);continue;
        }
        check((mode==1||mode==2)&&(st?(width==8||width==16):(width==16&&pc==a.pc)),"global copy");
        U base=0;
        char kind;
        if(st){
            check(addr>=C,"output address");
            check(addr-C<m*U(gx*gy)*result_bytes,"bad output offset");
            int tile=int((addr-C)/result_bytes%(gx*gy));
            cta.match(tile,gx*gy);
            base=C+result_bytes*tile;kind='S';
        }else{
            bool weight=cutlass?a.shared>=depth*8192:a.shared%slot<columns*128;
            if(weight){
                check(addr>=B,"weight address");
                check(addr-B<gx*gy*span,"bad weight offset");
                int tile=int((addr-B)/span);
                cta.match(tile,gx*gy);
                base=B+span*tile;kind='T';
            }else{base=A;kind='A';}
            a.pc=-1;
        }
        int stride=mode==1?l.delta():0;
        std::vector<int> offsets(std::popcount(mask));
        for(size_t i=0;i<offsets.size();i++){
            if(i)offsets[i]=offsets[i-1]+(mode==1?stride:l.delta());
            U lane=addr+offsets[i];
            // Keep the true output pitch. Both live rows must target this CTA's columns.
            const U pitch=gx*gy*result_bytes;
            bool in_view=st ? (lane>=C && lane-C<m*pitch && (lane-base)%pitch+width<=result_bytes)
                            : (lane-base+width<=(kind=='T'?span:128ULL*k));
            check(lane>=base&&in_view&&(lane-base)%width==0,
                  "lane outside padded tile");
        }
        int id=patterns.try_emplace(offsets,int(patterns.size())).first->second;
        a.rows.push_back({kind,pc,a.h,st?-1:a.shared,width,addr-base,mask,id});
    }
    check(feof(stdin)&&lines,"trace error");
    std::ofstream map(prefix+".map.csv"),ops(prefix+".ops.csv"),pat(prefix+".patterns.csv");
    map<<"x,y,column\n";
    ops<<"warp,event,pc,h,arg,width,base,mask,pattern\n";
    pat<<"id,deltas\n";
    for(auto& [p,id]:patterns){
        pat<<id<<',';
        for(int v:p)pat<<v<<' ';
        pat<<'\n';
    }
    std::vector<int> seen(gx*gy);
    for(int i=0;i<gx*gy;i++){
        auto& t=ctas[i];
        check(t.column>=0&&!seen[t.column]++,"nonbijective CTA map");
        map<<i%gx<<','<<i/gx<<','<<t.column<<'\n';
        for(int w=0;w<4;w++){
            auto& a=t.warps[w];
            check(a.pc<0&&a.h==k*columns/128,"incomplete HMMA or copy");
            check(a.rows==ctas[0].warps[w].rows,"unexpected warp variation");
            if(!i)for(auto& r:a.rows)
                ops<<w<<','<<r.kind<<','<<r.pc<<','<<r.h<<','<<r.extra<<','<<r.mask_width<<','
                   <<r.addr<<','<<r.mask<<','<<r.pattern<<'\n';
        }
    }
    map.close();pat.close();ops.close();check(map&&pat&&ops,"write failed");
    std::cout<<"{\"records\":"<<lines<<",\"warps\":"<<gx*gy*4<<",\"hmma_per_warp\":"<<k*columns/128<<"}\n";
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
