// Collect normalized warp programs and their actual CTA bases from NVBit v5.
// Consecutive polls are counted, never replayed as an input-dependent duration.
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


struct Record {
    char kind;
    int pc,hmma,arg;
    U addr=0,mask=0;
    int pattern=-1;
};
struct Warp {
    int h=0, pc=-1, polls=0;
    U shared=0;
    std::vector<Record> records;
};
struct Block {
    std::array<Warp,8> warps;
    U a=~U{0},b=~U{0},c=~U{0},flag=~U{0};
    U& anchor(char tag) {
        switch(tag){
        case 'A': return a;
        case 'T': return b;
        case 'R': case 'S': return c;
        default: return flag;
        }
    }
};

int main(int argc,char**argv) try {
    check(argc==9,"reader out_prefix gx gy gz warps bm bn bk");
    std::string prefix=argv[1];
    int gx=std::stoi(argv[2]),gy=std::stoi(argv[3]),gz=std::stoi(argv[4]);
    int nw=std::stoi(argv[5]),bm=std::stoi(argv[6]),bn=std::stoi(argv[7]),bk=std::stoi(argv[8]);
    check((nw==4||nw==8)&&gx>0&&gy>0&&gz>1&&uint64_t(gx)*gy*gz<=8192,"unsupported grid");
    check((bk==64||bk==32)&&(bm==64||bm==128||bm==256)&&(bn==128||bn==256),"tile size");
    const U span=2*(bm+bn)*bk;
    std::vector<Block> blocks(gx*gy*gz);
    std::map<std::vector<int>,int> patterns;
    size_t lines=0;
    char buf[4096];
    while(fgets(buf,sizeof(buf),stdin)){
        auto len=strlen(buf);
        check(len&&buf[len-1]=='\n',"truncated trace");
        if(buf[0]<'0'||buf[0]>'9') continue;
        ++lines;
        Line l{buf,buf+len};
        int x=l.number(),y=l.number(),z=l.number(),w=l.number();
        check(x>=0&&y>=0&&z>=0&&w>=0&&x<gx&&y<gy&&z<gz&&w<nw,"bad PID");
        auto& b=blocks[x+gx*(y+gy*z)];
        auto& a=b.warps[w];
        int pc=l.number(16);auto mask=l.number(16);
        if(!mask)continue;
        for(auto d=l.number();d;--d)l.next();
        auto op=l.next();
        if(op=="HMMA.16816.F32.BF16"){check(mask==0xffffffff,"masked HMMA");++a.h;continue;}
        auto mark=[&](char tag,int arg=0){a.records.push_back({tag,pc,a.h,arg});};
        if(op=="LDGDEPBAR"){mark('G');continue;}
        if(op.starts_with("BAR.SYNC")){mark('B');continue;}
        if(op.starts_with("MEMBAR.")){mark('F');continue;}
        if(op=="DEPBAR.LE"){check(l.number()==0&&l.number()==0,"dependency");mark('W',l.number());continue;}
        bool cp=op.starts_with("LDGSTS."),sm=op.starts_with("LDSM.");
        bool rd=op.starts_with("LDG."),wr=op.starts_with("STG.");
        if(!cp&&!sm&&!rd&&!wr){
            check(!op.starts_with("HMMA")&&!op.starts_with("ATOM")&&!op.starts_with("RED.")
                  &&!op.starts_with("LDL.")&&!op.starts_with("STL."),"unclassified access");
            continue;
        }
        for(auto d=l.number();d;--d)l.next();
        int width=l.number(),mode=l.number();
        U addr=l.number(16);
        if(sm){mark('L',addr/span);continue;}
        if(cp&&addr<0x100000){
            check(a.pc<0,"two shared copies");
            a.pc=pc;a.shared=addr;
            continue;
        }
        check((mode==1||mode==2)&&mask<=0xffffffff,"unsupported address mode");
        char tag; int arg=width;
        if(cp){
            check(pc==a.pc&&width==16,"copy pairing");
            a.pc=-1;
            tag=a.shared%span<2U*bn*bk?'T':'A';
            arg=a.shared/span;
        }else{
            if(!((width==4||width==8)&&((wr&&width==8)||op.find("STRONG")!=std::string_view::npos)))
                throw std::runtime_error("unclassified global access: "+std::string(buf));
            tag=width==4?(rd?'Q':'P'):(rd?'R':'S');
        }
        const int active=std::popcount(mask);
        int stride=mode==1?l.delta():0;
        std::vector<int> pattern(active);
        for(int i=1;i<active;i++)pattern[i]=pattern[i-1]+(mode==1?stride:l.delta());
        int pat=patterns.try_emplace(pattern,int(patterns.size())).first->second;
        auto& anchor=b.anchor(tag);
        anchor=std::min(anchor,addr);
        if(tag=='P'||tag=='Q') {
            check(anchor==addr&&pattern.back()==0,"non-broadcast flag");
            if(tag=='Q'){
                ++a.polls;
                if(!a.records.empty()&&a.records.back().kind=='Q'){
                    auto& last=a.records.back();
                    check(last.pc==pc&&last.hmma==a.h&&last.addr==addr,"changed polling");
                    continue;
                }
            }
        }
        a.records.push_back({tag,pc,a.h,arg,addr,mask,pat});
    }
    check(feof(stdin)&&lines,"missing input");
    std::ofstream out(prefix+".warps.csv"),ops(prefix+".ops.csv"),pats(prefix+".patterns.csv");
    out<<"x,y,z,w,A,B,C,flag,hmma,polls,signature\n";
    ops<<"signature,event,pc,h,arg,base,mask,pattern\n";
    pats<<"id,deltas\n";
    for(auto& [pattern,id]:patterns){
        pats<<id<<',';
        for(int offset:pattern)pats<<offset<<' ';
        pats<<'\n';
    }
    std::map<std::string,int> signatures;
    for(int z=0;z<gz;z++)for(int y=0;y<gy;y++)for(int x=0;x<gx;x++){
        auto& b=blocks[x+gx*(y+gy*z)];
        check(b.a!=~U{0}&&b.b!=~U{0}&&b.c!=~U{0}&&b.flag!=~U{0},"missing CTA anchor");
        for(int w=0;w<nw;w++){
            auto& a=b.warps[w];
            check(a.pc<0&&a.h>0,"unfinished warp");
            std::ostringstream os;
            for(const auto& r:a.records){
                U base=r.pattern<0?0:r.addr-b.anchor(r.kind);
                os<<r.kind<<','<<r.pc<<','<<r.hmma<<','<<r.arg<<','<<base<<','<<r.mask<<','<<r.pattern<<'\n';
            }
            auto [it,fresh]=signatures.try_emplace(os.str(),int(signatures.size()));
            if(fresh){
                std::istringstream rows(it->first);
                std::string row;
                while(std::getline(rows,row))ops<<it->second<<','<<row<<'\n';
            }
            out<<x<<','<<y<<','<<z<<','<<w<<','<<b.a<<','<<b.b<<','<<b.c<<','<<b.flag<<','
               <<a.h<<','<<a.polls<<','<<it->second<<'\n';
        }
    }
    out.close();ops.close();pats.close();check(out&&ops&&pats,"output failure");
    std::cout<<"{\"records\":"<<lines<<",\"warp_programs\":"<<signatures.size()<<",\"lane_patterns\":"<<patterns.size()<<"}\n";
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
