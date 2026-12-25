// Synthetic production-geometry routed IQR parity and residency benchmark.
#include "gfx1030_fixture.h"
#include "rad_plugin.h"
#include <cmath>
#include <cstring>
#include <memory>
#include <iomanip>
#include <numeric>
#include <random>

namespace {
constexpr int Mtok=2048, TopK=6, Tr=Mtok*TopK, Poison=0x5a5a;
struct Projection { const char* name; int n,k,parts; bool sorted; int m() const {return sorted?Tr:Mtok;} };
constexpr Projection Gate{"gate",4608,5120,2,false}, Down{"down",5120,2304,1,true};

struct Routing {
    std::vector<int32_t> sorted, off;
    int first,last,small,medium,large;
};
Routing make_route(int e, int kind) {
    // Three synthetic routing distributions, with the live local count near 1/4 of all slots.
    const int first=kind==2?173:0, count=kind==2?2048:3072;
    std::mt19937 rng(0x94da408u+kind);
    std::vector<int> slots(Tr); std::iota(slots.begin(),slots.end(),0);
    std::shuffle(slots.begin(),slots.end(),rng); slots.resize(count);
    std::vector<std::vector<int>> rows(e);
    std::vector<std::vector<int>> token_experts(Mtok);
    for (int slot:slots) {
        auto& used=token_experts[slot/TopK];
        int expert;
        do {
            expert=kind==1 && rng()%3==0 ? int(rng()%15) : int(rng()%e);
        } while (std::find(used.begin(),used.end(),expert)!=used.end());
        used.push_back(expert); rows[expert].push_back(slot);
    }
    Routing result{std::vector<int32_t>(Tr,-1),std::vector<int32_t>(e+1),first,first+count,0,0,0};
    int cursor=first;
    for (int expert=0;expert<e;++expert) {
        auto& r=rows[expert];std::sort(r.begin(),r.end());result.off[expert]=cursor;
        std::copy(r.begin(),r.end(),result.sorted.begin()+cursor);cursor+=r.size();
        result.large+=r.size()/64; const size_t rem=r.size()%64;
        if(rem>32) ++result.large;else if(rem>16) ++result.medium;else if(rem>0) ++result.small;
    }
    result.off[e]=cursor;
    require(cursor==result.last,"route extent");
    std::vector<uint8_t> seen(Tr);
    for(int i=result.first;i<result.last;++i) {
        require(result.sorted[i]>=0 && result.sorted[i]<Tr && !seen[result.sorted[i]],"duplicate/invalid slot");
        seen[result.sorted[i]]=1;
    }
    return result;
}

struct Planes {
    RadEncoding enc{};
    std::vector<std::vector<uint8_t>> bytes;
    std::vector<int64_t> rows, cols;
    int find(const char* role) const {return rad_enc_find(&enc,role);}
    RadTensor t(int i) const {auto v=tensor(const_cast<uint8_t*>(bytes[i].data()),enc.plane[i].dtype,rows[i],cols[i]);rad_tensor_pack(&v);return v;}
    void alloc(int n,int k) {
        for(int i=0;i<enc.n_planes;++i) {
            int64_t r,c;rad_enc_plane_dims(&enc.plane[i],n,k,&r,&c);rows.push_back(r);cols.push_back(c);
            bytes.emplace_back(r*rad_enc_row_bytes(enc.plane[i].dtype,c),0);
        }
    }
};
Planes mkplanes(const Projection& p,int cls) {
    Planes v;rad_enc_clear(&v.enc);rad_enc_copy_str(v.enc.scheme,"trellis");
    rad_enc_add_plane(&v.enc,"codes",RAD_U2,1,1);rad_enc_add_plane(&v.enc,"scale",RAD_F32,1,0);
    int id=rad_enc_add_table(&v.enc,"trellis",RAD_I8,1<<15,1);v.enc.plane[id].block[0]=256;v.enc.plane[id].block[1]=0;
    rad_enc_add_table(&v.enc,"trellis.mad",RAD_U32,2,1);rad_enc_add_plane(&v.enc,"scale.col",RAD_F32,0,128);
    rad_enc_copy_str(v.enc.transform,"fwht128");v.alloc(p.n,p.k);
    std::mt19937 rng(0x520b9cd+cls);for(auto& b:v.bytes[v.find("codes")]) b=uint8_t(rng());
    constexpr uint32_t a=0xB5297Bu,b=0x2545F491u;std::array<uint32_t,2> ab{a,b};
    std::memcpy(v.bytes[v.find("trellis.mad")].data(),ab.data(),sizeof(ab));
    for(uint32_t st=0;st<(1u<<15);++st) {
        const uint32_t h=((st&0xffffffu)*a+b)&0x3f3f3f3fu;
        v.bytes[id][st]=uint8_t(int((h&255)+((h>>8)&255)+((h>>16)&255)+(h>>24))-126);
    }
    for(int i=0;i<p.k/128;++i) {
        const float val=1.0f+(i%7)*0.03125f;
        std::memcpy(v.bytes[v.find("scale.col")].data()+size_t(i)*4,&val,4);
    }
    return v;
}
void expert_scales(Planes& v,int n,int expert) {
    for(int i=0;i<n;++i) {
        const float value=0.001f+float(expert+1)*0.000003f+float(i%31)*0.000001f;
        std::memcpy(v.bytes[v.find("scale")].data()+size_t(i)*4,&value,4);
    }
}
struct Stored {RadLayout layout{};std::vector<uint8_t> bytes;};
Stored store(const RadKernelInfo* row,const std::vector<RadParam>& params,int operand,const Planes& p,std::initializer_list<const char*> roles) {
    int sel[RAD_ENC_MAX_PLANES],n=0;RadTensor pt[RAD_ENC_MAX_PLANES];
    for(auto role:roles) {sel[n]=p.find(role);require(sel[n]>=0,"role missing");pt[n]=p.t(sel[n]);++n;}
    Stored s; require(row->layout(params.data(),params.size(),operand,&p.enc,sel,pt,n,&s.layout)==RAD_OK && s.layout.bytes>0,"IQR layout");
    s.bytes.resize(s.layout.bytes);
    require(row->relayout(params.data(),params.size(),operand,&p.enc,sel,pt,n,s.bytes.data(),s.layout.bytes)==RAD_OK,"IQR relayout");
    return s;
}
std::vector<RadParam> params(const Projection& p,int e) {
    return {integer("M",Mtok),integer("N",p.n),integer("K",p.k),integer("N_odd",p.n),integer("K_odd",p.k),
            integer("group",128),integer("a_group",128),integer("top_k",TopK),integer("n_expert",e),integer("parts",p.parts),
            integer("no_zero_tail",1),string("dtype","i8a8h"),string("a_order",p.sorted?"sorted":"token")};
}
RadTensor table_tensor(void* data,uint32_t dtype,int cnt,int n,int k) {
    RadTensor t{};t.data=data;t.dtype=dtype;t.rank=3;t.shape[0]=cnt;t.shape[1]=n;t.shape[2]=k;
    t.stride[0]=0;t.stride[1]=k;t.stride[2]=1;return t;
}
RadTensor vector_tensor(void* data,int n) {RadTensor t{};t.data=data;t.dtype=RAD_I32;t.rank=1;t.shape[0]=n;t.stride[0]=1;return t;}

struct WeightBuffer {
    void* host=nullptr;void* gpu=nullptr;bool pinned=false;
    WeightBuffer(size_t bytes,bool on_host):pinned(on_host) {
        if(pinned) {
            hip_ok(hipHostMalloc(&host,bytes,hipHostMallocMapped),"pinned weights alloc");
            hip_ok(hipHostGetDevicePointer(&gpu,host,0),"pinned weight GPU address");
        } else hip_ok(hipMalloc(&gpu,bytes),"device weights alloc");
    }
    ~WeightBuffer(){if(pinned && host) (void)hipHostFree(host);else if(gpu) (void)hipFree(gpu);}
    WeightBuffer(const WeightBuffer&)=delete;
    void put(size_t offset,const std::vector<uint8_t>& v) {
        if(pinned) std::memcpy(static_cast<char*>(host)+offset,v.data(),v.size());
        else hip_ok(hipMemcpy(static_cast<char*>(gpu)+offset,v.data(),v.size(),hipMemcpyHostToDevice),"weight copy");
    }
};
struct WeightClass {
    uint32_t w_dtype,s_dtype;int cnt;
    std::unique_ptr<WeightBuffer> w,s;
    std::unique_ptr<Device> wp,sp;
    WeightClass(const RadKernelInfo* row,const Projection& p,int e,int cls,bool host,const std::vector<RadParam>& ps):cnt((e+1-cls)/2) {
        auto raw=mkplanes(p,cls);expert_scales(raw,p.n,cls);
        auto wc=store(row,ps,cls?6:2,raw,{"codes","trellis","trellis.mad"});
        auto ws=store(row,ps,cls?7:3,raw,{"scale","scale.col"});
        w_dtype=wc.layout.dtype;s_dtype=ws.layout.dtype;
        require(w_dtype==0x4230f026u && s_dtype==0x5230f026u,"relayout dtype differs from measured B2/L15 run256");
        size_t w_pitch=(wc.bytes.size()+255)&~size_t(255),s_pitch=(ws.bytes.size()+255)&~size_t(255);
        w=std::make_unique<WeightBuffer>(w_pitch*cnt,host);s=std::make_unique<WeightBuffer>(s_pitch*cnt,host);
        std::vector<void*> wptr(cnt),sptr(cnt);
        for(int j=0;j<cnt;++j) {
            expert_scales(raw,p.n,j*2+cls);
            ws=store(row,ps,cls?7:3,raw,{"scale","scale.col"});
            require(ws.bytes.size()<=s_pitch,"scale pitch changed");
            w->put(j*w_pitch,wc.bytes);s->put(j*s_pitch,ws.bytes);
            wptr[j]=static_cast<char*>(w->gpu)+j*w_pitch;sptr[j]=static_cast<char*>(s->gpu)+j*s_pitch;
        }
        wp=std::make_unique<Device>(cnt*sizeof(void*));sp=std::make_unique<Device>(cnt*sizeof(void*));
        wp->upload(wptr.data(),cnt*sizeof(void*));sp->upload(sptr.data(),cnt*sizeof(void*));
    }
};

void bench_one(const RadKernelInfo* control,const RadKernelInfo* candidate,const Projection& p,int e,bool host,bool trace) {
    auto ps=params(p,e);
    WeightClass wa(control,p,e,0,host,ps),wb(control,p,e,1,host,ps);
    std::mt19937 rng(0xd520afa);std::vector<int8_t> a(size_t(p.m())*p.k);
    std::vector<float> scales(size_t(p.m())*(p.k/128));
    for(auto& x:a)x=int8_t(int(rng()%255)-127);
    for(auto& f:scales)f=0.001f+float(rng()%101)*0.00002f;
    Device x(a.size()),xs(scales.size()*4),y(size_t(Tr)*p.n*2),sorted(Tr*4),off((e+1)*4);
    x.upload(a.data(),a.size());xs.upload(scales.data(),scales.size()*4);
    std::array ts{tensor(x.p,RAD_I8,p.m(),p.k),tensor(xs.p,RAD_F32,p.m(),p.k/128),
        table_tensor(wa.wp->p,wa.w_dtype,wa.cnt,p.n,p.k),table_tensor(wa.sp->p,wa.s_dtype,wa.cnt,p.n,p.k),
        vector_tensor(sorted.p,Tr),vector_tensor(off.p,e+1),table_tensor(wb.wp->p,wb.w_dtype,wb.cnt,p.n,p.k),
        table_tensor(wb.sp->p,wb.s_dtype,wb.cnt,p.n,p.k),tensor(y.p,RAD_BF16,Tr,p.n)};
    RadArgs args{};args.t=ts.data();args.n_t=ts.size();args.p=ps.data();args.n_p=ps.size();args.world_size=1;
    require(control->scratch && candidate->scratch,"scratch hooks");
    auto need=control->scratch(&args);require(need>0 && need==candidate->scratch(&args),"scratch mismatch");
    Device scratch{size_t(need)};args.scratch=scratch.p;args.scratch_bytes=need;
    hipStream_t stream=nullptr;hip_ok(hipStreamCreate(&stream),"stream");
    hipEvent_t start,stop;hip_ok(hipEventCreate(&start),"event begin");hip_ok(hipEventCreate(&stop),"event end");
    std::vector<uint16_t> expected(size_t(Tr)*p.n),got(expected.size());
    for(int kind=0;kind<3;++kind) {
        const auto route=make_route(e,kind);
        sorted.upload(route.sorted.data(),Tr*4);off.upload(route.off.data(),(e+1)*4);
        for(int arm=0;arm<3;++arm) {
            const auto* row=arm==1?candidate:control;
            auto issue=[&]{call(row,args,stream);};
            hip_ok(hipMemsetAsync(y.p,0x5a,got.size()*2,stream),"poison output");issue();
            hip_ok(hipStreamSynchronize(stream),"parity sync");
            hip_ok(hipMemcpy(got.data(),y.p,got.size()*2,hipMemcpyDeviceToHost),"output download");
            for(int r=0;r<Tr;++r) {
                const bool live=r>=route.first && r<route.last;
                const auto* ptr=got.data()+size_t(r)*p.n;
                if(live) require(std::none_of(ptr,ptr+p.n,[&](auto v){return v==Poison;}),"owned output not written");
                else require(std::all_of(ptr,ptr+p.n,[&](auto v){return v==Poison;}),"unowned output mutated");
            }
            if(arm==0) expected=got;else require(got==expected,"full BF16 output mismatch");
            std::cout<<p.name<<','<<p.n<<','<<p.k<<','<<e<<','<<(host?"host":"device")<<','<<kind<<','<<arm<<','
                     <<route.first<<','<<route.last<<','<<route.small<<','<<route.medium<<','<<route.large<<",exact";
            if(trace) {std::cout<<",dispatch-only"<<std::endl;continue;}
            constexpr int iters=6;
            for(int i=0;i<4;++i) issue();hip_ok(hipStreamSynchronize(stream),"warmup");
            for(int rep=0;rep<5;++rep) {
                hip_ok(hipEventRecord(start,stream),"start timing");for(int i=0;i<iters;++i) issue();
                hip_ok(hipEventRecord(stop,stream),"stop timing");hip_ok(hipEventSynchronize(stop),"timing sync");
                float ms=0;hip_ok(hipEventElapsedTime(&ms,start,stop),"elapsed");std::cout<<','<<ms*1000.0/iters;
            }
            std::cout<<std::endl;
        }
    }
    std::vector<int8_t> a_after(a.size());std::vector<float> s_after(scales.size());
    hip_ok(hipMemcpy(a_after.data(),x.p,a.size(),hipMemcpyDeviceToHost),"activation check");
    hip_ok(hipMemcpy(s_after.data(),xs.p,scales.size()*4,hipMemcpyDeviceToHost),"scale check");
    require(a==a_after && std::memcmp(s_after.data(),scales.data(),scales.size()*4)==0,"input mutated");
    hip_ok(hipEventDestroy(start),"event destroy");hip_ok(hipEventDestroy(stop),"event destroy");hip_ok(hipStreamDestroy(stream),"stream destroy");
}
}

int main(int argc,char** argv) {
    try {
        if(argc==2 && std::string(argv[1])=="--plan") {
            for(int e:{78,88,90,92,96})for(int kind=0;kind<3;++kind) {
                auto r=make_route(e,kind);
                std::cout<<"E="<<e<<" route="<<kind<<" owned=["<<r.first<<','<<r.last<<") tiles="<<r.small<<','<<r.medium<<','<<r.large<<'\n';
            }return 0;
        }
        if(argc==3 && std::string(argv[1])=="--layout-check") {
            Plugin control(argv[2]);auto* row=control.find("moe_gemm_iqr");for(auto p:{Gate,Down})for(int cls:{0,1}) {
                auto v=mkplanes(p,cls);expert_scales(v,p.n,cls);
                auto wc=store(row,params(p,90),cls?6:2,v,{"codes","trellis","trellis.mad"});
                auto ws=store(row,params(p,90),cls?7:3,v,{"scale","scale.col"});
                std::cerr<<"layout dtype "<<std::hex<<wc.layout.dtype<<" "<<ws.layout.dtype<<std::dec<<"\n";
                require(wc.layout.dtype==0x4230f026u && ws.layout.dtype==0x5230f026u,"layout dtype mismatch");
                std::cout<<p.name<<","<<cls<<","<<wc.bytes.size()<<","<<ws.bytes.size()<<"\n";
            }return 0;
        }
        require(argc==6 || argc==7,"usage: moe_fixture control.so candidate.so gate|down 90 device|host [--dispatch-only]");
        const std::string name=argv[3], residency=argv[5];require(name=="gate"||name=="down","projection");
        const int e=std::stoi(argv[4]);require(e>=78 && e<=96,"expert count");require(residency=="device"||residency=="host","residency");
        const bool trace=argc==7;require(!trace||std::string(argv[6])=="--dispatch-only","unknown option");
        hip_ok(hipSetDevice(0),"device");Plugin control(argv[1]),candidate(argv[2]);
        const auto* old=control.find("moe_gemm_iqr"),*next=candidate.find("moe_gemm_iqr");
        require(old->launch!=next->launch,"candidate interposed on control");
        std::cout<<std::setprecision(10);
        bench_one(old,next,name=="gate"?Gate:Down,e,residency=="host",trace);
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
