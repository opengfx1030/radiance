#pragma once

#include "rad_abi.h"
#include "rad_encoding.h"
#include <hip/hip_runtime_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void require(bool condition, const std::string& text) {
    if (!condition) throw std::runtime_error(text);
}
void hip_ok(hipError_t rc, const char* what) {
    if (rc != hipSuccess) throw std::runtime_error(std::string(what)+": "+hipGetErrorString(rc));
}
struct Device {
    void* p = nullptr;
    explicit Device(size_t n) { hip_ok(hipMalloc(&p,n),"hipMalloc"); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    void upload(const void* h,size_t n) { hip_ok(hipMemcpy(p,h,n,hipMemcpyHostToDevice),"upload"); }
};
RadTensor tensor(void* data,uint32_t dtype,int64_t n,int64_t k) {
    RadTensor t{};
    t.data=data; t.dtype=dtype; t.rank=2;
    t.shape[0]=n; t.shape[1]=k; t.stride[0]=k; t.stride[1]=1;
    return t;
}
RadParam integer(const char* key,int64_t val) {
    RadParam p{}; p.key=key; p.kind=RAD_P_INT; p.ival=val; return p;
}
RadParam string(const char* key,const char* val) {
    RadParam p{}; p.key=key; p.kind=RAD_P_STR; p.sval=val; return p;
}
struct Plugin {
    void* handle;
    int (*count)();
    const RadKernelInfo* (*at)(int);
    explicit Plugin(const char* path) {
        handle=dlopen(path,RTLD_NOW|RTLD_LOCAL);
        require(handle!=nullptr,handle?"":dlerror());
        auto abi=reinterpret_cast<uint32_t(*)()>(dlsym(handle,"rad_plugin_abi_version"));
        count=reinterpret_cast<int(*)()>(dlsym(handle,"rad_kernel_count"));
        at=reinterpret_cast<const RadKernelInfo*(*)(int)>(dlsym(handle,"rad_kernel_at"));
        require(abi && count && at && abi()==RAD_ABI_VERSION,"plugin ABI");
    }
    const RadKernelInfo* find(const std::string& name) const {
        for (int i=0;i<count();++i)
            if (name==at(i)->name) return at(i);
        throw std::runtime_error("missing row "+name);
    }
};
void call(const RadKernelInfo* row,RadArgs& a,hipStream_t stream) {
    int rc=row->launch(&a,(RadStream)stream);
    if (rc!=RAD_OK) throw std::runtime_error(std::string(row->name)+" rc="+std::to_string(rc));
}
template<size_t NT,size_t NP>
RadArgs arguments(std::array<RadTensor,NT>& tensors,std::array<RadParam,NP>& params) {
    RadArgs a{}; a.t=tensors.data(); a.n_t=NT; a.p=params.data(); a.n_p=NP; a.world_size=1;
    return a;
}
