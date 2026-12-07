// Actual CUDA router + gated prior graph replay against the independent host oracle.
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/core/p2_route_policy.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

using namespace strata::core::p2;
using namespace strata::kernels;
static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); }
}
static void require(bool ok) { if (!ok) { std::fputs("P2 CUDA parity failed\n", stderr); std::exit(1); } }
template<class T> static T* device(size_t n) {
    T* p = nullptr; ck(cudaMalloc(reinterpret_cast<void**>(&p), n*sizeof(T))); return p;
}
template<class T> static T* mapped(size_t n, T*& alias) {
    T* p = nullptr; ck(cudaHostAlloc(reinterpret_cast<void**>(&p), n*sizeof(T), cudaHostAllocMapped));
    ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&alias), p, 0)); return p;
}
static void finish(cudaStream_t stream, cudaEvent_t event) {
    ck(cudaEventRecord(event, stream));
    cudaError_t e;
    while ((e = cudaEventQuery(event)) == cudaErrorNotReady) std::this_thread::yield();
    ck(e);
}
static void test(int E, int K) {
    constexpr int T=2;
    std::vector<float> z(T*E);
    std::vector<int32_t> res(E,-1);
    for (int t=0;t<T;++t) for (int e=0;e<E;++e) z[t*E+e]=-float(e)*.01f;
    // One near candidate, one outside the candidate window. Keep top anchor cold.
    res[K]=0; res[K+4]=1;
    float* dz=device<float>(z.size()); int32_t* dr=device<int32_t>(E);
    int32_t* di=device<int32_t>(T*K); float* dw=device<float>(T*K);
    PriorRow* ds=nullptr; PriorRow* hs=mapped<PriorRow>(T,ds);
    float* mw=nullptr; float* hw=mapped<float>(T*K,mw);
    ck(cudaMemcpy(dz,z.data(),z.size()*sizeof(float),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dr,res.data(),res.size()*sizeof(int32_t),cudaMemcpyHostToDevice));
    cudaStream_t stream; cudaEvent_t event;
    ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    ck(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
    PriorParams p{2,4,2,.05,.5};
    PriorConfig oracle{true,2,4,2,.05,.5};
    cudaGraph_t graph; cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    router_top10(dz,T,E,K,di,dw,stream);
    route_gated_prior(dz,dr,di,dw,T,E,K,p,ds,stream);
    ck(cudaStreamEndCapture(stream,&graph));
    ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    std::vector<int32_t> ids(T*K), expected(T*K);
    std::vector<float> w(T*K), ew(T*K);
    for (int replay=0;replay<3;++replay) {
        // Vary residency on the same captured graph, including no-op and margin rejection.
        if (replay==1) res[K]=-1;
        if (replay==2) { res[K+2]=0; for (int t=0;t<T;++t) for (int e=K;e<E;++e) z[t*E+e]-=.1f; }
        ck(cudaMemcpy(dr,res.data(),res.size()*sizeof(int32_t),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dz,z.data(),z.size()*sizeof(float),cudaMemcpyHostToDevice));
        router_top10(dz,T,E,K,di,dw,stream); finish(stream,event);
        ck(cudaMemcpy(expected.data(),di,expected.size()*sizeof(int32_t),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(ew.data(),dw,ew.size()*sizeof(float),cudaMemcpyDeviceToHost));
        PriorStats ref[T];
        for (int t=0;t<T;++t) ref[t]=gated_prior(std::span<const float>(z.data()+t*E,E),res,
            std::span<int32_t>(expected.data()+t*K,K),std::span<float>(ew.data()+t*K,K),oracle);
        ck(cudaGraphLaunch(exec,stream)); finish(stream,event);
        ck(cudaMemcpy(ids.data(),di,ids.size()*sizeof(int32_t),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(w.data(),dw,w.size()*sizeof(float),cudaMemcpyDeviceToHost));
        require(ids==expected);
        for (int j=0;j<T*K;++j) require(std::abs(w[j]-ew[j])<1e-6);
        for (int t=0;t<T;++t) {
            require(hs[t].rows==K && hs[t].swaps==int(ref[t].swaps) &&
                    hs[t].hits_after==int(ref[t].hits_after) &&
                    hs[t].margin_blocked==int(ref[t].margin_blocked) &&
                    hs[t].anchor_blocked==int(ref[t].anchor_blocked));
            if (replay==0) require(hs[t].swaps==1);
            if (replay==1) require(hs[t].swaps==0);
            if (replay==2) require(hs[t].swaps==0 && hs[t].margin_blocked>0);
        }
        // Exercise the exact CPU pruning helper and mapped return kernel.
        std::memcpy(hw,w.data(),w.size()*sizeof(float));
        std::vector<int32_t> kind(K,0); kind[K-1]=-1;
        RuntimeStats s;
        for (int t=0;t<T;++t) { kind[K-1]=-1; prune_cpu_row(hw+t*K,kind.data(),K,{2,1,.5,.5},false,s); }
        require(s.dropped==T);
        route_return_weights(dw,mw,T*K,stream); finish(stream,event);
        ck(cudaMemcpy(w.data(),dw,w.size()*sizeof(float),cudaMemcpyDeviceToHost));
        require(std::memcmp(w.data(),hw,w.size()*sizeof(float))==0);
    }
    ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph)); ck(cudaEventDestroy(event)); ck(cudaStreamDestroy(stream));
    ck(cudaFreeHost(hs)); ck(cudaFreeHost(hw)); ck(cudaFree(dz)); ck(cudaFree(dr)); ck(cudaFree(di)); ck(cudaFree(dw));
}
int main() {
    int n=0; if (cudaGetDeviceCount(&n)!=cudaSuccess || n==0) return 77;
    test(384,8); test(256,10); test(512,16);
    std::puts("PASS: P2 generic CUDA graph replay and mapped weight return");
}
