#include "strata/core/p2_route_runtime.hpp"
#include "strata/core/p2_route_policy.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
using namespace strata::core::p2;
static std::map<std::string,std::string> env;
static const char* get(const char* k) { auto i=env.find(k); return i==env.end()?nullptr:i->second.c_str(); }
int main() {
    auto c=parse_runtime(get); assert(!c.on() && c.error.empty());
    env={{"STRATA_PRIOR_GATED","1"},{"STRATA_PRIOR_CAND_WINDOW","4"},{"STRATA_PRIOR_MAX_SWAPS","2"},
         {"STRATA_PRIOR_REMOVED_MASS_MAX","0.05"},{"STRATA_PRIOR_MARGIN_MAX","0.1"},
         {"STRATA_MISS_TOPK","1"},{"STRATA_MISS_TOPK_MIN_KEEP","3"},{"STRATA_MISS_TOPK_MAX_DROP","2"},
         {"STRATA_MISS_TOPK_MASS",".95"},{"STRATA_MISS_TOPK_MAX_W",".025"},{"STRATA_MISS_TOPK_PROTECT_LAYERS","first,3,last"}};
    c=parse_runtime(get); assert(c.error.empty() && c.geometry(384,8,20) && !c.geometry(8,6,20));
    assert(c.protected_layer(0,20) && c.protected_layer(3,20) && c.protected_layer(19,20) && !c.protected_layer(2,20));
    for (const char* invalid : {"nan","inf","-0.2","1.01","0.1junk",""}) {
        env["STRATA_MISS_TOPK_MASS"]=invalid; assert(!parse_runtime(get).error.empty());
    }
    env["STRATA_MISS_TOPK_MASS"]=".95"; env["STRATA_ROUTE_PRIOR"]="0.5"; assert(!parse_runtime(get).error.empty());
    env.erase("STRATA_ROUTE_PRIOR"); env["STRATA_PRIOR_PROTECT_TOP"]="1"; assert(!parse_runtime(get).error.empty());
    env["STRATA_PRIOR_PROTECT_TOP"]="2"; env["STRATA_MISS_TOPK_PROTECT_LAYERS"]="1,"; assert(!parse_runtime(get).error.empty());
    { const int32_t ids[]={1,2,1,1,2,3}; int32_t kind[]={-1,-1,-1,-1,0,1};
      assert(cpu_job_count(ids,kind,6,2)==3);
      kind[2]=-3; assert(cpu_job_count(ids,kind,6,2)==2);
      kind[1]=-3; assert(cpu_job_count(ids,kind,6,2)==1); }
    std::mt19937 rng(42);
    for (int n=0;n<4000;++n) {
        const int k=4+int(rng()%24); std::vector<float> w(k), orig;
        std::vector<int32_t> kind(k); std::vector<uint8_t> cpu(k);
        for (int j=0;j<k;++j) { w[j]=float(1+rng()%100); kind[j]=int(rng()%4)-1; cpu[j]=kind[j]==-1; }
        std::sort(w.begin(),w.end(),std::greater<float>{}); const double sum=std::accumulate(w.begin(),w.end(),0.0);
        for (float& x:w) x=float(x/sum);
        orig=w; auto oracle=w; auto before=kind;
        RuntimeStats s; const bool protect=n%7==0;
        RuntimeMiss m{2,2,.95,.025};
        prune_cpu_row(w.data(),kind.data(),k,m,protect,s);
        auto ref=miss_topk(oracle,cpu,{true,2,.95,.025,2},protect);
        assert(s.dropped==ref.dropped && std::abs(s.dropped_mass-ref.dropped_mass)<1e-12);
        assert(std::abs(std::accumulate(w.begin(),w.end(),0.0)-std::accumulate(orig.begin(),orig.end(),0.0))<1e-6);
        double actual=0, unscaled=0; size_t jobs=0;
        for (int j=0;j<k;++j) {
            assert(std::abs(w[j]-oracle[j])<1e-7);
            if (j<2 || before[j]!=-1 || protect) assert(kind[j]==before[j]);
            if (kind[j]==-3) assert(w[j]==0 && before[j]==-1);
            if (kind[j]==-1) ++jobs;
            const double expert=double(j-3)/k;
            actual+=w[j]*expert;
            if (kind[j]!=-3) unscaled+=orig[j]*expert;
        }
        assert(jobs+s.dropped==s.cpu_rows);
        assert(std::abs(actual-unscaled/(1-s.dropped_mass))<1e-6);
        if (!s.dropped) assert(std::memcmp(w.data(),orig.data(),k*sizeof(float))==0);
    }
    std::cout<<"PASS: runtime env/geometry rejection, final CPU kind filtering, scale identity, 4000 oracle rows\n";
}
