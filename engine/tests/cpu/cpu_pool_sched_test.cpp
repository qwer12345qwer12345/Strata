#include "strata/kernels/cpu/ready_expert_dag.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <thread>
#include <vector>
using strata::kernels::cpu::ReadyExpertDag;
using Kind = ReadyExpertDag::Kind;
using Task = ReadyExpertDag::Task;
static void check(bool ok) { if (!ok) std::abort(); }
struct Plan {
    int gu, dn;
    std::vector<int> g, d;
    Plan(int ne, bool guided, bool fused) {
        const int p = (57 + ne - 1) / ne; // baseline phase_tasks: 3 * 19
        gu = guided ? ReadyExpertDag::guided_parts(20,p,ne) : p;
        dn = guided ? ReadyExpertDag::guided_parts(640,p,ne,3) : p;
        g.resize(gu+1); d.resize(dn+1);
        if (guided) {
            check(ReadyExpertDag::build_guided_bounds(20,gu,g.data()));
            check(ReadyExpertDag::build_guided_bounds(640,dn,d.data()));
            for (int& x:g) x*=32;
            for (int& x:d) x*=4;
        } else {
            for (int i=0;i<=gu;++i) g[i]=fused ? (20*i/gu)*32 : 640*i/gu;
            for (int i=0;i<=dn;++i) d[i]=2560*i/dn;
        }
        check(g.front()==0 && g.back()==640 && d.front()==0 && d.back()==2560);
    }
};
struct Rng { uint32_t x; uint32_t next() { x^=x<<13; x^=x>>17; x^=x<<5; return x; } double unit(){return double(next()%10000)/10000.;} };
struct Event { double at; int worker; Task task; bool operator<(const Event& b) const { return at>b.at || (at==b.at && worker>b.worker); } };
struct Result { double time; int claims, bursts; };
static Result simulate(int ne, unsigned seed, bool guided, bool fused) {
    Rng rng{seed}; Plan plan(ne,guided,fused);
    std::array<double,19> speed{}; std::array<int,19> workers{};
    for(int i=0;i<19;++i){speed[i]=i<8 ? 1.8+0.2*rng.unit():1.;workers[i]=i;}
    for(int i=18;i>0;--i) std::swap(workers[i],workers[rng.next()%unsigned(i+1)]);
    std::vector<double> cost(ne); for(double& x:cost)x=.9+.2*rng.unit();
    std::vector<Task> ready; std::vector<int> left(ne,plan.gu);
    for(int e=ne-1;e>=0;--e)for(int p=plan.gu-1;p>=0;--p)ready.push_back({Kind::Gu,e,p});
    std::vector<int> idle(workers.begin(),workers.end()); std::priority_queue<Event> events;
    auto down=[&](int e){for(int p=plan.dn-1;p>=0;--p)ready.push_back({Kind::Down,e,p});};
    double now=0; int claims=0,bursts=0;
    while(!ready.empty()||!events.empty()) {
        const int contenders=int(std::min(ready.size(),idle.size()));
        if(contenders>1)bursts+=contenders-1; // potential simultaneous claim collisions, not measured CAS failures
        while(!ready.empty()&&!idle.empty()) {
            const Task t=ready.back();ready.pop_back();const int w=idle.front();idle.erase(idle.begin());
            const double work=t.kind==Kind::Gu ? (plan.g[t.part+1]-plan.g[t.part])*2. : t.kind==Kind::Down ? plan.d[t.part+1]-plan.d[t.part]:16.;
            events.push({now+work*cost[t.expert]/speed[w]+1.,w,t});++claims;
        }
        check(!events.empty());auto ev=events.top();events.pop();now=ev.at;idle.push_back(ev.worker);
        if(ev.task.kind==Kind::Gu && --left[ev.task.expert]==0) {
            if(fused)down(ev.task.expert);else ready.push_back({Kind::Quant,ev.task.expert,0});
        }else if(ev.task.kind==Kind::Quant)down(ev.task.expert);
    }
    check(claims==ne*(plan.gu+plan.dn+(fused?0:1)));
    return {now,claims,bursts};
}
static void simulation() {
    constexpr int trials=512;
    std::puts("fused experts mode P50 P95 P99 claims/run contention_proxy/run");
    for(bool fused:{false,true})for(int ne=6;ne<=10;++ne)for(bool guided:{false,true}){
        std::vector<double> times;int claims=0,bursts=0;
        for(unsigned seed=1;seed<=trials;++seed){auto r=simulate(ne,seed*2654435761u,guided,fused);times.push_back(r.time);claims+=r.claims;bursts+=r.bursts;}
        std::sort(times.begin(),times.end());
        std::printf("%d %d %s %.2f %.2f %.2f %.1f %.2f\n",int(fused),ne,guided?"guided":"uniform",times[255],times[486],times[506],double(claims)/trials,double(bursts)/trials);
    }
}
static void stress() {
    constexpr int workers=24,epochs=200,ne=10;
    ReadyExpertDag dag; std::barrier<> start(workers+1),end(workers+1);
    std::array<std::array<int,640>,ne> h{}; std::array<std::array<int,2560>,ne> out{};
    std::array<int,ne> quant{}; std::atomic<int> errors{0}; std::atomic<uint64_t> count{0};
    Plan plan(ne,true,true); bool fused=false; int epoch_value=0;
    std::vector<std::thread> team;
    for(int w=0;w<workers;++w)team.emplace_back([&]{
        for(int ep=0;ep<epochs;++ep){start.arrive_and_wait();Task t{};while(dag.take(0,t)){
            if(t.kind==Kind::Gu){for(int r=plan.g[t.part];r<plan.g[t.part+1];++r)h[t.expert][r]=epoch_value+r;}
            else if(t.kind==Kind::Quant){for(int r=0;r<640;++r)if(h[t.expert][r]!=epoch_value+r)++errors;quant[t.expert]=epoch_value;}
            else {if(!fused&&quant[t.expert]!=epoch_value)++errors;for(int r=0;r<640;++r)if(h[t.expert][r]!=epoch_value+r)++errors;for(int r=plan.d[t.part];r<plan.d[t.part+1];++r)out[t.expert][r]=epoch_value+r;}
            count.fetch_add(1,std::memory_order_relaxed);dag.finish(t);
        }end.arrive_and_wait();}
    });
    uint64_t expected=0;
    for(int ep=0;ep<epochs;++ep){fused=(ep%2)==0;epoch_value=ep+1;for(auto& a:h)a.fill(0);for(auto& a:out)a.fill(0);quant.fill(0);
        dag.reset(ne,plan.gu,plan.dn,1,std::chrono::microseconds(0),fused);start.arrive_and_wait();end.arrive_and_wait();
        expected+=ne*(plan.gu+plan.dn+(fused?0:1));
        for(const auto& a:out)for(int r=0;r<2560;++r)check(a[r]==epoch_value+r);
    }
    for(auto& t:team)t.join();
    check(errors.load()==0&&count.load()==expected);
    std::printf("PASS 24 threads / %d epochs / %llu exact tasks / real non-atomic producer-consumer rows\n",epochs,(unsigned long long)expected);
}
int main(){simulation();stress();}
