#include "strata/kernels/cpu/cluster_gate.hpp"
#include <cstdlib>
#include <iostream>
using namespace strata::kernels::cpu;
static void check(bool b) { if (!b) std::abort(); }
int main() {
    std::vector<int> p,e,invalid;
    check(cluster_cpu_list("0-7",p)); check(cluster_cpu_list("8-23",e));
    check(!cluster_cpu_list("0-7,7",invalid)); check(!cluster_cpu_list("1-0",invalid));
    check(!cluster_cpu_list("1,",invalid)); check(!cluster_cpu_list("99999",invalid));
    std::vector<std::vector<int>> groups;
    auto cache = [](int c) { const int s = c-c%4; return std::vector<int>{s,s+1,s+2,s+3}; };
    check(arrow_clusters(p,e,cache,groups)); check(groups.size() == 4 && groups.back().front() == 20);
    check(!arrow_clusters(p,e,[&](int c) { return c==8 ? std::vector<int>{8,9} : cache(c); },groups));
    ClusterGate g; const double bytes = 32*1048576.0;
    check(g.choose(1,bytes,3)==0);
    for(int i=0;i<9;++i) g.choose(8,bytes,3);
    check(g.grade==3);
    for(int i=0;i<8;++i) check(g.choose(5.5,bytes,3)==3);
    check(g.choose(1,bytes,3)==0);
    check(g.choose(1,bytes,3,3)==3); check(g.choose(8,bytes,2,3)==2);
    ClusterGate f;
    f.choose(4,bytes,3,1); f.observe(4,bytes,100);
    f.choose(4,bytes,3,2); f.observe(4,bytes,200);
    for(int i=0;i<3;++i) f.choose(4,bytes,3);
    check(f.grade==1);
    std::cout << "cluster parser, hysteresis, forced grades and rate feedback: PASS\n";
}
