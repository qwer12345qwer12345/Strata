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
    for(int i=0;i<9;++i) g.choose(2.65,bytes,3);
    check(g.grade==3);
    for(int i=0;i<8;++i) check(g.choose(2.30,bytes,3)==3);
    check(g.choose(1,bytes,3)==0);
    check(g.choose(1,bytes,3,3)==3); check(g.choose(8,bytes,2,3)==2);
    ClusterGate real; const double cold = 10*1048576.0;
    for(int i=0;i<9;++i) real.choose(2.65,cold,3);
    check(real.grade==3);
    for(int i=0;i<3;++i) real.choose(2.10,cold,3);
    check(real.grade==2);
    ClusterThresholds cfg;
    check(parse_cluster_thresholds("1.4, 2.0, 3.0, 1.2, 1.6, 2.5",cfg));
    check(cfg.up[2]==3.0 && cfg.down[1]==1.6);
    for(const char* bad : {"", "1,2,3", "1,2,3,1,1,2", "1.4,2,3,1.2,1.6,3", "1.4,2,3,1.2,1.6,2.5,", "nan,2,3,1.2,1.6,2.5", "1.4,2,3,1.2,1.6,inf", "1.4,2,3,0.9,1.6,2.5", "1.4,2,3,1.2,1.6,2.5x"}) {
        check(!parse_cluster_thresholds(bad,cfg)); check(cfg.up[2]==3.0);
    }
    ClusterGate custom; custom.thresholds=cfg;
    for(int i=0;i<12;++i) custom.choose(2.65,cold,3);
    check(custom.grade==2);
    for(int i=0;i<3;++i) custom.choose(3.1,cold,3);
    check(custom.grade==3);
    ClusterGate f;
    f.choose(4,bytes,3,1); f.observe(4,bytes,100);
    f.choose(4,bytes,3,2); f.observe(4,bytes,200);
    for(int i=0;i<3;++i) f.choose(4,bytes,3);
    check(f.grade==1);
    std::cout << "cluster parser, hysteresis, forced grades and rate feedback: PASS\n";
}
