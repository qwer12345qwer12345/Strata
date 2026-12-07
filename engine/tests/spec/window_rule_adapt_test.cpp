#include "strata/spec/window_rule.hpp"
#include <cassert>
#include <iostream>
int main() {
    float p[]{0.90f,0.90f,0.90f,0.90f,0.90f,0.90f,0.90f};
    strata::spec::WindowRuleIn in;
    in.draft_on=true; in.df2_active=true; in.cap=8; in.start=8; in.dprob=p; in.draft_conf=0.60;
    assert(strata::spec::choose_window(in)==5);
    in.adaptive_cap=3; assert(strata::spec::choose_window(in)==3);
    in.adaptive_cap=6; assert(strata::spec::choose_window(in)==5);
    p[0]=0.5f; assert(strata::spec::choose_window(in)==1);
    in.df2_active=false; assert(strata::spec::choose_window(in)==8);
    in.df2_active=true; in.first_window=true; p[0]=0.9f; in.adaptive_cap=2;
    assert(strata::spec::choose_window(in)==5);
    std::cout << "WindowRule adaptive cap: PASS\n";
}
