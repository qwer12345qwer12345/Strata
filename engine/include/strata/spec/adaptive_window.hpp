#pragma once
#include "strata/spec/experiment_env.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <vector>

namespace strata::spec {
struct AdaptiveConfig {
    bool enabled = false;
    bool sync_timing = false; // diagnostic only: fence the commit before timing the round
    int history = 64, cooldown = 12, explore_every = 24, probe_rounds = 4;
    double hysteresis = .08, low_accept = .30, cold_bytes_per_token = 32.0 * 1024 * 1024;
};
inline AdaptiveConfig adaptive_config_from_env() {
    using namespace experiment_env;
    AdaptiveConfig c; c.enabled=on("STRATA_ADAPT_SPEC");
    if(!c.enabled) return c;
    c.sync_timing=on("STRATA_ADAPT_SPEC_SYNC_TIMING");
    c.history=integer("STRATA_ADAPT_SPEC_HISTORY",64,32,512);
    c.cooldown=integer("STRATA_ADAPT_SPEC_COOLDOWN",12,1,1024);
    c.explore_every=integer("STRATA_ADAPT_SPEC_EXPLORE_EVERY",24,1,1024);
    c.probe_rounds=integer("STRATA_ADAPT_SPEC_PROBE_ROUNDS",4,2,16);
    c.hysteresis=real("STRATA_ADAPT_SPEC_HYSTERESIS",.08,0,1);
    c.low_accept=real("STRATA_ADAPT_SPEC_LOW_ACCEPT",.30,0,1);
    c.cold_bytes_per_token=real("STRATA_ADAPT_SPEC_COLD_MIB",32,.01,65536)*1024*1024;
    return c;
}
struct AdaptiveRound {
    int width = 0, neural_offered = 0, neural_exact = 0, neural_fuzzy = 0;
    int suffix_accepted = 0, chain_accepted = 0, committed = 0;
    double ms = 0;
    uint64_t miss_bytes = 0, misses = 0, expert_entries = 0, expert_union = 0;
    // Only pure, unforced neural rounds, with counters covering the entire measured round.
    bool pure_neural = false, complete = false, fuzzy_policy_active = false;
};
struct AdaptiveStats {
    int n = 0;
    double tps = 0, p95_ms = 0, p99_ms = 0, accept = 0, reuse = 0, bytes_per_token = 0, score = 0;
    uint64_t misses = 0, miss_bytes = 0, committed = 0, exact = 0, fuzzy = 0;
};
class AdaptiveWindow {
    static constexpr std::array<int,4> widths{2,3,4,6};
    AdaptiveConfig cfg_;
    std::deque<AdaptiveRound> history_;
    bool fuzzy_cohort_;
    int cap_, current_, trial_ = 0, trial_n_ = 0, cool_ = 0, since_ = 0, bad_ = 0;
    std::vector<AdaptiveRound> trial_samples_;
    int floor_width(int cap) const { int k = 1; for (int w : widths) if (w <= cap) k = w; return k; }
    int lower(int k) const { return floor_width(k-1); }
    int higher(int k) const { for(int w : widths) if(w > k && w <= cap_) return w; return k; }
    bool valid(const AdaptiveRound& r) const {
        return r.pure_neural && r.complete && r.width >= 2 && r.neural_offered == r.width-1 &&
            r.neural_exact >= 0 && r.neural_fuzzy >= 0 && r.suffix_accepted == 0 && r.chain_accepted == 0 &&
            r.fuzzy_policy_active == fuzzy_cohort_ && (fuzzy_cohort_ || r.neural_fuzzy == 0) &&
            r.neural_exact + r.neural_fuzzy <= r.neural_offered && r.committed == r.neural_exact+r.neural_fuzzy+1 &&
            std::isfinite(r.ms) && r.ms > 0 && r.expert_union <= r.expert_entries;
    }
    template<class Range> AdaptiveStats summarize(const Range& rows, int k) const {
        AdaptiveStats s; double ms=0, tok=0, offers=0, acc=0, entries=0, unique=0;
        std::vector<double> lat;
        for(const auto& r:rows) if(r.width==k && valid(r)) {
            ++s.n; ms+=r.ms; tok+=r.committed; offers+=r.neural_offered; acc+=r.neural_exact+r.neural_fuzzy;
            s.committed+=r.committed; s.exact+=r.neural_exact; s.fuzzy+=r.neural_fuzzy;
            entries+=r.expert_entries; unique+=r.expert_union; s.misses+=r.misses; s.miss_bytes+=r.miss_bytes;
            lat.push_back(r.ms);
        }
        if(!s.n) return s;
        std::sort(lat.begin(),lat.end());
        auto q=[&](double p){return lat[static_cast<size_t>(std::ceil(p*lat.size()))-1];};
        s.tps=1000*tok/ms; s.p95_ms=q(.95); s.p99_ms=q(.99); s.accept=acc/offers;
        s.reuse=entries ? 1-unique/entries : 0; s.bytes_per_token=static_cast<double>(s.miss_bytes)/tok;
        // Wall time already includes transfer time; extra cost is a risk premium, not a second timing estimate.
        const double tail=.15*s.p95_ms/(ms/s.n)+.25*s.p99_ms/(ms/s.n);
        const double cold=.10*s.bytes_per_token/cfg_.cold_bytes_per_token*(1+.25*(1-s.reuse));
        s.score=s.tps/(1+tail+cold); return s;
    }
    void settle(int k) { current_=k; trial_=trial_n_=bad_=since_=0; trial_samples_.clear(); cool_=cfg_.cooldown; }
public:
    AdaptiveWindow(AdaptiveConfig cfg, int cap, int initial=4, bool fuzzy_cohort=false):cfg_(cfg),fuzzy_cohort_(fuzzy_cohort),cap_(std::max(1,cap)),current_(floor_width(std::min(cap_,initial))) {
        cfg_.history=std::clamp(cfg_.history,32,512); cfg_.cooldown=std::max(1,cfg_.cooldown);
        cfg_.explore_every=std::max(1,cfg_.explore_every); cfg_.probe_rounds=std::clamp(cfg_.probe_rounds,2,16);
        if(!std::isfinite(cfg_.cold_bytes_per_token)||cfg_.cold_bytes_per_token<=0) cfg_.cold_bytes_per_token=32.0*1024*1024;
    }
    int width(int legacy) const { return cfg_.enabled ? std::min(legacy,trial_?trial_:current_) : legacy; }
    void reduce_cap(int cap) { cap_=std::min(cap_,std::max(1,cap)); if(current_>cap_||trial_>cap_) settle(floor_width(cap_)); }
    AdaptiveStats stats(int k) const {return summarize(history_,k);}
    struct RecentCounts { uint64_t committed=0, exact=0, fuzzy=0, suffix=0, chain=0; };
    RecentCounts recent_counts() const {
        RecentCounts c;
        for(const auto& r:history_) if(r.complete) {
            c.committed+=std::max(0,r.committed); c.exact+=std::max(0,r.neural_exact);
            c.fuzzy+=std::max(0,r.neural_fuzzy); c.suffix+=std::max(0,r.suffix_accepted);
            c.chain+=std::max(0,r.chain_accepted);
        }
        return c;
    }
    void observe(const AdaptiveRound& r) {
        if(!cfg_.enabled) return;
        const auto prior=valid(r)?stats(r.width):AdaptiveStats{};
        history_.push_back(r); while(static_cast<int>(history_.size())>cfg_.history) history_.pop_front();
        if(!valid(r) || r.width!=width(cap_)) return;
        const double accept=double(r.neural_exact+r.neural_fuzzy)/r.neural_offered, cold=double(r.miss_bytes)/r.committed;
        const bool shock=accept<cfg_.low_accept || (cold>cfg_.cold_bytes_per_token && (prior.n<4 || cold>1.5*prior.bytes_per_token || accept<.6));
        bad_=shock?bad_+1:0;
        if(bad_>=2) { int k=trial_?std::min(current_,lower(trial_)):lower(current_); settle(std::max(2,k)); return; }
        if(trial_) {
            trial_samples_.push_back(r);
            if(++trial_n_>=cfg_.probe_rounds) {
                auto a=stats(current_), b=summarize(trial_samples_,trial_);
                settle(a.n>=cfg_.probe_rounds && b.score>a.score*(1+cfg_.hysteresis)?trial_:current_);
            }
            return;
        }
        if(cool_>0) {--cool_; return;}
        if(++since_<cfg_.explore_every || shock) return;
        const auto a=stats(current_); if(a.n<cfg_.probe_rounds) return;
        int next=current_;
        if(a.accept>=.70 && a.bytes_per_token<=cfg_.cold_bytes_per_token) next=higher(current_);
        if(next==current_ && current_>2) next=lower(current_);
        if(next!=current_ && next>=2) {trial_=next; trial_n_=0; trial_samples_.clear();}
        since_=0;
    }
};
} // namespace strata::spec
