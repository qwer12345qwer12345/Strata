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

namespace {
void check(bool ok) { if (!ok) std::abort(); }

enum class Strategy { Uniform, OldGuided, LayerTail };
const char* strategy_name(Strategy s) {
    switch (s) {
        case Strategy::Uniform: return "uniform";
        case Strategy::OldGuided: return "old-guided";
        case Strategy::LayerTail: return "layer-tail";
    }
    return "unknown";
}

struct Plan {
    Strategy strategy;
    int gu = 0, down_early = 0, down_mid = 0, down_tail = 0, mid_experts = 0, tail_experts = 0;
    std::vector<int> g, d_early, d_mid, d_tail;

    Plan(int experts, Strategy s, bool fused) : strategy(s) {
        const int requested = (57 + experts - 1) / experts; // production phase_tasks: 3 * 19
        if (s == Strategy::Uniform) {
            gu = requested;
            down_early = requested;
            down_mid = down_tail = requested;
            g.resize((size_t)gu + 1);
            d_early.resize((size_t)down_early + 1);
            d_mid = d_tail = d_early;
            for (int p = 0; p <= gu; ++p)
                g[(size_t)p] = fused ? (20 * p / gu) * 32 : 640 * p / gu;
            for (int p = 0; p <= down_early; ++p)
                d_early[(size_t)p] = d_tail[(size_t)p] = 2560 * p / down_early;
        } else if (s == Strategy::OldGuided) {
            gu = ReadyExpertDag::guided_parts(20, requested, experts, 2);
            down_early = ReadyExpertDag::guided_parts(640, requested, experts, 3);
            down_mid = down_tail = down_early;
            g.resize((size_t)gu + 1);
            d_early.resize((size_t)down_early + 1);
            d_mid = d_tail = d_early;
            check(ReadyExpertDag::build_guided_bounds(20, gu, g.data()));
            check(ReadyExpertDag::build_guided_bounds(640, down_early, d_early.data()));
            for (int& x : g) x *= 32;
            for (int& x : d_early) x *= 4;
            d_tail = d_early;
        } else {
            gu = requested;
            down_early = requested;
            down_mid = 16; // one transition expert: 160 rows/task
            down_tail = 32; // final two experts: 80 rows/task, all 4-row aligned
            mid_experts = experts > 2 ? 1 : 0;
            tail_experts = (std::min)(2, experts);
            g.resize((size_t)gu + 1);
            d_early.resize((size_t)down_early + 1);
            d_mid.resize((size_t)down_mid + 1);
            d_tail.resize((size_t)down_tail + 1);
            check(ReadyExpertDag::build_guided_bounds(20, gu, g.data()));
            check(ReadyExpertDag::build_guided_bounds(640, down_early, d_early.data()));
            for (int& x : g) x *= 32;
            for (int& x : d_early) x *= 4;
            for (int p = 0; p <= down_mid; ++p) d_mid[(size_t)p] = 2560 * p / down_mid;
            for (int p = 0; p <= down_tail; ++p) d_tail[(size_t)p] = 2560 * p / down_tail;
        }
        check(g.front() == 0 && g.back() == 640);
        check(d_early.front() == 0 && d_early.back() == 2560);
        check(d_tail.front() == 0 && d_tail.back() == 2560);
    }

    int gu_rows(int part) const { return g[(size_t)part + 1] - g[(size_t)part]; }
    int down_rows(int part, int parts) const {
        const auto& bounds = (strategy == Strategy::LayerTail && parts == down_tail) ? d_tail :
                             (strategy == Strategy::LayerTail && parts == down_mid) ? d_mid : d_early;
        return bounds[(size_t)part + 1] - bounds[(size_t)part];
    }
    int down_start(int part, int parts) const {
        const auto& bounds = (strategy == Strategy::LayerTail && parts == down_tail) ? d_tail :
                             (strategy == Strategy::LayerTail && parts == down_mid) ? d_mid : d_early;
        return bounds[(size_t)part];
    }
    int down_end(int part, int parts) const {
        const auto& bounds = (strategy == Strategy::LayerTail && parts == down_tail) ? d_tail :
                             (strategy == Strategy::LayerTail && parts == down_mid) ? d_mid : d_early;
        return bounds[(size_t)part + 1];
    }
};

struct Rng {
    uint32_t x;
    uint32_t next() { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; }
    double unit() { return double(next() % 10000) / 10000.; }
};
struct Event {
    double at;
    int worker;
    Task task;
    int down_parts;
    bool operator<(const Event& b) const {
        return at > b.at || (at == b.at && worker > b.worker);
    }
};
struct Result { double time; int claims; int contention_proxy; };

Result simulate(int experts, unsigned seed, Strategy strategy, bool fused) {
    Rng rng{seed};
    Plan plan(experts, strategy, fused);
    std::array<double,19> speed{};
    std::array<int,19> workers{};
    for (int i = 0; i < 19; ++i) {
        speed[(size_t)i] = i < 8 ? 1.8 + 0.2 * rng.unit() : 1.0;
        workers[(size_t)i] = i;
    }
    for (int i = 18; i > 0; --i)
        std::swap(workers[(size_t)i], workers[(size_t)(rng.next() % (unsigned)(i + 1))]);
    std::vector<double> expert_cost((size_t)experts);
    for (double& x : expert_cost) x = 0.9 + 0.2 * rng.unit();

    std::vector<Task> ready;
    std::vector<int> gu_left((size_t)experts, plan.gu);
    std::vector<int> down_parts((size_t)experts, 0);
    int rem_experts = experts;
    for (int e = experts - 1; e >= 0; --e)
        for (int p = plan.gu - 1; p >= 0; --p)
            ready.push_back({Kind::Gu,e,p});
    std::vector<int> idle(workers.begin(), workers.end());
    std::priority_queue<Event> events;
    auto push_down = [&](int e, int parts) {
        down_parts[(size_t)e] = parts;
        for (int p = parts - 1; p >= 0; --p) ready.push_back({Kind::Down,e,p});
    };

    double now = 0.0;
    int claims = 0, contention = 0;
    while (!ready.empty() || !events.empty()) {
        const int contenders = (int)(std::min)(ready.size(), idle.size());
        if (contenders > 1) contention += contenders - 1; // potential claim collision proxy, not measured CAS failures
        while (!ready.empty() && !idle.empty()) {
            const Task task = ready.back();
            ready.pop_back();
            const int worker = idle.front();
            idle.erase(idle.begin());
            double work = 0.0;
            int dp = 0;
            if (task.kind == Kind::Gu) {
                work = 2.0 * plan.gu_rows(task.part) * expert_cost[(size_t)task.expert];
            } else if (task.kind == Kind::Quant) {
                work = 16.0 * expert_cost[(size_t)task.expert];
                dp = down_parts[(size_t)task.expert];
            } else {
                dp = down_parts[(size_t)task.expert];
                work = plan.down_rows(task.part, dp) * expert_cost[(size_t)task.expert];
            }
            events.push({now + work / speed[(size_t)worker] + 1.0, worker, task, dp});
            ++claims;
        }
        check(!events.empty());
        const Event ev = events.top();
        events.pop();
        now = ev.at;
        idle.push_back(ev.worker);
        if (ev.task.kind == Kind::Gu && --gu_left[(size_t)ev.task.expert] == 0) {
            const int rem_before = rem_experts--;
            const int parts = strategy != Strategy::LayerTail ? plan.down_early :
                (rem_before <= plan.tail_experts ? plan.down_tail :
                 (rem_before <= plan.tail_experts + plan.mid_experts ? plan.down_mid : plan.down_early));
            if (fused) push_down(ev.task.expert, parts);
            else ready.push_back({Kind::Quant,ev.task.expert,0});
            down_parts[(size_t)ev.task.expert] = parts;
        } else if (ev.task.kind == Kind::Quant) {
            push_down(ev.task.expert, ev.down_parts);
        }
    }
    const int expected = experts * (plan.gu + (fused ? 0 : 1)) +
        (experts - plan.tail_experts - plan.mid_experts) * plan.down_early +
        plan.mid_experts * plan.down_mid + plan.tail_experts * plan.down_tail;
    check(claims == expected);
    return {now, claims, contention};
}

void simulation() {
    constexpr int trials = 512;
    std::puts("fused experts strategy P50 P95 P99 task_claims/run contention_proxy/run");
    for (bool fused : {false,true}) {
        for (int experts = 6; experts <= 10; ++experts) {
            for (Strategy strategy : {Strategy::Uniform,Strategy::OldGuided,Strategy::LayerTail}) {
                std::vector<double> times;
                int claims = 0, contention = 0;
                times.reserve(trials);
                for (unsigned seed = 1; seed <= trials; ++seed) {
                    const Result r = simulate(experts, seed * 2654435761u, strategy, fused);
                    times.push_back(r.time);
                    claims += r.claims;
                    contention += r.contention_proxy;
                }
                std::sort(times.begin(), times.end());
                std::printf("%d %d %s %.2f %.2f %.2f %.1f %.2f\n", int(fused), experts,
                            strategy_name(strategy), times[255], times[486], times[506],
                            double(claims)/trials, double(contention)/trials);
            }
        }
    }
}

void dag_stress() {
    constexpr int workers = 24, epochs = 200, experts = 10;
    constexpr int gu_parts = 6, down_early = 6, down_mid = 16, down_tail = 32;
    constexpr int mid_experts = 1, tail_experts = 2;
    ReadyExpertDag dag;
    std::barrier start(workers + 1), finish(workers + 1);
    std::array<std::array<int,640>,experts> ff{};
    std::array<std::array<int,2560>,experts> out{};
    std::array<int,experts> quant{};
    std::array<int,experts> tail_flag{}, mid_flag{};
    std::atomic<int> errors{0};
    std::atomic<uint64_t> processed{0};
    int epoch_value = 0;
    bool fused = false;
    int gu_bounds[gu_parts + 1]{};
    int early_bounds[down_early + 1]{};
    int mid_bounds[down_mid + 1]{};
    int tail_bounds[down_tail + 1]{};
    check(ReadyExpertDag::build_guided_bounds(20,gu_parts,gu_bounds));
    check(ReadyExpertDag::build_guided_bounds(640,down_early,early_bounds));
    for (int& x : gu_bounds) x *= 32;
    for (int& x : early_bounds) x *= 4;
    for (int p = 0; p <= down_mid; ++p) mid_bounds[p] = 2560*p/down_mid;
    for (int p = 0; p <= down_tail; ++p) tail_bounds[p] = 2560*p/down_tail;

    std::vector<std::thread> team;
    for (int w = 0; w < workers; ++w) {
        team.emplace_back([&] {
            for (int ep = 0; ep < epochs; ++ep) {
                start.arrive_and_wait();
                Task task{};
                while (dag.take(0,task)) {
                    if (task.kind == Kind::Gu) {
                        for (int r = gu_bounds[task.part]; r < gu_bounds[task.part+1]; ++r)
                            ff[(size_t)task.expert][(size_t)r] = epoch_value + r;
                    } else if (task.kind == Kind::Quant) {
                        for (int r = 0; r < 640; ++r)
                            if (ff[(size_t)task.expert][(size_t)r] != epoch_value + r)
                                errors.fetch_add(1,std::memory_order_relaxed);
                        quant[(size_t)task.expert] = epoch_value;
                    } else {
                        const int parts = dag.down_parts(task.expert);
                        const bool tail = parts == down_tail;
                        if (task.part == 0) {
                            tail_flag[(size_t)task.expert] = tail ? 1 : 0;
                            mid_flag[(size_t)task.expert] = parts == down_mid ? 1 : 0;
                        }
                        if (task.part >= parts) errors.fetch_add(1,std::memory_order_relaxed);
                        if (!fused && quant[(size_t)task.expert] != epoch_value)
                            errors.fetch_add(1,std::memory_order_relaxed);
                        for (int r = 0; r < 640; ++r)
                            if (ff[(size_t)task.expert][(size_t)r] != epoch_value + r)
                                errors.fetch_add(1,std::memory_order_relaxed);
                        const int* bounds = tail ? tail_bounds :
                            (parts == down_mid ? mid_bounds : early_bounds);
                        for (int r = bounds[task.part]; r < bounds[task.part+1]; ++r)
                            out[(size_t)task.expert][(size_t)r] = epoch_value + r;
                    }
                    processed.fetch_add(1,std::memory_order_relaxed);
                    dag.finish(task);
                }
                finish.arrive_and_wait();
            }
        });
    }

    uint64_t expected_total = 0;
    for (int ep = 0; ep < epochs; ++ep) {
        fused = (ep & 1) == 0;
        epoch_value = ep + 1;
        for (auto& x : ff) x.fill(0);
        for (auto& x : out) x.fill(0);
        quant.fill(0);
        tail_flag.fill(0);
        mid_flag.fill(0);
        dag.reset(experts,gu_parts,down_early,1,std::chrono::microseconds(0),fused,
                  down_tail,tail_experts,down_mid,mid_experts);
        start.arrive_and_wait();
        finish.arrive_and_wait();
        const int expected = experts*(gu_parts+(fused?0:1)) +
            (experts-tail_experts-mid_experts)*down_early +
            mid_experts*down_mid + tail_experts*down_tail;
        expected_total += (uint64_t)expected;
        int tail_count = 0, mid_count = 0;
        for (int e = 0; e < experts; ++e) {
            tail_count += tail_flag[(size_t)e];
            mid_count += mid_flag[(size_t)e];
            for (int r = 0; r < 2560; ++r)
                if (out[(size_t)e][(size_t)r] != epoch_value + r)
                    errors.fetch_add(1,std::memory_order_relaxed);
        }
        if (tail_count != tail_experts || mid_count != mid_experts)
            errors.fetch_add(1,std::memory_order_relaxed);
    }
    for (auto& t : team) t.join();
    check(errors.load() == 0);
    check(processed.load() == expected_total);
    std::printf("PASS 24-thread ReadyExpertDag: %d epochs, %llu exact tasks, fused/unfused, %d transition + %d final-tail experts/epoch\n",
                epochs,(unsigned long long)processed.load(),mid_experts,tail_experts);
}
}

int main() {
    simulation();
    dag_stress();
}
