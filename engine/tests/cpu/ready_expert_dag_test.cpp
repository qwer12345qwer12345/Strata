#include "strata/kernels/cpu/ready_expert_dag.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>
using strata::kernels::cpu::ReadyExpertDag;
static void check(bool ok) { if (!ok) std::abort(); }
int main() {
    ReadyExpertDag dag;
    unsigned long long tasks = 0;
    for (int round = 0; round < 200; ++round) {
        const int ne = 1 + round % 31, ng = 1 + round % 17, nd = 1 + round % 23;
        const int groups = 1 + round % 4, threads = 1 + round % 24;
        std::vector<float> gu(ne * ng), quant(ne), out(ne * nd), ref(ne * nd);
        std::vector<std::atomic<int>> seen(ne * (ng + 1 + nd));
        for (auto& v : seen) v.store(0);
        for (int e = 0; e < ne; ++e) {
            float sum = 0;
            for (int p = 0; p < ng; ++p) sum += (e + 1) * 0.125f + p * 0.03125f;
            for (int p = 0; p < nd; ++p) ref[e * nd + p] = sum * (p + 1);
        }
        dag.reset(ne, ng, nd, groups);
        std::vector<std::thread> workers;
        for (int w = 0; w < threads; ++w) workers.emplace_back([&, w] {
            ReadyExpertDag::Task t;
            while (dag.take(w % groups, t)) {
                const int e = t.expert, p = t.part, base = e * (ng + 1 + nd);
                if ((e + p + w + round) % 7 == 0) std::this_thread::yield();
                if (t.kind == ReadyExpertDag::Kind::Gu) {
                    check(seen[base + p].fetch_add(1) == 0);
                    gu[e * ng + p] = (e + 1) * 0.125f + p * 0.03125f;
                } else if (t.kind == ReadyExpertDag::Kind::Quant) {
                    check(seen[base + ng].fetch_add(1) == 0);
                    float sum = 0;
                    for (int j = 0; j < ng; ++j) { check(seen[base + j].load() == 1); sum += gu[e * ng + j]; }
                    quant[e] = sum;
                } else {
                    check(seen[base + ng + 1 + p].fetch_add(1) == 0);
                    check(seen[base + ng].load() == 1);
                    out[e * nd + p] = quant[e] * (p + 1);
                }
                dag.finish(t);
            }
        });
        for (auto& w : workers) w.join();
        for (auto& v : seen) check(v.load() == 1);
        check(std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) == 0);
        tasks += seen.size();
    }
    std::cout << "ready DAG: 200 epochs, " << tasks << " tasks, 1-24 threads, exact synthetic output\n";
}
