#pragma once
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <vector>

namespace strata::kernels::cpu {
// One epoch, reset only after all participants have returned. Queue mutex
// publishes every producer's writes to the next consumer; no worker waits
// for an expert it already claimed. An empty global ready set sleeps.
class ReadyExpertDag {
public:
    enum class Kind { Gu, Quant, Down };
    struct Task { Kind kind; int expert; int part; };
    void reset(int experts, int gu, int down, int groups) {
        std::lock_guard<std::mutex> lock(mu_);
        queues_.resize(groups);
        for (auto& q : queues_) q.clear();
        left_.assign(experts, gu);
        down_ = down;
        remaining_ = experts * (gu + 1 + down);
        for (int e = experts - 1; e >= 0; --e)
            for (int p = gu - 1; p >= 0; --p)
                queues_[e % groups].push_back({Kind::Gu, e, p});
    }
    bool take(int home, Task& task) {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            if (!remaining_) return false;
            // Home 0 always has active participants. Avoid assigning the last
            // handful of tasks to slower clusters; already running tiles finish.
            if (home > 0 && remaining_ <= 8) { cv_.wait(lock); continue; }
            for (int offset = 0; offset < (int)queues_.size(); ++offset) {
                auto& q = queues_[(home + offset) % queues_.size()];
                if (!q.empty()) { task = q.back(); q.pop_back(); return true; }
            }
            cv_.wait(lock); // no runnable task anywhere, not an expert dependency wait
        }
    }
    void finish(Task task) {
        bool wake = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto& q = queues_[task.expert % queues_.size()];
            if (task.kind == Kind::Gu && --left_[task.expert] == 0) {
                q.push_back({Kind::Quant, task.expert, 0});
                wake = true;
            } else if (task.kind == Kind::Quant) {
                for (int p = down_ - 1; p >= 0; --p)
                    q.push_back({Kind::Down, task.expert, p});
                wake = true;
            }
            if (--remaining_ == 0) wake = true;
        }
        if (wake) cv_.notify_all();
    }
private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::vector<Task>> queues_;
    std::vector<int> left_;
    int down_ = 0, remaining_ = 0;
};
} // namespace strata::kernels::cpu
