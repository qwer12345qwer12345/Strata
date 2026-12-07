#pragma once
#include "strata/platform/aux_cpus.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
namespace strata::platform {
// Explicit opt-in override. Verify the effective mask, not just the syscall result.
inline bool bind_named_thread(const char* name, const std::vector<int>& cpus, bool log = true) {
#if defined(__linux__)
    cpu_set_t target, previous, actual;
    CPU_ZERO(&target);
    if (cpus.empty()) return false;
    for (int cpu : cpus) {
        if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
        CPU_SET(cpu, &target);
    }
    const auto self = pthread_self();
    if (pthread_getaffinity_np(self, sizeof(previous), &previous) != 0) return false;
    if (pthread_setaffinity_np(self, sizeof(target), &target) != 0) return false;
    if (pthread_getaffinity_np(self, sizeof(actual), &actual) != 0 || !CPU_EQUAL(&actual, &target)) {
        pthread_setaffinity_np(self, sizeof(previous), &previous);
        return false;
    }
    if (pthread_setname_np(self, name) != 0) {
        pthread_setaffinity_np(self, sizeof(previous), &previous);
        return false;
    }
    if (log) {
        flockfile(stderr);
        std::fprintf(stderr, "strata: %s bound to CPUs", name);
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &actual)) std::fprintf(stderr, " %d", i);
        std::fprintf(stderr, "\n");
        funlockfile(stderr);
    }
    return true;
#else
    (void)name; (void)cpus; (void)log;
    return false;
#endif
}
inline bool explicit_thread_affinity(const char* env, const char* name, bool log = true) {
    const char* spec = std::getenv(env);
    // Naming is independent of the opt-in affinity override.
#if defined(__linux__)
    strata::platform::name_this_thread(name);
    if (!spec || !*spec) {
        cpu_set_t actual;
        if (log && pthread_getaffinity_np(pthread_self(), sizeof(actual), &actual) == 0) {
            flockfile(stderr);
            std::fprintf(stderr, "strata: %s actual CPUs", name);
            for (int i = 0; i < CPU_SETSIZE; ++i)
                if (CPU_ISSET(i, &actual)) std::fprintf(stderr, " %d", i);
            std::fprintf(stderr, "\n");
            funlockfile(stderr);
        }
        return false;
    }
    std::vector<int> cpus;
    if (strata::aux_cpus::parse_cpu_list(spec, cpus)) {
        strata::aux_cpus::note_owned_thread();
        if (bind_named_thread(name, cpus, log)) return true;
    }
#endif
    if (!spec || !*spec) return false;
    std::fprintf(stderr, "strata: %s=%s affinity rejected for %s\n", env, spec, name);
    return false;
}
} // namespace strata::platform
