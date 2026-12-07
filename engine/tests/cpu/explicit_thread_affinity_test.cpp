#include "strata/platform/explicit_thread_affinity.hpp"
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <string>
#include <cstring>
int main() {
#if defined(__linux__)
    auto check = [](bool ok) { if (!ok) std::abort(); };
    cpu_set_t allowed;
    check(pthread_getaffinity_np(pthread_self(), sizeof(allowed), &allowed) == 0);
    int cpu = 0;
    while (cpu < CPU_SETSIZE && !CPU_ISSET(cpu, &allowed)) ++cpu;
    check(cpu < CPU_SETSIZE);
    check(setenv("STRATA_L2_WRITER_CPUS", std::to_string(cpu).c_str(), 1) == 0);
    std::thread writer([&] {
        check(strata::platform::explicit_thread_affinity("STRATA_L2_WRITER_CPUS", "strata-l2write"));
        cpu_set_t actual;
        check(pthread_getaffinity_np(pthread_self(), sizeof(actual), &actual) == 0);
        check(CPU_COUNT(&actual) == 1 && CPU_ISSET(cpu, &actual));
        char name[16];
        check(pthread_getname_np(pthread_self(), name, sizeof(name)) == 0);
        check(std::strcmp(name, "strata-l2write") == 0);
        check(!strata::platform::bind_named_thread("bad", {-1}));
        check(pthread_getaffinity_np(pthread_self(), sizeof(actual), &actual) == 0);
        check(CPU_COUNT(&actual) == 1 && CPU_ISSET(cpu, &actual));
    });
    writer.join();
    unsetenv("STRATA_L2_WRITER_CPUS");
    std::puts("explicit thread affinity: PASS");
#else
    std::puts("explicit thread affinity: Linux only");
#endif
}
