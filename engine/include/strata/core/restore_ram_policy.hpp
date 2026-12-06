#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
namespace strata::core {
inline uint64_t restore_mib_floor(const char* s) {
    if (!s || !*s) return 0;
    uint64_t n = 0;
    constexpr uint64_t cap = UINT64_MAX >> 20;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9') return 0;
        const unsigned digit = unsigned(*s - '0');
        if (n > (cap - digit) / 10) return 0;
        n = n * 10 + digit;
    }
    return n << 20;
}
inline bool restore_direct_allowed(uint64_t available, uint64_t peak, uint64_t floor) {
    return floor && peak && peak <= available && floor <= available - peak;
}
// Fail closed on missing memory information or unsupported cgroup layout.
inline uint64_t restore_available_bytes() {
#if defined(__linux__)
    std::ifstream mem("/proc/meminfo");
    std::string key, unit, line;
    uint64_t kb = 0, avail = 0;
    while (std::getline(mem, line)) {
        if (line.rfind("MemAvailable:", 0) != 0) continue;
        const auto at = line.find_first_of("0123456789");
        if (at == std::string::npos) return 0;
        try { kb = std::stoull(line.substr(at)); } catch (...) { return 0; }
        if (kb > (UINT64_MAX >> 10)) return 0;
        avail = kb << 10;
        break;
    }
    std::ifstream cg("/proc/self/cgroup");
    std::string path;
    while (std::getline(cg, line)) if (line.rfind("0::/", 0) == 0) { path = line.substr(3); break; }
    if (path.empty() || path.find("..") != std::string::npos) return 0;
    while (true) {
        const std::string dir = "/sys/fs/cgroup" + path;
        std::ifstream limit(dir + "/memory.max");
        std::ifstream usage(dir + "/memory.current");
        std::string max;
        uint64_t current = 0;
        if (!(limit >> max)) {
            if (path == "/") break; // the v2 root may have no memory controller files
            return 0;
        }
        if (max != "max") {
            if (!(usage >> current)) return 0;
            uint64_t bound;
            try { size_t used = 0; bound = std::stoull(max, &used); if (used != max.size()) return 0; }
            catch (...) { return 0; }
            avail = std::min(avail, current < bound ? bound - current : uint64_t(0));
        }
        if (path == "/") break;
        const auto slash = path.find_last_of('/');
        path = slash == 0 ? "/" : path.substr(0, slash);
    }
    return avail;
#else
    return 0;
#endif
}
} // namespace strata::core
