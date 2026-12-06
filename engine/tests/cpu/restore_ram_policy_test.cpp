#include "strata/core/restore_ram_policy.hpp"
#include <cstdio>
#include <cstdlib>
using namespace strata::core;
int main() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto check = [](bool ok) { if (!ok) std::abort(); };
    check(restore_mib_floor("8192") == 8*GiB);
    for (const char* s : {"", "0", "-1", "1x", "18446744073709551616"}) check(!restore_mib_floor(s));
    check(!restore_mib_floor(nullptr));
    check(restore_direct_allowed(32*GiB, 16*GiB, 8*GiB));
    check(restore_direct_allowed(24*GiB, 16*GiB, 8*GiB));
    check(!restore_direct_allowed(24*GiB-1, 16*GiB, 8*GiB));
    check(!restore_direct_allowed(0, 16*GiB, 8*GiB));
    check(!restore_direct_allowed(32*GiB, 16*GiB, 0));
    check(!restore_direct_allowed(UINT64_MAX, UINT64_MAX, 1));
    std::puts("restore RAM policy: PASS");
}
