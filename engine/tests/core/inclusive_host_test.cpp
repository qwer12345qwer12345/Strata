#include "strata/core/inclusive_host.hpp"
#include <array>
#include <cstdio>
#include <limits>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (false)
int main(int argc, char** argv) {
    using namespace strata::core;
    if (argc > 1 && std::strcmp(argv[1], "--env") == 0) {
        CHECK(InclusiveHostState::requested());
        std::puts("inclusive_host_env_test: PASS");
        return 0;
    }
    InclusiveHostState host;
    CHECK(!host.active() && host.needs_copyback() && host.allows_host_mutation());
    CHECK(!InclusiveHostState::fits(8, 10, 3, 20));
    CHECK(!InclusiveHostState::fits(8, 20, 3, 7));
    CHECK(!InclusiveHostState::fits(1, 0, 1, 10));
    CHECK(InclusiveHostState::fits(8, 11, 3, 8));
    CHECK(!host.activate({0, 2, 4, 4}, 2, {2, 2}, 8));
    CHECK(!host.activate({0, 2, 4, 6}, 2, {2, 2}, 7));
    CHECK(!host.activate({0, 2, 4, std::numeric_limits<uint64_t>::max()}, 2, {2, 2}, 8));
    CHECK(!host.active());
    CHECK(host.activate({0, 2, 4, 6}, 2, {2, 2}, 8));
    CHECK(host.active() && !host.needs_copyback() && !host.allows_host_mutation());
    const std::array<uint8_t, 8> mirror{{11, 12, 21, 22, 31, 32, 41, 42}};
    const auto original = mirror;
    std::array<int32_t, 4> res{{0, -1, 1, -1}};
    std::array<std::array<uint8_t, 2>, 2> gpu{{{{11, 12}}, {{31, 32}}}};
    InclusiveSlotUpdates pending;
    CHECK(!pending.stage(res.data(), res.size(), 1, 0, 0, true));
    pending.prepare(res.size());
    int back = 0, mutation = 0, published = 0;
    auto publish = [&](const InclusiveSlotUpdates::Update&) { ++published; };
    for (int cycle = 0; cycle < 20; ++cycle) {
        const size_t in = cycle % 2 ? 0 : 1, out = 1 - in;
        CHECK(!pending.stage(res.data(), res.size(), in, out, 0, false));
        CHECK(pending.stage(res.data(), res.size(), in, out, 0, true));
        CHECK(!pending.stage(res.data(), res.size(), in, out, 0, true));
        CHECK(!pending.commit(res.data(), res.size(), false, publish));
        CHECK(res[out] == 0 && res[in] == -1);
        if (host.needs_copyback()) ++back;
        if (host.allows_host_mutation()) ++mutation;
        gpu[0] = {{mirror[2 * in], mirror[2 * in + 1]}};
        CHECK(pending.commit(res.data(), res.size(), true, publish));
        CHECK(pending.empty() && res[in] == 0 && res[out] == -1);
        CHECK(gpu[0][0] == mirror[2 * in] && mirror == original);
    }
    CHECK(back == 0 && mutation == 0 && published == 20);
    CHECK(pending.stage(res.data(), res.size(), 1, 0, 0, true));
    CHECK(pending.stage(res.data(), res.size(), 3, 2, 1, true));
    res[2] = -1;
    CHECK(!pending.commit(res.data(), res.size(), true, publish));
    CHECK(res[0] == 0 && res[1] == -1 && published == 20);
    res[2] = 1;
    CHECK(pending.commit(res.data(), res.size(), true, publish));
    CHECK(res[0] == -1 && res[1] == 0 && res[2] == -1 && res[3] == 1);
    host.reset(); CHECK(!host.active() && host.needs_copyback() && host.allows_host_mutation());
    std::puts("inclusive_host_test: PASS");
    return 0;
}
