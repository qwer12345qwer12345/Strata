#include "strata/core/fetch_dampener.hpp"
#include <cstdio>
#include <cstdlib>
#include <limits>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (false)
int main(int argc, char** argv) {
    using D = strata::core::FetchDampener;
    if (argc > 1 && std::strcmp(argv[1], "--env") == 0) {
        const auto config = D::from_env();
        CHECK(config.enabled && config.hits == 3 && config.history == 9);
        CHECK(config.protection == 5 && config.cooldown == 4 && config.swaps == 7);
        CHECK(config.bytes == 123456 && config.syncs == 0 && config.anchor == 1.5f);
        std::puts("fetch_dampener_env_test: PASS");
        return 0;
    }
    D d;
    D::Config c;
    d.init(c, 4);
    d.begin(); d.observe(0); d.finish();
    CHECK(d.epoch == 0 && d.evidence.empty() && d.promote(0) && d.evict(0));
    CHECK(d.reserve(std::numeric_limits<uint64_t>::max(), true, true) && d.victim(0, 2, true) == 2);
    c.enabled = true; c.swaps = 2; c.bytes = 30; c.syncs = 1;
    d.init(c, 4); d.begin(); d.begin();
    d.observe(0); d.observe(0); d.observe(0);
    CHECK(d.epoch == 1 && d.evidence[0].distinct_window_hits == 1 && !d.promote(0));
    d.finish(); d.begin(); d.observe(0);
    CHECK(d.promote(0));
    CHECK(d.reserve(10, true, true));
    CHECK(!d.reserve(1, true, true));
    CHECK(!d.reserve(11, false, false));
    d.finish(); CHECK(d.reserve(10, false, false));
    CHECK(!d.reserve(0, false, false) && d.used_bytes == 30 && d.used_syncs == 1);
    d.swapped(0, 1); CHECK(!d.evict(0) && !d.promote(1));
    d.begin(); CHECK(d.used_bytes == 0 && d.used_swaps == 0 && d.used_syncs == 0);
    d.observe(1); d.finish(); d.begin(); d.observe(1);
    CHECK(!d.promote(1) && !d.evict(0));
    d.finish(); d.begin(); d.observe(1); CHECK(d.promote(1) && !d.evict(0));
    d.finish(); d.begin(); CHECK(d.evict(0));
    CHECK(d.victim(1, 1) > d.victim(2, 1.2f));
    for (int i = 0; i < 10; ++i) { d.finish(); d.begin(); }
    CHECK(!d.promote(1) && d.victim(1, 1) == 1);
    d.observe(1); CHECK(!d.promote(1));
    c.anchor = 1; c.swaps = 0; d.init(c, 2); d.begin();
    CHECK(!d.reserve(0, false, false) && d.victim(0, 3, true) == 3);
    c.swaps = 5; c.bytes = 0; c.syncs = 0; d.init(c, 2); d.begin();
    CHECK(!d.reserve(1, false, false) && !d.reserve(0, true, true));
    CHECK(D::number("STRATA_TEST_NONEXISTENT_DAMPENER_VAR", 7) == 7);
    c.swaps = 5; c.bytes = 100; c.syncs = 5; d.init(c, 2); d.begin();
    d.evicted(1); CHECK(d.evidence[1].last_evicted_epoch == 1 && d.evidence[0].last_promoted_epoch == 0);
    d.finish(); d.begin(); d.finish(); d.promoted(0);
    CHECK(d.evidence[0].last_promoted_epoch == 2 && !d.evict(0));
    std::puts("fetch_dampener_test: PASS");
    return 0;
}
