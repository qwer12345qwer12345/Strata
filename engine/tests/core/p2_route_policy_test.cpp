#include "strata/core/p2_route_policy.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
#include <random>

using namespace strata::core::p2;
static double total(const std::vector<float>& w) { return std::accumulate(w.begin(), w.end(), 0.0); }
static double l1(const std::vector<int32_t>& a, const std::vector<float>& x,
                 const std::vector<int32_t>& b, const std::vector<float>& y, std::size_t e) {
    std::vector<double> p(e), q(e);
    for (std::size_t i = 0; i < a.size(); ++i) p[a[i]] = x[i] / total(x);
    for (std::size_t i = 0; i < b.size(); ++i) q[b[i]] = y[i] / total(y);
    double d = 0;
    for (std::size_t i = 0; i < e; ++i) d += std::abs(p[i] - q[i]);
    return d;
}
static std::vector<float> weights(const std::vector<float>& z, const std::vector<int32_t>& id) {
    std::vector<float> w;
    for (auto i : id) w.push_back(std::exp(z[i] - z[id[0]]));
    const auto s = total(w);
    for (auto& x : w) x = static_cast<float>(x / s);
    return w;
}
int main() {
    std::vector<float> z{6, 5, 3, 1, 0.98f, 0.97f, 0.96f, 0.95f};
    std::vector<int32_t> id{0, 1, 2, 3}, res{-1, -1, -1, -1, 0, -1, 1, 2};
    auto w = weights(z, id); const auto orig = w; const auto orig_id = id;
    gated_prior(z, res, id, w, {});
    assert(id == orig_id && std::memcmp(w.data(), orig.data(), w.size() * sizeof(float)) == 0);
    PriorConfig p{true, 2, 1, 2, 0.05, 0.1};
    const auto s = gated_prior(z, res, id, w, p);
    assert(s.swaps == 1 && id[0] == 0 && id[1] == 1 && id[2] == 2 && id[3] == 4);
    assert(std::abs(total(w) - total(orig)) < 1e-6);
    assert(std::abs(l1(orig_id, orig, id, w, z.size()) - 2 * s.removed_mass) < 1e-6);
    p.candidate_window = 4; id = orig_id; w = orig;
    assert(gated_prior(z, res, id, w, p).margin_blocked > 0);
    assert(id[2] == 2);
    p.removed_mass_max = 0; id = orig_id; w = orig;
    assert(gated_prior(z, res, id, w, p).swaps == 0 && id == orig_id && w == orig);
    std::vector<float> mw{0.6f, 0.2f, 0.15f, 0.025f, 0.015f, 0.01f};
    const auto old = mw; const std::vector<uint8_t> cpu{1, 1, 1, 1, 0, 1};
    miss_topk(mw, cpu, {}); assert(std::memcmp(mw.data(), old.data(), mw.size() * sizeof(float)) == 0);
    MissConfig m{true, 3, 0.95, 0.026, 2};
    assert(miss_topk(mw, cpu, m, true).dropped == 0 && mw == old);
    const auto d = miss_topk(mw, cpu, m);
    assert(d.dropped == 2 && mw[3] == 0 && mw[5] == 0 && mw[4] > 0 && mw[2] > 0);
    assert(std::abs(total(mw) - total(old)) < 1e-6);
    double dist = 0; for (std::size_t i = 0; i < mw.size(); ++i) dist += std::abs(mw[i] / total(mw) - old[i] / total(old));
    assert(std::abs(dist - 2 * d.dropped_mass) < 1e-6);
    std::mt19937 rng(42);
    for (int n = 0; n < 2000; ++n) {
        const std::size_t e = 8 + rng() % 80, k = 3 + rng() % (e - 3);
        std::vector<float> l(e); std::vector<int32_t> r(e), a(e);
        for (std::size_t j = 0; j < e; ++j) { l[j] = float(rng() % 1000) / 100; r[j] = rng() % 2 ? 0 : -1; a[j] = j; }
        std::sort(a.begin(), a.end(), [&](int32_t x, int32_t y) { return l[x] != l[y] ? l[x] > l[y] : x < y; });
        const double pk = std::exp(double(l[a[k-1]]) - l[a[0]]);
        double S = 0; for (std::size_t j = 0; j < k; ++j) S += std::exp(double(l[a[j]]) - l[a[0]]);
        a.resize(k); auto b = a; auto x = weights(l, a); auto y = x;
        PriorConfig cfg{true, 2, e-k, k, 0.2, 0.15};
        const auto st = gated_prior(l, r, b, y, cfg);
        assert(b[0] == a[0] && b[1] == a[1]);
        assert(std::abs(total(x) - total(y)) < 1e-6);
        assert(l1(a, x, b, y, e) <= 2 * std::min(cfg.removed_mass_max, st.swaps * std::exp(cfg.margin_max) * pk / S) + 1e-6);
        assert(st.mass_loss <= st.swaps * std::expm1(cfg.margin_max) * pk / S + 1e-12);
        assert(st.hits_after == st.hits_before + st.swaps);
        std::vector<uint8_t> mask(k); for (auto& c : mask) c = rng() % 2;
        const auto pre = y;
        const auto ms = miss_topk(y, mask, {true, 2, 0.95, 0.025, 2});
        assert(ms.dropped <= 2 && ms.dropped_mass <= 0.05 + 1e-12);
        assert(std::abs(total(pre) - total(y)) < 1e-6);
        for (std::size_t j = 0; j < k; ++j) if (j < 2 || !mask[j]) assert(y[j] > 0);
        assert(l1(b, pre, b, y, e) <= 2 * ms.dropped_mass + 1e-6);
    }
    std::cout << "PASS: disabled identity, guards, mass conservation, L1 bounds; 2000 deterministic randomized rows\n";
}
