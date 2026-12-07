#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace strata::spec {
class FuzzyGuard {
    std::vector<std::uint8_t> classes_;
public:
    bool load(const std::string& path, std::size_t expected_vocab) {
        classes_.clear();
        if (expected_vocab == 0 || expected_vocab > 10'000'000) return false;
        std::ifstream f(path, std::ios::binary);
        std::array<unsigned char, 12> header{};
        if (!f.read(reinterpret_cast<char*>(header.data()), header.size())) return false;
        constexpr std::array<unsigned char, 8> magic{'S','T','F','U','Z','0','0','2'};
        if (!std::equal(magic.begin(), magic.end(), header.begin())) return false;
        std::uint32_t n = 0;
        for (unsigned i = 0; i < 4; ++i) n |= std::uint32_t(header[8+i]) << (8*i);
        if (n != expected_vocab) return false;
        std::vector<std::uint8_t> tmp(n);
        if (!f.read(reinterpret_cast<char*>(tmp.data()), n)) return false;
        if (f.peek() != std::char_traits<char>::eof() || f.bad()) return false;
        if (std::any_of(tmp.begin(), tmp.end(), [](auto v){ return v > 2; })) return false;
        classes_.swap(tmp);
        return true;
    }
    bool allows(int draft, int target, bool allow_cjk = true) const {
        if (draft == target || draft < 0 || target < 0 ||
            static_cast<std::size_t>(draft) >= classes_.size() ||
            static_cast<std::size_t>(target) >= classes_.size()) return false;
        const auto c = classes_[static_cast<std::size_t>(draft)];
        return c == classes_[static_cast<std::size_t>(target)] && (c == 1 || (c == 2 && allow_cjk));
    }
};
struct FuzzyLimits { int top_k = 2; double max_delta = 0.10; double max_top1 = 0.60; };
inline bool fuzzy_logits_accept(std::span<const float> row, int draft, int target, FuzzyLimits limits = {}) {
    if (draft < 0 || target < 0 || draft == target || static_cast<std::size_t>(draft) >= row.size() ||
        static_cast<std::size_t>(target) >= row.size() || limits.top_k < 2 ||
        !std::isfinite(limits.max_delta) || limits.max_delta < 0 || !std::isfinite(limits.max_top1) ||
        limits.max_top1 <= 0 || limits.max_top1 >= 1) return false;
    const double best = row[static_cast<std::size_t>(target)], proposed = row[static_cast<std::size_t>(draft)];
    if (!std::isfinite(best) || !std::isfinite(proposed) || best < proposed || best - proposed > limits.max_delta) return false;
    std::size_t rank = 0;
    double z = 0;
    for (float x : row) {
        if (!std::isfinite(x) || x > best) return false; // fail closed on argmax disagreement
        if (x >= proposed) ++rank; // pessimistic rank on ties
        z += std::exp(static_cast<double>(x) - best);
    }
    return rank <= static_cast<std::size_t>(limits.top_k) && 1.0/z <= limits.max_top1;
}
} // namespace strata::spec
