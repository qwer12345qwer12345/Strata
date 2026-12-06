#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

namespace strata::kernels::cpu {
inline bool cluster_cpu_list(const std::string& text, std::vector<int>& out) {
    std::vector<int> v;
    size_t i = 0;
    auto number = [&](int& n) {
        n = 0;
        if (i == text.size() || text[i] < '0' || text[i] > '9') return false;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
            n = n * 10 + text[i++] - '0';
            if (n > 4095) return false;
        }
        return true;
    };
    out.clear();
    for (;;) {
        int a, b;
        if (!number(a)) return false;
        b = a;
        if (i < text.size() && text[i] == '-') { ++i; if (!number(b) || b < a) return false; }
        for (int c = a; c <= b; ++c) v.push_back(c);
        if (i == text.size()) break;
        if (text[i++] != ',') return false;
    }
    std::sort(v.begin(), v.end());
    if (std::adjacent_find(v.begin(), v.end()) != v.end()) return false;
    out = std::move(v);
    return true;
}
inline std::vector<int> read_cluster_list(const std::string& path) {
    std::ifstream in(path);
    std::string s;
    std::vector<int> out;
    if (in >> s) cluster_cpu_list(s, out);
    return out;
}
inline bool cluster_contains(const std::vector<int>& v, int c) {
    return std::find(v.begin(), v.end(), c) != v.end();
}
// Require the target topology, not CPU-number heuristics. Incomplete cache
// groups, unknown PMUs and restricted masks are handled by the caller's fallback.
template<class Cache> bool arrow_clusters(const std::vector<int>& p, const std::vector<int>& e,
                                            Cache cache, std::vector<std::vector<int>>& out) {
    out.clear();
    if (p.size() != 8 || e.size() != 16) return false;
    for (int cpu : p) if (cluster_contains(e, cpu)) return false;
    std::vector<std::vector<int>> groups;
    for (int cpu : e) {
        auto g = cache(cpu);
        std::sort(g.begin(), g.end());
        if (g.size() != 4 || !cluster_contains(g, cpu) || std::adjacent_find(g.begin(), g.end()) != g.end()) return false;
        for (int c : g) if (!cluster_contains(e, c)) return false;
        if (std::find(groups.begin(), groups.end(), g) == groups.end()) groups.push_back(g);
    }
    std::sort(groups.begin(), groups.end());
    std::vector<int> all;
    for (const auto& g : groups) all.insert(all.end(), g.begin(), g.end());
    auto expected = e;
    std::sort(expected.begin(), expected.end()); std::sort(all.begin(), all.end());
    if (groups.size() != 4 || all != expected) return false;
    out = std::move(groups);
    return true;
}
struct ClusterThresholds {
    std::array<double,3> up{1.25,1.80,2.60}, down{1.10,1.50,2.20};
};
// Six comma-separated values: up0,up1,up2,down0,down1,down2.
// Invalid input leaves the caller's thresholds unchanged.
inline bool parse_cluster_thresholds(const std::string& spec, ClusterThresholds& out) {
    std::istringstream in(spec);
    in.imbue(std::locale::classic());
    ClusterThresholds t;
    for (int i = 0; i < 6; ++i) {
        double& v = i < 3 ? t.up[i] : t.down[i-3];
        if (!(in >> v) || !std::isfinite(v) || v < 1.0) return false;
        if (i != 5) { char comma; if (!(in >> comma) || comma != ',') return false; }
    }
    in >> std::ws;
    if (!in.eof()) return false;
    for (int i = 0; i < 3; ++i) {
        if (t.down[i] >= t.up[i]) return false;
        if (i && (t.up[i] <= t.up[i-1] || t.down[i] <= t.down[i-1])) return false;
    }
    out = t;
    return true;
}
struct ClusterGate {
    ClusterThresholds thresholds;
    int grade = 0, pending = 0, votes = 0, cooldown = 0;
    // Workload bands, each storing a rate per grade. Rates are comparable
    // only within a band. Thresholds are uncalibrated starting points for A/B.
    std::array<std::array<double,4>,12> rate{};
    int band(double m, double bytes) const {
        const auto& up = thresholds.up;
        const int mb = m < up[0] ? 0 : m < up[1] ? 1 : m < up[2] ? 2 : 3;
        const int bb = bytes < 4*1048576.0 ? 0 : bytes < 8*1048576.0 ? 1 : 2;
        return mb * 3 + bb;
    }
    int choose(double m, double bytes, int maximum, int fixed = -1) {
        maximum = std::clamp(maximum, 0, 3);
        if (fixed >= 0) { votes = 0; return grade = std::min(fixed, maximum); }
        if (grade > maximum) { grade = maximum; votes = 0; }
        const auto& up = thresholds.up;
        const auto& down = thresholds.down;
        int target = std::min(grade, maximum);
        while (target < maximum && m >= up[target]) ++target;
        while (target > 0 && m < down[target-1]) --target;
        target = std::min(target, bytes < 4*1048576.0 ? 0 : bytes < 8*1048576.0 ? 1 : maximum);
        if (target < grade && (m <= 1.0 || bytes < 4*1048576.0)) { grade = target; votes = 0; return grade; }
        if (cooldown > 0) { --cooldown; target = std::min(target, grade); }
        const auto& v = rate[band(m,bytes)];
        if (grade > 0 && v[grade] > 0 && v[grade-1] > 0 && v[grade] > 1.08*v[grade-1]) {
            target = std::min(target, grade-1); cooldown = 16;
        }
        if (target == grade) { votes = 0; pending = grade; }
        else if (target != pending) { pending = target; votes = 1; }
        else if (++votes >= 3) { grade += target > grade ? 1 : -1; votes = 0; }
        return grade;
    }
    void observe(double m, double bytes, double ns) {
        if (!(bytes > 0 && m > 0 && ns > 0)) return;
        double& v = rate[band(m,bytes)][grade];
        const double sample = ns/(m*bytes);
        v = v == 0 ? sample : 0.875*v + 0.125*sample;
    }
};
} // namespace strata::kernels::cpu
