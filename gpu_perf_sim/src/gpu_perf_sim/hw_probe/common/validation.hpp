#pragma once
// Portable C++17 probe validation helpers:
//   - Runtime-seeded deterministic SplitMix64 input initializers (defeats constant folding)
//   - Compensated FP64 checksums & relative/absolute tolerance verification
//   - Anti-DCE runtime conditional sink helpers

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MACA__)
#define GPU_PROBE_HOST_DEVICE __host__ __device__
#define GPU_PROBE_DEVICE __device__
#else
#define GPU_PROBE_HOST_DEVICE
#define GPU_PROBE_DEVICE
#endif

namespace gpu_probe {

GPU_PROBE_HOST_DEVICE inline std::uint64_t splitmix64_step(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline std::uint64_t make_runtime_seed(std::uint64_t base_seed, bool mix_wall_clock = false) {
    std::uint64_t s = base_seed;
    if (mix_wall_clock) {
        auto ticks = static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        s ^= ticks;
    }
    return splitmix64_step(s);
}

inline std::vector<float> init_deterministic_f32(std::size_t count, std::uint64_t runtime_seed,
                                                 float lo = 0.5f, float hi = 1.5f) {
    std::vector<float> out(count);
    std::uint64_t st = runtime_seed;
    const double span = static_cast<double>(hi) - static_cast<double>(lo);
    for (std::size_t i = 0; i < count; ++i) {
        std::uint64_t r = splitmix64_step(st);
        double unit = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
        out[i] = static_cast<float>(static_cast<double>(lo) + unit * span);
    }
    return out;
}

inline std::vector<double> init_deterministic_f64(std::size_t count, std::uint64_t runtime_seed,
                                                  double lo = 0.5, double hi = 1.5) {
    std::vector<double> out(count);
    std::uint64_t st = runtime_seed;
    const double span = hi - lo;
    for (std::size_t i = 0; i < count; ++i) {
        std::uint64_t r = splitmix64_step(st);
        double unit = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
        out[i] = lo + unit * span;
    }
    return out;
}

inline std::vector<std::uint32_t> init_deterministic_u32(std::size_t count,
                                                         std::uint64_t runtime_seed) {
    std::vector<std::uint32_t> out(count);
    std::uint64_t st = runtime_seed;
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = static_cast<std::uint32_t>(splitmix64_step(st));
    }
    return out;
}

inline std::uint16_t float_to_bf16_bits_rne(float f) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    std::uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

inline float bf16_bits_to_float(std::uint16_t b) noexcept {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct ChecksumResult {
    std::size_t count = 0;
    bool all_finite = true;
    double sum_f64 = 0.0;
    double abs_sum_f64 = 0.0;
    double l2_norm_f64 = 0.0;
    std::uint64_t bit_mix_u64 = 0ULL;
};

template <typename T>
inline ChecksumResult compute_checksum_f64(const std::vector<T>& data) {
    ChecksumResult res;
    res.count = data.size();
    double sum = 0.0;
    double comp_sum = 0.0;
    double abs_sum = 0.0;
    double sq_sum = 0.0;
    std::uint64_t mix = 0xCBF29CE484222325ULL;

    for (std::size_t i = 0; i < data.size(); ++i) {
        double v = static_cast<double>(data[i]);
        if (!std::isfinite(v)) {
            res.all_finite = false;
            continue;
        }
        // Neumaier compensated summation
        double t = sum + v;
        if (std::abs(sum) >= std::abs(v)) {
            comp_sum += (sum - t) + v;
        } else {
            comp_sum += (v - t) + sum;
        }
        sum = t;
        abs_sum += std::abs(v);
        sq_sum += v * v;

        std::uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        mix ^= bits + 0x9E3779B97F4A7C15ULL + (mix << 6) + (mix >> 2);
    }

    res.sum_f64 = sum + comp_sum;
    res.abs_sum_f64 = abs_sum;
    res.l2_norm_f64 = std::sqrt(sq_sum);
    res.bit_mix_u64 = mix;
    return res;
}

struct ToleranceReport {
    bool passed = true;
    std::size_t count = 0;
    std::size_t mismatch_count = 0;
    std::size_t nonfinite_count = 0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    std::size_t worst_index = 0;
    double expected_at_worst = 0.0;
    double actual_at_worst = 0.0;
};

template <typename ActualT, typename ExpectedT>
inline ToleranceReport verify_tolerance(const std::vector<ActualT>& actual,
                                        const std::vector<ExpectedT>& expected,
                                        double rtol = 1e-5,
                                        double atol = 1e-6) {
    ToleranceReport rep;
    rep.count = actual.size();
    if (actual.size() != expected.size()) {
        rep.passed = false;
        rep.mismatch_count = std::max(actual.size(), expected.size());
        return rep;
    }

    for (std::size_t i = 0; i < actual.size(); ++i) {
        double a = static_cast<double>(actual[i]);
        double e = static_cast<double>(expected[i]);
        if (!std::isfinite(a) || !std::isfinite(e)) {
            rep.passed = false;
            rep.nonfinite_count++;
            rep.mismatch_count++;
            continue;
        }
        double abs_err = std::abs(a - e);
        double denom = std::max(std::abs(e), 1e-30);
        double rel_err = abs_err / denom;
        double bound = atol + rtol * std::abs(e);

        if (abs_err > rep.max_abs_err) {
            rep.max_abs_err = abs_err;
            rep.worst_index = i;
            rep.expected_at_worst = e;
            rep.actual_at_worst = a;
        }
        if (rel_err > rep.max_rel_err) {
            rep.max_rel_err = rel_err;
        }
        if (abs_err > bound) {
            rep.passed = false;
            rep.mismatch_count++;
        }
    }
    return rep;
}

// Runtime-gated anti-DCE sink: compiler cannot eliminate `val` when `sink_gate` is passed
// as a runtime kernel argument (e.g. sink_gate == 0 during pure timing, 1 during check).
template <typename T>
GPU_PROBE_HOST_DEVICE inline void anti_dce_conditional_sink(T* sink_ptr, T val,
                                                            int runtime_sink_gate) {
    if (runtime_sink_gate != 0 && sink_ptr != nullptr) {
        *sink_ptr = val;
    }
}

GPU_PROBE_HOST_DEVICE inline float anti_dce_fold_f32(float acc, float v) noexcept {
    return acc + v;
}

GPU_PROBE_HOST_DEVICE inline std::uint32_t anti_dce_fold_u32(std::uint32_t acc,
                                                             std::uint32_t v) noexcept {
    return (acc ^ v) * 0x01000193U;
}

}  // namespace gpu_probe
