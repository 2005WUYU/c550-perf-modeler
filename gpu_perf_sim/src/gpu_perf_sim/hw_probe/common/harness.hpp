#pragma once
// Portable C++17 probe harness: CLI parser, RFC 8259 finite JSON writer,
// randomized complete block trial scheduler (std::mt19937), and robust sample statistics.
// Zero vendor runtime dependencies.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gpu_probe {

struct ProbeCliOptions {
    int device = 0;
    int reps = 9;
    int blocks = 3;
    int warmup = 3;
    std::uint64_t seed = 0x9E3779B97F4A7C15ULL;
    std::string out_path;
    std::map<std::string, std::string> extra_args;
};

inline ProbeCliOptions parse_cli(int argc, char** argv) {
    ProbeCliOptions opts;
    auto require_next = [&](int& idx, const char* flag) -> std::string {
        if (idx + 1 >= argc) {
            throw std::invalid_argument(std::string("Missing value after CLI flag ") + flag);
        }
        return std::string(argv[++idx]);
    };

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        std::string key = arg;
        std::string inline_val;
        bool has_inline = false;
        auto eq_pos = arg.find('=');
        if (eq_pos != std::string::npos && arg.rfind("--", 0) == 0) {
            key = arg.substr(0, eq_pos);
            inline_val = arg.substr(eq_pos + 1);
            has_inline = true;
        }
        auto get_val = [&]() -> std::string {
            return has_inline ? inline_val : require_next(i, key.c_str());
        };

        if (key == "--device") {
            opts.device = std::stoi(get_val());
        } else if (key == "--reps") {
            opts.reps = std::stoi(get_val());
        } else if (key == "--blocks") {
            opts.blocks = std::stoi(get_val());
        } else if (key == "--warmup") {
            opts.warmup = std::stoi(get_val());
        } else if (key == "--seed") {
            opts.seed = std::stoull(get_val(), nullptr, 0);
        } else if (key == "--out") {
            opts.out_path = get_val();
        } else if (key == "--help" || key == "-h") {
            std::fprintf(stderr,
                         "Usage: %s [--device N] [--reps N] [--blocks N] [--warmup N] "
                         "[--seed U64] [--out PATH]\n",
                         argv[0]);
            std::exit(0);
        } else if (key.rfind("--", 0) == 0) {
            std::string clean_key = key.substr(2);
            if (has_inline) {
                opts.extra_args[clean_key] = inline_val;
            } else if (i + 1 < argc && std::string_view(argv[i + 1]).rfind("--", 0) != 0) {
                opts.extra_args[clean_key] = std::string(argv[++i]);
            } else {
                opts.extra_args[clean_key] = "true";
            }
        } else {
            throw std::invalid_argument("Unexpected positional CLI argument: " + arg);
        }
    }

    if (opts.device < 0) throw std::invalid_argument("--device must be >= 0");
    if (opts.reps < 1) throw std::invalid_argument("--reps must be >= 1");
    if (opts.blocks < 1) throw std::invalid_argument("--blocks must be >= 1");
    if (opts.warmup < 0) throw std::invalid_argument("--warmup must be >= 0");
    return opts;
}

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string json_quote(std::string_view s) {
    return "\"" + json_escape(s) + "\"";
}

inline std::string json_format_double(double v, int precision = 8) {
    if (!std::isfinite(v)) {
        throw std::invalid_argument("Attempted to serialize non-finite double (NaN/Inf) to JSON");
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

class JsonWriter {
public:
    void begin_object() {
        prefix_value();
        out_ << "{";
        stack_.push_back(Frame{true, 0});
    }

    void end_object() {
        if (stack_.empty() || !stack_.back().is_object) {
            throw std::logic_error("JsonWriter::end_object mismatch");
        }
        stack_.pop_back();
        out_ << "}";
    }

    void begin_array() {
        prefix_value();
        out_ << "[";
        stack_.push_back(Frame{false, 0});
    }

    void end_array() {
        if (stack_.empty() || stack_.back().is_object) {
            throw std::logic_error("JsonWriter::end_array mismatch");
        }
        stack_.pop_back();
        out_ << "]";
    }

    void key(std::string_view k) {
        if (stack_.empty() || !stack_.back().is_object || awaiting_value_) {
            throw std::logic_error("JsonWriter::key called outside object key position");
        }
        if (stack_.back().count > 0) {
            out_ << ",";
        }
        out_ << json_quote(k) << ":";
        stack_.back().count++;
        awaiting_value_ = true;
    }

    void value_null() {
        prefix_value();
        out_ << "null";
    }

    void value(std::nullptr_t) { value_null(); }

    void value(bool b) {
        prefix_value();
        out_ << (b ? "true" : "false");
    }

    void value(int v) {
        prefix_value();
        out_ << v;
    }

    void value(long long v) {
        prefix_value();
        out_ << v;
    }

    void value(unsigned long long v) {
        prefix_value();
        out_ << v;
    }

    void value(std::size_t v) {
        prefix_value();
        out_ << v;
    }

    void value(double v, int precision = 8) {
        prefix_value();
        out_ << json_format_double(v, precision);
    }

    void value(std::string_view s) {
        prefix_value();
        out_ << json_quote(s);
    }

    void value(const char* s) {
        if (s == nullptr) {
            value_null();
        } else {
            value(std::string_view(s));
        }
    }

    void value(const std::vector<double>& vec, int precision = 8) {
        begin_array();
        for (double x : vec) value(x, precision);
        end_array();
    }

    template <typename T>
    void field(std::string_view k, const T& v) {
        key(k);
        value(v);
    }

    std::string str() const {
        if (!stack_.empty() || awaiting_value_) {
            throw std::logic_error("JsonWriter::str called with unclosed container");
        }
        return out_.str();
    }

private:
    struct Frame {
        bool is_object;
        std::size_t count;
    };

    void prefix_value() {
        if (awaiting_value_) {
            awaiting_value_ = false;
            return;
        }
        if (!stack_.empty()) {
            if (stack_.back().is_object) {
                throw std::logic_error("JsonWriter value inside object requires key() first");
            }
            if (stack_.back().count > 0) {
                out_ << ",";
            }
            stack_.back().count++;
        }
    }

    std::ostringstream out_;
    std::vector<Frame> stack_;
    bool awaiting_value_ = false;
};

inline void emit_json_output(const ProbeCliOptions& opts, const std::string& json_payload) {
    if (opts.out_path.empty()) {
        std::fwrite(json_payload.data(), 1, json_payload.size(), stdout);
        if (json_payload.empty() || json_payload.back() != '\n') {
            std::fputc('\n', stdout);
        }
        std::fflush(stdout);
        return;
    }
    std::ofstream ofs(opts.out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Failed to open --out file for writing: " + opts.out_path);
    }
    ofs << json_payload;
    if (json_payload.empty() || json_payload.back() != '\n') {
        ofs << '\n';
    }
    ofs.flush();
    if (!ofs) {
        throw std::runtime_error("Failed while writing JSON output to: " + opts.out_path);
    }
}

struct TrialScheduleEntry {
    int block_index = 0;
    std::size_t condition_index = 0;
    std::size_t global_step = 0;
};

inline std::vector<TrialScheduleEntry> generate_randomized_trial_order(
    std::size_t num_conditions,
    int num_blocks,
    std::uint32_t seed = 0xC0FFEE12U) {
    if (num_conditions == 0 || num_blocks <= 0) {
        return {};
    }
    std::mt19937 rng(seed);
    std::vector<TrialScheduleEntry> schedule;
    schedule.reserve(num_conditions * static_cast<std::size_t>(num_blocks));

    std::vector<std::size_t> perm(num_conditions);
    std::iota(perm.begin(), perm.end(), std::size_t{0});

    std::size_t step = 0;
    for (int b = 0; b < num_blocks; ++b) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (std::size_t cond : perm) {
            schedule.push_back(TrialScheduleEntry{b, cond, step++});
        }
    }
    return schedule;
}

struct SampleStats {
    std::size_t count = 0;
    double min = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double trimmed_mean = 0.0;
    double median = 0.0;
    double p25 = 0.0;
    double p75 = 0.0;
    double p90 = 0.0;
    double iqr = 0.0;
    double mad = 0.0;
};

inline SampleStats compute_sample_stats(const std::vector<double>& samples,
                                        double trim_fraction = 0.10) {
    if (samples.empty()) {
        throw std::invalid_argument("compute_sample_stats requires at least 1 sample");
    }
    if (trim_fraction < 0.0 || trim_fraction >= 0.5) {
        throw std::invalid_argument("trim_fraction must lie in [0.0, 0.5)");
    }
    std::vector<double> sorted = samples;
    for (double v : sorted) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument("compute_sample_stats encountered non-finite sample");
        }
    }
    std::sort(sorted.begin(), sorted.end());

    auto quantile = [](const std::vector<double>& s, double q) -> double {
        double pos = q * static_cast<double>(s.size() - 1);
        std::size_t lo = static_cast<std::size_t>(pos);
        std::size_t hi = std::min(lo + 1, s.size() - 1);
        double frac = pos - static_cast<double>(lo);
        return s[lo] * (1.0 - frac) + s[hi] * frac;
    };

    SampleStats st;
    st.count = sorted.size();
    st.min = sorted.front();
    st.max = sorted.back();
    st.mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / static_cast<double>(st.count);

    std::size_t trim_k = static_cast<std::size_t>(std::floor(trim_fraction * st.count));
    if (2 * trim_k >= st.count) {
        trim_k = 0;
    }
    double trim_sum = std::accumulate(sorted.begin() + static_cast<std::ptrdiff_t>(trim_k),
                                      sorted.end() - static_cast<std::ptrdiff_t>(trim_k), 0.0);
    st.trimmed_mean = trim_sum / static_cast<double>(st.count - 2 * trim_k);

    st.median = quantile(sorted, 0.50);
    st.p25 = quantile(sorted, 0.25);
    st.p75 = quantile(sorted, 0.75);
    st.p90 = quantile(sorted, 0.90);
    st.iqr = st.p75 - st.p25;

    std::vector<double> abs_dev(sorted.size());
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        abs_dev[i] = std::abs(sorted[i] - st.median);
    }
    std::sort(abs_dev.begin(), abs_dev.end());
    st.mad = quantile(abs_dev, 0.50);
    return st;
}

inline void write_sample_stats_json(JsonWriter& jw, const SampleStats& st) {
    jw.begin_object();
    jw.field("count", st.count);
    jw.field("min", st.min);
    jw.field("max", st.max);
    jw.field("mean", st.mean);
    jw.field("trimmed_mean", st.trimmed_mean);
    jw.field("median", st.median);
    jw.field("p25", st.p25);
    jw.field("p75", st.p75);
    jw.field("p90", st.p90);
    jw.field("iqr", st.iqr);
    jw.field("mad", st.mad);
    jw.end_object();
}

}  // namespace gpu_probe
