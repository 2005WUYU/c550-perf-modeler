// Probe P5.0 (Gate G9): Multi-Device Fabric Foundation — F0 Topology, F1 All-Pairs P2P,
// and F2 Simultaneous Multi-Peer Fan-Out, Fan-In & Striped Bidirectional TX+RX.
// Generic for any visible GPU count N >= 2.

#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"
#include "gpu_perf_sim/hw_probe/common/harness.hpp"
#include "gpu_perf_sim/hw_probe/common/measurement.hpp"
#include "gpu_perf_sim/hw_probe/common/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kKiB = 1024ULL;
constexpr std::size_t kMiB = 1024ULL * 1024ULL;
constexpr std::size_t kSlot0CapBytes = 64ULL * kMiB;
constexpr std::size_t kOtherSlotCapBytes = 32ULL * kMiB;

// Collision-resistant deterministic 32-bit word encoding of (src_rank, dst_rank, word_idx, salt).
GPU_PROBE_HOST_DEVICE __forceinline__ std::uint32_t encode_rank_word(
    std::uint32_t src_rank,
    std::uint32_t dst_rank,
    std::size_t word_idx,
    std::uint32_t epoch_salt) noexcept {
    std::uint64_t key = (static_cast<std::uint64_t>(src_rank & 0xFFU) << 56) |
                        (static_cast<std::uint64_t>(dst_rank & 0xFFU) << 48) |
                        (static_cast<std::uint64_t>(epoch_salt & 0xFFFFU) << 32) |
                        static_cast<std::uint64_t>(word_idx & 0xFFFFFFFFULL);
    key ^= (key >> 30);
    key *= 0xBF58476D1CE4E5B9ULL;
    key ^= (key >> 27);
    key *= 0x94D049BB133111EBULL;
    key ^= (key >> 31);
    std::uint32_t mixed = static_cast<std::uint32_t>(key ^ (key >> 32));
    mixed ^= ((src_rank & 0xFU) << 28) ^ ((dst_rank & 0xFU) << 24);
    return mixed == 0U ? 0xA5A55A5AU : mixed;
}

__global__ __launch_bounds__(256) void encode_rank_payload_kernel(
    uint4* __restrict__ buf,
    std::size_t n_u4,
    std::uint32_t src_rank,
    std::uint32_t dst_rank,
    std::uint32_t epoch_salt) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < n_u4; i += stride) {
        const std::size_t base = i * 4ULL;
        uint4 v;
        v.x = encode_rank_word(src_rank, dst_rank, base + 0ULL, epoch_salt);
        v.y = encode_rank_word(src_rank, dst_rank, base + 1ULL, epoch_salt);
        v.z = encode_rank_word(src_rank, dst_rank, base + 2ULL, epoch_salt);
        v.w = encode_rank_word(src_rank, dst_rank, base + 3ULL, epoch_salt);
        buf[i] = v;
    }
}

__global__ __launch_bounds__(256) void verify_rank_payload_kernel(
    const uint4* __restrict__ buf,
    std::size_t n_u4,
    std::uint32_t src_rank,
    std::uint32_t dst_rank,
    std::uint32_t epoch_salt,
    unsigned long long* __restrict__ err_count,
    unsigned long long* __restrict__ sum_out) {
    __shared__ unsigned long long s_err[256];
    __shared__ unsigned long long s_sum[256];

    const unsigned int lane = threadIdx.x;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + lane;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    unsigned long long local_err = 0ULL;
    unsigned long long local_sum = 0ULL;
    for (std::size_t i = tid; i < n_u4; i += stride) {
        const std::size_t base = i * 4ULL;
        const uint4 v = buf[i];
        const std::uint32_t e0 = encode_rank_word(src_rank, dst_rank, base + 0ULL, epoch_salt);
        const std::uint32_t e1 = encode_rank_word(src_rank, dst_rank, base + 1ULL, epoch_salt);
        const std::uint32_t e2 = encode_rank_word(src_rank, dst_rank, base + 2ULL, epoch_salt);
        const std::uint32_t e3 = encode_rank_word(src_rank, dst_rank, base + 3ULL, epoch_salt);
        local_err += static_cast<unsigned long long>(v.x != e0) +
                     static_cast<unsigned long long>(v.y != e1) +
                     static_cast<unsigned long long>(v.z != e2) +
                     static_cast<unsigned long long>(v.w != e3);
        local_sum += static_cast<unsigned long long>(v.x) +
                     static_cast<unsigned long long>(v.y) +
                     static_cast<unsigned long long>(v.z) +
                     static_cast<unsigned long long>(v.w);
    }

    s_err[lane] = local_err;
    s_sum[lane] = local_sum;
    gpu_probe::sync_threads();

    for (unsigned int offset = blockDim.x / 2U; offset > 0U; offset >>= 1U) {
        if (lane < offset) {
            s_err[lane] += s_err[lane + offset];
            s_sum[lane] += s_sum[lane + offset];
        }
        gpu_probe::sync_threads();
    }

    if (lane == 0U) {
        if (s_err[0] > 0ULL) {
            gpu_probe::atomic_add(err_count, s_err[0]);
        }
        gpu_probe::atomic_add(sum_out, s_sum[0]);
    }
}

__global__ __launch_bounds__(64) void gate_hold_kernel(
    std::uint64_t spin_iters,
    std::uint64_t* __restrict__ sink) {
    std::uint64_t x = static_cast<std::uint64_t>(threadIdx.x) + 0x9E3779B97F4A7C15ULL;
    #pragma unroll 1
    for (std::uint64_t i = 0; i < spin_iters; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    }
    if (threadIdx.x == 0U) {
        *sink = x;
    }
}

__global__ __launch_bounds__(256) void p2p_remote_copy_u4_kernel(
    uint4* __restrict__ remote_dst,
    const uint4* __restrict__ local_src,
    std::size_t n_u4) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::size_t i = tid;
    const std::size_t limit = (n_u4 >= 3ULL * stride) ? (n_u4 - 3ULL * stride) : 0ULL;
    for (; i < limit; i += 4ULL * stride) {
        const uint4 v0 = local_src[i];
        const uint4 v1 = local_src[i + stride];
        const uint4 v2 = local_src[i + 2ULL * stride];
        const uint4 v3 = local_src[i + 3ULL * stride];
        remote_dst[i] = v0;
        remote_dst[i + stride] = v1;
        remote_dst[i + 2ULL * stride] = v2;
        remote_dst[i + 3ULL * stride] = v3;
    }
    for (; i < n_u4; i += stride) {
        remote_dst[i] = local_src[i];
    }
}

std::vector<std::string> split_csv(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream ss(text);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        auto first = tok.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        auto last = tok.find_last_not_of(" \t\r\n");
        out.push_back(tok.substr(first, last - first + 1));
    }
    return out;
}

std::string format_pci_bdf(int domain, int bus, int device) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.0",
                  static_cast<unsigned>(domain & 0xFFFF),
                  static_cast<unsigned>(bus & 0xFF),
                  static_cast<unsigned>(device & 0xFF));
    return std::string(buf);
}

int read_sysfs_numa_node(const std::string& pci_bdf) {
    std::string path = "/sys/bus/pci/devices/" + pci_bdf + "/numa_node";
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return -1;
    }
    int node = -1;
    if (!(ifs >> node)) {
        return -1;
    }
    return node;
}

std::string read_sysfs_local_cpulist(const std::string& pci_bdf) {
    std::string path = "/sys/bus/pci/devices/" + pci_bdf + "/local_cpulist";
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return "";
    }
    std::string line;
    std::getline(ifs, line);
    auto last = line.find_last_not_of(" \t\r\n");
    if (last == std::string::npos) return "";
    return line.substr(0, last + 1);
}

struct ActiveDeviceInfo {
    int rank = 0;
    int runtime_device_id = 0;
    std::string endpoint_id;
    gpu_probe::DeviceProperties props;
    int pci_domain = 0;
    int pci_bus = 0;
    int pci_device = 0;
    std::string pci_bdf;
    int numa_node = -1;
    std::string local_cpulist;
};

struct KernelIntrospectionEntry {
    std::string name;
    int block_threads = 256;
    gpu_probe::KernelAttributes attrs;
    int max_active_blocks_per_cu = 0;
};

struct FabricWorkspace {
    int n_gpus = 0;
    int max_peers = 0;
    std::vector<ActiveDeviceInfo> devs;
    std::vector<std::vector<int>> can_access;
    std::vector<std::vector<int>> p2p_enabled;

    std::vector<std::vector<void*>> src_buf;
    std::vector<std::vector<void*>> dst_buf;
    std::vector<std::size_t> slot_cap_bytes;

    std::vector<std::uint64_t*> gate_sink;
    std::vector<unsigned long long*> verify_err;
    std::vector<unsigned long long*> verify_sum;

    std::vector<mcStream_t> join_stream;
    std::vector<std::vector<mcStream_t>> peer_stream;
    std::vector<mcEvent_t> gate_event;
    std::vector<mcEvent_t> end_event;
    std::vector<mcEvent_t> aux_start;
    std::vector<mcEvent_t> aux_end;
    std::vector<std::vector<mcEvent_t>> start_event;
    std::vector<std::vector<mcEvent_t>> done_event;

    std::uint32_t next_salt = 0x1357U;
    std::size_t checks_run = 0;
    std::size_t passed_checks = 0;
    std::size_t failed_checks = 0;
    unsigned long long total_words_verified = 0ULL;
    unsigned long long total_bytes_verified = 0ULL;
    unsigned long long total_mismatch_words = 0ULL;

    void allocate(const std::vector<ActiveDeviceInfo>& active_devs) {
        devs = active_devs;
        n_gpus = static_cast<int>(devs.size());
        max_peers = std::max(1, n_gpus - 1);

        slot_cap_bytes.assign(static_cast<std::size_t>(max_peers), kOtherSlotCapBytes);
        slot_cap_bytes[0] = kSlot0CapBytes;

        src_buf.assign(static_cast<std::size_t>(n_gpus),
                       std::vector<void*>(static_cast<std::size_t>(max_peers), nullptr));
        dst_buf.assign(static_cast<std::size_t>(n_gpus),
                       std::vector<void*>(static_cast<std::size_t>(max_peers), nullptr));
        gate_sink.assign(static_cast<std::size_t>(n_gpus), nullptr);
        verify_err.assign(static_cast<std::size_t>(n_gpus), nullptr);
        verify_sum.assign(static_cast<std::size_t>(n_gpus), nullptr);

        join_stream.assign(static_cast<std::size_t>(n_gpus), nullptr);
        peer_stream.assign(static_cast<std::size_t>(n_gpus),
                           std::vector<mcStream_t>(static_cast<std::size_t>(max_peers), nullptr));
        gate_event.assign(static_cast<std::size_t>(n_gpus), nullptr);
        end_event.assign(static_cast<std::size_t>(n_gpus), nullptr);
        aux_start.assign(static_cast<std::size_t>(n_gpus), nullptr);
        aux_end.assign(static_cast<std::size_t>(n_gpus), nullptr);
        start_event.assign(static_cast<std::size_t>(n_gpus),
                            std::vector<mcEvent_t>(static_cast<std::size_t>(max_peers), nullptr));
        done_event.assign(static_cast<std::size_t>(n_gpus),
                           std::vector<mcEvent_t>(static_cast<std::size_t>(max_peers), nullptr));

        for (int g = 0; g < n_gpus; ++g) {
            gpu_probe::set_device(devs[g].runtime_device_id);
            GPU_CHECK(mcStreamCreateWithFlags(&join_stream[g], mcStreamNonBlocking));
            GPU_CHECK(mcEventCreateWithFlags(&gate_event[g], mcEventDefault));
            GPU_CHECK(mcEventCreateWithFlags(&end_event[g], mcEventDefault));
            GPU_CHECK(mcEventCreateWithFlags(&aux_start[g], mcEventDefault));
            GPU_CHECK(mcEventCreateWithFlags(&aux_end[g], mcEventDefault));

            gate_sink[g] = gpu_probe::malloc_typed<std::uint64_t>(1);
            verify_err[g] = gpu_probe::malloc_typed<unsigned long long>(1);
            verify_sum[g] = gpu_probe::malloc_typed<unsigned long long>(1);

            for (int slot = 0; slot < max_peers; ++slot) {
                src_buf[g][slot] = gpu_probe::malloc(slot_cap_bytes[slot]);
                dst_buf[g][slot] = gpu_probe::malloc(slot_cap_bytes[slot]);
                GPU_CHECK(mcStreamCreateWithFlags(&peer_stream[g][slot], mcStreamNonBlocking));
                GPU_CHECK(mcEventCreateWithFlags(&start_event[g][slot], mcEventDefault));
                GPU_CHECK(mcEventCreateWithFlags(&done_event[g][slot], mcEventDefault));
            }
        }
    }

    void destroy() {
        for (int g = 0; g < n_gpus; ++g) {
            gpu_probe::set_device(devs[g].runtime_device_id);
            for (int slot = 0; slot < max_peers; ++slot) {
                gpu_probe::free(src_buf[g][slot]);
                gpu_probe::free(dst_buf[g][slot]);
                if (start_event[g][slot] != nullptr) (void)mcEventDestroy(start_event[g][slot]);
                if (done_event[g][slot] != nullptr) (void)mcEventDestroy(done_event[g][slot]);
                if (peer_stream[g][slot] != nullptr) (void)mcStreamDestroy(peer_stream[g][slot]);
            }
            gpu_probe::free(gate_sink[g]);
            gpu_probe::free(verify_err[g]);
            gpu_probe::free(verify_sum[g]);
            if (gate_event[g] != nullptr) (void)mcEventDestroy(gate_event[g]);
            if (end_event[g] != nullptr) (void)mcEventDestroy(end_event[g]);
            if (aux_start[g] != nullptr) (void)mcEventDestroy(aux_start[g]);
            if (aux_end[g] != nullptr) (void)mcEventDestroy(aux_end[g]);
            if (join_stream[g] != nullptr) (void)mcStreamDestroy(join_stream[g]);
        }
        n_gpus = 0;
    }

    void sync_all() const {
        for (int g = 0; g < n_gpus; ++g) {
            gpu_probe::set_device(devs[g].runtime_device_id);
            gpu_probe::device_synchronize();
        }
    }

    unsigned choose_copy_grid_blocks(int rank, std::size_t n_u4, int concurrent_streams = 1) const {
        const int cu_count = std::max(1, devs[rank].props.compute_unit_count);
        const int max_blocks_for_stream =
            std::max(8, (cu_count * 2) / std::max(1, concurrent_streams));
        const std::size_t needed = std::max<std::size_t>(1ULL, (n_u4 + 255ULL) / 256ULL);
        return static_cast<unsigned>(
            std::min<std::size_t>(static_cast<std::size_t>(max_blocks_for_stream), needed));
    }

    std::uint32_t next_epoch_salt() noexcept {
        next_salt = (next_salt + 0x7F4AU) & 0xFFFFU;
        if (next_salt == 0U) next_salt = 1U;
        return next_salt;
    }

    void encode_src_buffer(int src_rank, int slot, std::size_t bytes,
                           int dst_rank, std::uint32_t salt) const {
        if (bytes > slot_cap_bytes[slot] || (bytes % sizeof(uint4)) != 0ULL) {
            throw std::invalid_argument("Invalid buffer size in encode_src_buffer");
        }
        gpu_probe::set_device(devs[src_rank].runtime_device_id);
        const std::size_t n_u4 = bytes / sizeof(uint4);
        const unsigned grid = choose_copy_grid_blocks(src_rank, n_u4, 1);
        gpu_probe::launch_kernel(
            encode_rank_payload_kernel, dim3(grid), dim3(256), 0, join_stream[src_rank],
            static_cast<uint4*>(src_buf[src_rank][slot]), n_u4,
            static_cast<std::uint32_t>(src_rank), static_cast<std::uint32_t>(dst_rank), salt);
    }

    void clear_dst_buffer(int dst_rank, int slot, std::size_t bytes) const {
        if (bytes > slot_cap_bytes[slot]) {
            throw std::invalid_argument("Invalid buffer size in clear_dst_buffer");
        }
        gpu_probe::set_device(devs[dst_rank].runtime_device_id);
        GPU_CHECK(mcMemsetAsync(dst_buf[dst_rank][slot], 0, bytes, join_stream[dst_rank]));
    }

    void verify_dst_buffer(int src_rank, int dst_rank, int dst_slot, std::size_t bytes,
                           std::uint32_t salt, const char* context_tag) {
        gpu_probe::set_device(devs[dst_rank].runtime_device_id);
        GPU_CHECK(mcMemsetAsync(verify_err[dst_rank], 0, sizeof(unsigned long long),
                                join_stream[dst_rank]));
        GPU_CHECK(mcMemsetAsync(verify_sum[dst_rank], 0, sizeof(unsigned long long),
                                join_stream[dst_rank]));
        const std::size_t n_u4 = bytes / sizeof(uint4);
        const unsigned grid = choose_copy_grid_blocks(dst_rank, n_u4, 1);
        gpu_probe::launch_kernel(
            verify_rank_payload_kernel, dim3(grid), dim3(256), 0, join_stream[dst_rank],
            static_cast<const uint4*>(dst_buf[dst_rank][dst_slot]), n_u4,
            static_cast<std::uint32_t>(src_rank), static_cast<std::uint32_t>(dst_rank), salt,
            verify_err[dst_rank], verify_sum[dst_rank]);
        GPU_CHECK(mcStreamSynchronize(join_stream[dst_rank]));

        unsigned long long h_err = 0ULL;
        unsigned long long h_sum = 0ULL;
        gpu_probe::memcpy(&h_err, verify_err[dst_rank], sizeof(unsigned long long),
                          gpu_probe::MemcpyKind::DeviceToHost);
        gpu_probe::memcpy(&h_sum, verify_sum[dst_rank], sizeof(unsigned long long),
                          gpu_probe::MemcpyKind::DeviceToHost);

        checks_run += 1;
        total_words_verified += static_cast<unsigned long long>(n_u4 * 4ULL);
        total_bytes_verified += static_cast<unsigned long long>(bytes);
        total_mismatch_words += h_err;

        if (h_err != 0ULL || h_sum == 0ULL) {
            failed_checks += 1;
            std::fprintf(
                stderr,
                "PAYLOAD VERIFICATION FAILED [%s]: src_rank=%d -> dst_rank=%d bytes=%zu "
                "salt=0x%04x err_words=%llu checksum=%llu\n",
                context_tag, src_rank, dst_rank, bytes, static_cast<unsigned>(salt), h_err, h_sum);
            std::exit(2);
        }
        passed_checks += 1;
    }
};

enum class F1Mode {
    UniDma = 0,
    UniCu = 1,
    BiDma = 2,
    BiCu = 3,
};

const char* f1_mode_name(F1Mode m) noexcept {
    switch (m) {
        case F1Mode::UniDma: return "unidirectional_dma";
        case F1Mode::UniCu: return "unidirectional_cu";
        case F1Mode::BiDma: return "bidirectional_dma";
        case F1Mode::BiCu: return "bidirectional_cu";
    }
    return "unknown";
}

bool is_bidirectional_mode(F1Mode m) noexcept {
    return m == F1Mode::BiDma || m == F1Mode::BiCu;
}

bool is_cu_mode(F1Mode m) noexcept {
    return m == F1Mode::UniCu || m == F1Mode::BiCu;
}

struct F1Condition {
    F1Mode mode = F1Mode::UniDma;
    int src = 0;
    int dst = 1;
    std::size_t bytes = 4096;
    bool supported = true;
    std::string unsupported_reason;

    std::vector<double> samples_us;
    std::vector<double> block_medians_us;
    bool payload_verified = false;
};

double execute_f1_single_rep(FabricWorkspace& ws, const F1Condition& cond) {
    const int s_dev = ws.devs[cond.src].runtime_device_id;
    const int d_dev = ws.devs[cond.dst].runtime_device_id;
    const std::size_t n_u4 = cond.bytes / sizeof(uint4);

    if (cond.mode == F1Mode::UniDma) {
        gpu_probe::set_device(s_dev);
        mcStream_t st = ws.peer_stream[cond.src][0];
        GPU_CHECK(mcEventRecord(ws.start_event[cond.src][0], st));
        gpu_probe::memcpy_peer_async(ws.dst_buf[cond.dst][0], d_dev,
                                     ws.src_buf[cond.src][0], s_dev,
                                     cond.bytes, st);
        GPU_CHECK(mcEventRecord(ws.done_event[cond.src][0], st));
        GPU_CHECK(mcEventSynchronize(ws.done_event[cond.src][0]));
        float ms = 0.0f;
        GPU_CHECK(mcEventElapsedTime(&ms, ws.start_event[cond.src][0], ws.done_event[cond.src][0]));
        return static_cast<double>(ms) * 1000.0;
    }

    if (cond.mode == F1Mode::UniCu) {
        gpu_probe::set_device(s_dev);
        mcStream_t st = ws.peer_stream[cond.src][0];
        const unsigned grid = ws.choose_copy_grid_blocks(cond.src, n_u4, 1);
        GPU_CHECK(mcEventRecord(ws.start_event[cond.src][0], st));
        gpu_probe::launch_kernel(
            p2p_remote_copy_u4_kernel, dim3(grid), dim3(256), 0, st,
            static_cast<uint4*>(ws.dst_buf[cond.dst][0]),
            static_cast<const uint4*>(ws.src_buf[cond.src][0]),
            n_u4);
        GPU_CHECK(mcEventRecord(ws.done_event[cond.src][0], st));
        GPU_CHECK(mcEventSynchronize(ws.done_event[cond.src][0]));
        float ms = 0.0f;
        GPU_CHECK(mcEventElapsedTime(&ms, ws.start_event[cond.src][0], ws.done_event[cond.src][0]));
        return static_cast<double>(ms) * 1000.0;
    }

    // Bidirectional modes (src <-> dst simultaneously), gated and timed on src's clock domain.
    gpu_probe::set_device(s_dev);
    gpu_probe::launch_kernel(gate_hold_kernel, dim3(1), dim3(64), 0, ws.join_stream[cond.src],
                             std::uint64_t{28000ULL}, ws.gate_sink[cond.src]);
    GPU_CHECK(mcEventRecord(ws.gate_event[cond.src], ws.join_stream[cond.src]));

    // Forward transfer: src -> dst (slot 0 -> slot 0)
    GPU_CHECK(mcStreamWaitEvent(ws.peer_stream[cond.src][0], ws.gate_event[cond.src], 0));
    if (cond.mode == F1Mode::BiDma) {
        gpu_probe::memcpy_peer_async(ws.dst_buf[cond.dst][0], d_dev,
                                     ws.src_buf[cond.src][0], s_dev,
                                     cond.bytes, ws.peer_stream[cond.src][0]);
    } else {
        const unsigned grid_fwd = ws.choose_copy_grid_blocks(cond.src, n_u4, 1);
        gpu_probe::launch_kernel(
            p2p_remote_copy_u4_kernel, dim3(grid_fwd), dim3(256), 0, ws.peer_stream[cond.src][0],
            static_cast<uint4*>(ws.dst_buf[cond.dst][0]),
            static_cast<const uint4*>(ws.src_buf[cond.src][0]),
            n_u4);
    }
    GPU_CHECK(mcEventRecord(ws.done_event[cond.src][0], ws.peer_stream[cond.src][0]));

    // Reverse transfer: dst -> src (slot 0 -> slot 0)
    gpu_probe::set_device(d_dev);
    GPU_CHECK(mcStreamWaitEvent(ws.peer_stream[cond.dst][0], ws.gate_event[cond.src], 0));
    if (cond.mode == F1Mode::BiDma) {
        gpu_probe::memcpy_peer_async(ws.dst_buf[cond.src][0], s_dev,
                                     ws.src_buf[cond.dst][0], d_dev,
                                     cond.bytes, ws.peer_stream[cond.dst][0]);
    } else {
        const unsigned grid_rev = ws.choose_copy_grid_blocks(cond.dst, n_u4, 1);
        gpu_probe::launch_kernel(
            p2p_remote_copy_u4_kernel, dim3(grid_rev), dim3(256), 0, ws.peer_stream[cond.dst][0],
            static_cast<uint4*>(ws.dst_buf[cond.src][0]),
            static_cast<const uint4*>(ws.src_buf[cond.dst][0]),
            n_u4);
    }
    GPU_CHECK(mcEventRecord(ws.done_event[cond.dst][0], ws.peer_stream[cond.dst][0]));

    // Join both directions on src's join_stream
    gpu_probe::set_device(s_dev);
    GPU_CHECK(mcStreamWaitEvent(ws.join_stream[cond.src], ws.done_event[cond.src][0], 0));
    GPU_CHECK(mcStreamWaitEvent(ws.join_stream[cond.src], ws.done_event[cond.dst][0], 0));
    GPU_CHECK(mcEventRecord(ws.end_event[cond.src], ws.join_stream[cond.src]));
    GPU_CHECK(mcEventSynchronize(ws.end_event[cond.src]));

    float ms = 0.0f;
    GPU_CHECK(mcEventElapsedTime(&ms, ws.gate_event[cond.src], ws.end_event[cond.src]));
    return static_cast<double>(ms) * 1000.0;
}

void verify_f1_condition(FabricWorkspace& ws, F1Condition& cond) {
    if (!cond.supported) return;
    const std::uint32_t salt_fwd = ws.next_epoch_salt();
    ws.encode_src_buffer(cond.src, 0, cond.bytes, cond.dst, salt_fwd);
    ws.clear_dst_buffer(cond.dst, 0, cond.bytes);

    std::uint32_t salt_rev = 0U;
    if (is_bidirectional_mode(cond.mode)) {
        salt_rev = ws.next_epoch_salt();
        ws.encode_src_buffer(cond.dst, 0, cond.bytes, cond.src, salt_rev);
        ws.clear_dst_buffer(cond.src, 0, cond.bytes);
    }
    ws.sync_all();

    (void)execute_f1_single_rep(ws, cond);

    ws.verify_dst_buffer(cond.src, cond.dst, 0, cond.bytes, salt_fwd, f1_mode_name(cond.mode));
    if (is_bidirectional_mode(cond.mode)) {
        ws.verify_dst_buffer(cond.dst, cond.src, 0, cond.bytes, salt_rev, f1_mode_name(cond.mode));
    }
    cond.payload_verified = true;
}

enum class F2Direction {
    FanOut = 0,
    FanIn = 1,
};

struct F2FanCondition {
    F2Direction direction = F2Direction::FanOut;
    bool use_cu = false;
    std::string sizing_mode;
    int root = 0;
    std::vector<int> peers;
    std::size_t bytes_per_peer = 0;
    std::size_t total_bytes = 0;
    bool supported = true;
    std::string unsupported_reason;

    std::vector<double> samples_us;
    std::vector<double> block_medians_us;
    bool payload_verified = false;
};

double execute_f2_fan_single_rep(FabricWorkspace& ws, const F2FanCondition& cond) {
    const int k = static_cast<int>(cond.peers.size());
    const int r_dev = ws.devs[cond.root].runtime_device_id;
    const std::size_t n_u4 = cond.bytes_per_peer / sizeof(uint4);
    const std::uint64_t hold_iters = 24000ULL + 6000ULL * static_cast<std::uint64_t>(k);

    gpu_probe::set_device(r_dev);
    if (k > 1 || cond.direction == F2Direction::FanIn) {
        gpu_probe::launch_kernel(gate_hold_kernel, dim3(1), dim3(64), 0, ws.join_stream[cond.root],
                                 hold_iters, ws.gate_sink[cond.root]);
    }
    GPU_CHECK(mcEventRecord(ws.gate_event[cond.root], ws.join_stream[cond.root]));

    if (cond.direction == F2Direction::FanOut) {
        const unsigned grid = ws.choose_copy_grid_blocks(cond.root, n_u4, k);
        for (int j = 0; j < k; ++j) {
            const int d = cond.peers[j];
            const int d_dev = ws.devs[d].runtime_device_id;
            mcStream_t st = ws.peer_stream[cond.root][j];
            GPU_CHECK(mcStreamWaitEvent(st, ws.gate_event[cond.root], 0));
            if (!cond.use_cu) {
                gpu_probe::memcpy_peer_async(ws.dst_buf[d][j], d_dev,
                                             ws.src_buf[cond.root][j], r_dev,
                                             cond.bytes_per_peer, st);
            } else {
                gpu_probe::launch_kernel(
                    p2p_remote_copy_u4_kernel, dim3(grid), dim3(256), 0, st,
                    static_cast<uint4*>(ws.dst_buf[d][j]),
                    static_cast<const uint4*>(ws.src_buf[cond.root][j]),
                    n_u4);
            }
            GPU_CHECK(mcEventRecord(ws.done_event[cond.root][j], st));
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[cond.root], ws.done_event[cond.root][j], 0));
        }
    } else {
        // FanIn: each peer s_j simultaneously pushes bytes_per_peer into root's dst_buf[root][j]
        for (int j = 0; j < k; ++j) {
            const int s = cond.peers[j];
            const int s_dev = ws.devs[s].runtime_device_id;
            gpu_probe::set_device(s_dev);
            mcStream_t st = ws.peer_stream[s][0];
            GPU_CHECK(mcStreamWaitEvent(st, ws.gate_event[cond.root], 0));
            if (!cond.use_cu) {
                gpu_probe::memcpy_peer_async(ws.dst_buf[cond.root][j], r_dev,
                                             ws.src_buf[s][0], s_dev,
                                             cond.bytes_per_peer, st);
            } else {
                const unsigned grid = ws.choose_copy_grid_blocks(s, n_u4, 1);
                gpu_probe::launch_kernel(
                    p2p_remote_copy_u4_kernel, dim3(grid), dim3(256), 0, st,
                    static_cast<uint4*>(ws.dst_buf[cond.root][j]),
                    static_cast<const uint4*>(ws.src_buf[s][0]),
                    n_u4);
            }
            GPU_CHECK(mcEventRecord(ws.done_event[s][0], st));
        }
        gpu_probe::set_device(r_dev);
        for (int j = 0; j < k; ++j) {
            const int s = cond.peers[j];
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[cond.root], ws.done_event[s][0], 0));
        }
    }

    gpu_probe::set_device(r_dev);
    GPU_CHECK(mcEventRecord(ws.end_event[cond.root], ws.join_stream[cond.root]));
    GPU_CHECK(mcEventSynchronize(ws.end_event[cond.root]));

    float ms = 0.0f;
    GPU_CHECK(mcEventElapsedTime(&ms, ws.gate_event[cond.root], ws.end_event[cond.root]));
    return static_cast<double>(ms) * 1000.0;
}

void verify_f2_fan_condition(FabricWorkspace& ws, F2FanCondition& cond) {
    if (!cond.supported) return;
    const int k = static_cast<int>(cond.peers.size());
    std::vector<std::uint32_t> salts(static_cast<std::size_t>(k), 0U);
    for (int j = 0; j < k; ++j) {
        salts[j] = ws.next_epoch_salt();
        if (cond.direction == F2Direction::FanOut) {
            ws.encode_src_buffer(cond.root, j, cond.bytes_per_peer, cond.peers[j], salts[j]);
            ws.clear_dst_buffer(cond.peers[j], j, cond.bytes_per_peer);
        } else {
            ws.encode_src_buffer(cond.peers[j], 0, cond.bytes_per_peer, cond.root, salts[j]);
            ws.clear_dst_buffer(cond.root, j, cond.bytes_per_peer);
        }
    }
    ws.sync_all();

    (void)execute_f2_fan_single_rep(ws, cond);

    const char* tag = (cond.direction == F2Direction::FanOut)
                          ? (cond.use_cu ? "f2_fanout_cu" : "f2_fanout_dma")
                          : (cond.use_cu ? "f2_fanin_cu" : "f2_fanin_dma");
    for (int j = 0; j < k; ++j) {
        if (cond.direction == F2Direction::FanOut) {
            ws.verify_dst_buffer(cond.root, cond.peers[j], j, cond.bytes_per_peer, salts[j], tag);
        } else {
            ws.verify_dst_buffer(cond.peers[j], cond.root, j, cond.bytes_per_peer, salts[j], tag);
        }
    }
    cond.payload_verified = true;
}

struct F2StripedCondition {
    bool use_cu = false;
    std::string label;
    std::size_t target_per_gpu_bytes = 0;
    std::size_t bytes_per_peer = 0;
    std::size_t per_gpu_tx_bytes = 0;
    std::size_t cluster_total_tx_bytes = 0;
    bool supported = true;
    std::string unsupported_reason;

    std::vector<double> samples_us;
    std::vector<double> block_medians_us;
    bool payload_verified = false;
};

double execute_f2_striped_single_rep(FabricWorkspace& ws, const F2StripedCondition& cond) {
    const int n = ws.n_gpus;
    const int k = n - 1;
    const std::size_t n_u4 = cond.bytes_per_peer / sizeof(uint4);
    const std::uint64_t hold_iters =
        32000ULL + 5000ULL * static_cast<std::uint64_t>(n * k);

    gpu_probe::set_device(ws.devs[0].runtime_device_id);
    gpu_probe::launch_kernel(gate_hold_kernel, dim3(1), dim3(64), 0, ws.join_stream[0],
                             hold_iters, ws.gate_sink[0]);
    GPU_CHECK(mcEventRecord(ws.gate_event[0], ws.join_stream[0]));

    for (int g = 0; g < n; ++g) {
        const int g_dev = ws.devs[g].runtime_device_id;
        gpu_probe::set_device(g_dev);
        const unsigned grid = ws.choose_copy_grid_blocks(g, n_u4, k);
        for (int slot = 0; slot < k; ++slot) {
            const int d = (g + slot + 1) % n;
            const int d_dev = ws.devs[d].runtime_device_id;
            mcStream_t st = ws.peer_stream[g][slot];
            GPU_CHECK(mcStreamWaitEvent(st, ws.gate_event[0], 0));
            if (!cond.use_cu) {
                gpu_probe::memcpy_peer_async(ws.dst_buf[d][slot], d_dev,
                                             ws.src_buf[g][slot], g_dev,
                                             cond.bytes_per_peer, st);
            } else {
                gpu_probe::launch_kernel(
                    p2p_remote_copy_u4_kernel, dim3(grid), dim3(256), 0, st,
                    static_cast<uint4*>(ws.dst_buf[d][slot]),
                    static_cast<const uint4*>(ws.src_buf[g][slot]),
                    n_u4);
            }
            GPU_CHECK(mcEventRecord(ws.done_event[g][slot], st));
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[g], ws.done_event[g][slot], 0));
        }
        GPU_CHECK(mcEventRecord(ws.aux_end[g], ws.join_stream[g]));
    }

    gpu_probe::set_device(ws.devs[0].runtime_device_id);
    for (int g = 0; g < n; ++g) {
        GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.aux_end[g], 0));
    }
    GPU_CHECK(mcEventRecord(ws.end_event[0], ws.join_stream[0]));
    GPU_CHECK(mcEventSynchronize(ws.end_event[0]));

    float ms = 0.0f;
    GPU_CHECK(mcEventElapsedTime(&ms, ws.gate_event[0], ws.end_event[0]));
    return static_cast<double>(ms) * 1000.0;
}

void verify_f2_striped_condition(FabricWorkspace& ws, F2StripedCondition& cond) {
    if (!cond.supported) return;
    const int n = ws.n_gpus;
    const int k = n - 1;
    std::vector<std::vector<std::uint32_t>> salts(
        static_cast<std::size_t>(n),
        std::vector<std::uint32_t>(static_cast<std::size_t>(k), 0U));

    for (int g = 0; g < n; ++g) {
        for (int slot = 0; slot < k; ++slot) {
            const int d = (g + slot + 1) % n;
            salts[g][slot] = ws.next_epoch_salt();
            ws.encode_src_buffer(g, slot, cond.bytes_per_peer, d, salts[g][slot]);
            ws.clear_dst_buffer(d, slot, cond.bytes_per_peer);
        }
    }
    ws.sync_all();

    (void)execute_f2_striped_single_rep(ws, cond);

    const char* tag = cond.use_cu ? "f2_striped_tx_rx_cu" : "f2_striped_tx_rx_dma";
    for (int g = 0; g < n; ++g) {
        for (int slot = 0; slot < k; ++slot) {
            const int d = (g + slot + 1) % n;
            ws.verify_dst_buffer(g, d, slot, cond.bytes_per_peer, salts[g][slot], tag);
        }
    }
    cond.payload_verified = true;
}

std::vector<int> build_peer_order_for_root(const FabricWorkspace& ws, int root) {
    std::vector<int> same_numa;
    std::vector<int> cross_numa;
    const int r_numa = ws.devs[root].numa_node;
    for (int step = 1; step < ws.n_gpus; ++step) {
        const int p = (root + step) % ws.n_gpus;
        if (r_numa >= 0 && ws.devs[p].numa_node == r_numa) {
            same_numa.push_back(p);
        } else if (r_numa >= 0 && ws.devs[p].numa_node >= 0 && ws.devs[p].numa_node != r_numa) {
            cross_numa.push_back(p);
        } else {
            same_numa.push_back(p);
        }
    }
    same_numa.insert(same_numa.end(), cross_numa.begin(), cross_numa.end());
    return same_numa;
}

std::vector<int> select_representative_roots(
    const FabricWorkspace& ws,
    const std::map<std::string, std::string>& extra_args) {
    auto it = extra_args.find("roots");
    if (it != extra_args.end() && !it->second.empty()) {
        std::vector<int> parsed;
        for (const auto& tok : split_csv(it->second)) {
            int r = std::stoi(tok);
            if (r < 0 || r >= ws.n_gpus) {
                throw std::invalid_argument("--roots index out of range [0, N-1]");
            }
            if (std::find(parsed.begin(), parsed.end(), r) == parsed.end()) {
                parsed.push_back(r);
            }
        }
        if (!parsed.empty()) return parsed;
    }

    std::vector<int> roots;
    std::set<int> seen_numa;
    for (int g = 0; g < ws.n_gpus; ++g) {
        const int node = ws.devs[g].numa_node;
        if (node >= 0 && seen_numa.find(node) == seen_numa.end()) {
            seen_numa.insert(node);
            roots.push_back(g);
        }
    }
    if (roots.empty()) {
        roots.push_back(0);
    }
    if (roots.size() == 1 && ws.n_gpus >= 4) {
        int second = ws.n_gpus / 2;
        if (second != roots[0]) {
            roots.push_back(second);
        }
    }
    return roots;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        gpu_probe::ProbeCliOptions opts = gpu_probe::parse_cli(argc, argv);

        const int visible_count = gpu_probe::get_device_count();
        if (visible_count < 2) {
            std::fprintf(stderr,
                         "ERROR: p50_fabric requires at least 2 visible GPUs, got %d.\n",
                         visible_count);
            return 1;
        }

        std::vector<int> selected_runtime_devs;
        auto dev_it = opts.extra_args.find("devices");
        if (dev_it != opts.extra_args.end() && !dev_it->second.empty()) {
            for (const auto& tok : split_csv(dev_it->second)) {
                int d = std::stoi(tok);
                if (d < 0 || d >= visible_count) {
                    throw std::invalid_argument("--devices entry out of range of visible GPUs");
                }
                if (std::find(selected_runtime_devs.begin(), selected_runtime_devs.end(), d) ==
                    selected_runtime_devs.end()) {
                    selected_runtime_devs.push_back(d);
                }
            }
        } else {
            selected_runtime_devs.resize(static_cast<std::size_t>(visible_count));
            std::iota(selected_runtime_devs.begin(), selected_runtime_devs.end(), 0);
        }

        if (selected_runtime_devs.size() < 2) {
            std::fprintf(stderr, "ERROR: p50_fabric requires >= 2 active GPUs, got %zu.\n",
                         selected_runtime_devs.size());
            return 1;
        }

        std::vector<std::string> custom_ep_ids;
        auto ep_it = opts.extra_args.find("endpoint-ids");
        if (ep_it != opts.extra_args.end() && !ep_it->second.empty()) {
            custom_ep_ids = split_csv(ep_it->second);
            if (custom_ep_ids.size() != selected_runtime_devs.size()) {
                throw std::invalid_argument("--endpoint-ids count must match active GPU count");
            }
        }

        std::vector<std::size_t> f1_sizes = {
            4ULL * kKiB,
            64ULL * kKiB,
            1ULL * kMiB,
            16ULL * kMiB,
            64ULL * kMiB,
        };
        auto sz_it = opts.extra_args.find("f1-sizes");
        if (sz_it != opts.extra_args.end() && !sz_it->second.empty()) {
            f1_sizes.clear();
            for (const auto& tok : split_csv(sz_it->second)) {
                std::size_t b = static_cast<std::size_t>(std::stoull(tok));
                if (b < 16ULL || b > kSlot0CapBytes || (b % 16ULL) != 0ULL) {
                    throw std::invalid_argument(
                        "--f1-sizes entries must be multiples of 16 in [16, 67108864]");
                }
                f1_sizes.push_back(b);
            }
            std::sort(f1_sizes.begin(), f1_sizes.end());
        }

        // =====================================================================
        // F0: Topology Discovery & Directed Peer Accessibility
        // =====================================================================
        const int n_gpus = static_cast<int>(selected_runtime_devs.size());
        std::vector<ActiveDeviceInfo> active_devs(static_cast<std::size_t>(n_gpus));
        std::map<int, std::vector<int>> numa_groups;
        bool numa_exposed = false;

        for (int rank = 0; rank < n_gpus; ++rank) {
            const int rdev = selected_runtime_devs[rank];
            gpu_probe::set_device(rdev);
            mcDeviceProp_t raw_prop{};
            GPU_CHECK(mcGetDeviceProperties(&raw_prop, rdev));

            ActiveDeviceInfo info;
            info.rank = rank;
            info.runtime_device_id = rdev;
            info.endpoint_id = custom_ep_ids.empty()
                                   ? ("gpu" + std::to_string(rank))
                                   : custom_ep_ids[rank];
            info.props = gpu_probe::get_device_properties(rdev);
            info.pci_domain = raw_prop.pciDomainID;
            info.pci_bus = raw_prop.pciBusID;
            info.pci_device = raw_prop.pciDeviceID;
            info.pci_bdf = format_pci_bdf(info.pci_domain, info.pci_bus, info.pci_device);
            info.numa_node = read_sysfs_numa_node(info.pci_bdf);
            info.local_cpulist = read_sysfs_local_cpulist(info.pci_bdf);
            if (info.numa_node >= 0) {
                numa_exposed = true;
                numa_groups[info.numa_node].push_back(rank);
            }
            active_devs[rank] = info;
        }

        // Query runtime kernel attributes & occupancy on active device 0
        gpu_probe::set_device(active_devs[0].runtime_device_id);
        std::vector<KernelIntrospectionEntry> kernel_entries = {
            {"p2p_remote_copy_u4_kernel",
             256,
             gpu_probe::get_kernel_attributes(p2p_remote_copy_u4_kernel),
             gpu_probe::occupancy_max_active_blocks(p2p_remote_copy_u4_kernel, 256, 0)},
            {"encode_rank_payload_kernel",
             256,
             gpu_probe::get_kernel_attributes(encode_rank_payload_kernel),
             gpu_probe::occupancy_max_active_blocks(encode_rank_payload_kernel, 256, 0)},
            {"verify_rank_payload_kernel",
             256,
             gpu_probe::get_kernel_attributes(verify_rank_payload_kernel),
             gpu_probe::occupancy_max_active_blocks(verify_rank_payload_kernel, 256, 0)},
            {"gate_hold_kernel",
             64,
             gpu_probe::get_kernel_attributes(gate_hold_kernel),
             gpu_probe::occupancy_max_active_blocks(gate_hold_kernel, 64, 0)},
        };

        FabricWorkspace ws;
        ws.can_access.assign(static_cast<std::size_t>(n_gpus),
                             std::vector<int>(static_cast<std::size_t>(n_gpus), 0));
        ws.p2p_enabled.assign(static_cast<std::size_t>(n_gpus),
                              std::vector<int>(static_cast<std::size_t>(n_gpus), 0));

        int supported_directed_pairs = 0;
        for (int i = 0; i < n_gpus; ++i) {
            const int dev_i = active_devs[i].runtime_device_id;
            gpu_probe::set_device(dev_i);
            for (int j = 0; j < n_gpus; ++j) {
                if (i == j) continue;
                const int dev_j = active_devs[j].runtime_device_id;
                bool can = gpu_probe::p2p_can_access(dev_i, dev_j);
                ws.can_access[i][j] = can ? 1 : 0;
                if (can) {
                    mcError_t err = mcDeviceEnablePeerAccess(dev_j, 0);
                    if (err == mcErrorPeerAccessAlreadyEnabled) {
                        (void)mcGetLastError();
                        ws.p2p_enabled[i][j] = 1;
                        supported_directed_pairs += 1;
                    } else if (err == mcSuccess) {
                        ws.p2p_enabled[i][j] = 1;
                        supported_directed_pairs += 1;
                    }
                }
            }
        }

        ws.allocate(active_devs);

        // Brief DVFS warmup across all active GPUs so clocks are stabilized prior to timing
        for (int g = 0; g < n_gpus; ++g) {
            gpu_probe::set_device(ws.devs[g].runtime_device_id);
            gpu_probe::Stream warm_stream(true);
            (void)gpu_probe::run_dvfs_thermal_burn(ws.devs[g].props, warm_stream, 20.0, 2048);
        }
        ws.sync_all();

        const int num_blocks = std::max(1, opts.blocks);
        const int reps_per_block = std::max(1, (opts.reps + num_blocks - 1) / num_blocks);
        const int warmup_first_block = std::max(1, opts.warmup);

        // =====================================================================
        // F1: All Directed Pairs (i != j) — Unidirectional & Bidirectional P2P
        // =====================================================================
        std::vector<F1Condition> f1_conds;
        const F1Mode all_f1_modes[4] = {
            F1Mode::UniDma,
            F1Mode::UniCu,
            F1Mode::BiDma,
            F1Mode::BiCu,
        };

        for (F1Mode mode : all_f1_modes) {
            for (int i = 0; i < n_gpus; ++i) {
                for (int j = 0; j < n_gpus; ++j) {
                    if (i == j) continue;
                    bool sup = true;
                    std::string reason;
                    if (mode == F1Mode::UniCu && ws.p2p_enabled[i][j] == 0) {
                        sup = false;
                        reason = "Direct P2P peer mapping unavailable for CU remote store";
                    } else if (mode == F1Mode::BiCu &&
                               (ws.p2p_enabled[i][j] == 0 || ws.p2p_enabled[j][i] == 0)) {
                        sup = false;
                        reason = "Symmetric direct P2P peer mapping unavailable for bidirectional CU remote store";
                    }
                    for (std::size_t sz : f1_sizes) {
                        F1Condition c;
                        c.mode = mode;
                        c.src = i;
                        c.dst = j;
                        c.bytes = sz;
                        c.supported = sup;
                        c.unsupported_reason = reason;
                        f1_conds.push_back(std::move(c));
                    }
                }
            }
        }

        // 1. Payload verification pass on EVERY supported F1 condition (initializes buffers cleanly)
        for (auto& cond : f1_conds) {
            verify_f1_condition(ws, cond);
        }
        ws.sync_all();

        // 2. Randomized complete block schedule across all F1 conditions
        const std::uint32_t f1_sched_seed =
            static_cast<std::uint32_t>(opts.seed ^ (opts.seed >> 32) ^ 0xF10050U);
        auto f1_schedule = gpu_probe::generate_randomized_trial_order(
            f1_conds.size(), num_blocks, f1_sched_seed);

        for (const auto& step : f1_schedule) {
            auto& cond = f1_conds[step.condition_index];
            if (!cond.supported) continue;

            const int w_reps = (step.block_index == 0) ? warmup_first_block : 1;
            for (int w = 0; w < w_reps; ++w) {
                (void)execute_f1_single_rep(ws, cond);
            }

            std::vector<double> block_samples;
            block_samples.reserve(static_cast<std::size_t>(reps_per_block));
            for (int r = 0; r < reps_per_block; ++r) {
                double dt_us = execute_f1_single_rep(ws, cond);
                block_samples.push_back(dt_us);
                cond.samples_us.push_back(dt_us);
            }
            cond.block_medians_us.push_back(
                gpu_probe::compute_sample_stats(block_samples).median);
        }
        ws.sync_all();

        // =====================================================================
        // F2: Multi-Peer Fan-Out, Fan-In & Simultaneous Striped TX + RX
        // =====================================================================
        const std::vector<int> rep_roots = select_representative_roots(ws, opts.extra_args);
        std::vector<F2FanCondition> f2_fan_conds;

        for (int root : rep_roots) {
            const std::vector<int> peer_order = build_peer_order_for_root(ws, root);
            for (F2Direction dir : {F2Direction::FanOut, F2Direction::FanIn}) {
                for (bool use_cu : {false, true}) {
                    for (int sizing_idx = 0; sizing_idx < 2; ++sizing_idx) {
                        const std::string sizing_mode =
                            (sizing_idx == 0) ? "fixed_aggregate_64mib" : "fixed_per_peer_16mib";
                        for (int k = 1; k <= n_gpus - 1; ++k) {
                            std::vector<int> peers(peer_order.begin(), peer_order.begin() + k);
                            std::size_t bpp =
                                (sizing_idx == 0)
                                    ? (((64ULL * kMiB) / static_cast<std::size_t>(k)) & ~4095ULL)
                                    : (16ULL * kMiB);
                            bpp = std::max<std::size_t>(4096ULL, bpp);

                            bool sup = true;
                            std::string reason;
                            if (use_cu) {
                                for (int p : peers) {
                                    const int s = (dir == F2Direction::FanOut) ? root : p;
                                    const int d = (dir == F2Direction::FanOut) ? p : root;
                                    if (ws.p2p_enabled[s][d] == 0) {
                                        sup = false;
                                        reason = "Direct P2P peer mapping unavailable on >=1 fan peer";
                                        break;
                                    }
                                }
                            }

                            F2FanCondition fc;
                            fc.direction = dir;
                            fc.use_cu = use_cu;
                            fc.sizing_mode = sizing_mode;
                            fc.root = root;
                            fc.peers = std::move(peers);
                            fc.bytes_per_peer = bpp;
                            fc.total_bytes = bpp * static_cast<std::size_t>(k);
                            fc.supported = sup;
                            fc.unsupported_reason = reason;
                            f2_fan_conds.push_back(std::move(fc));
                        }
                    }
                }
            }
        }

        for (auto& fc : f2_fan_conds) {
            verify_f2_fan_condition(ws, fc);
        }
        ws.sync_all();

        const std::uint32_t f2_fan_seed =
            static_cast<std::uint32_t>(opts.seed ^ (opts.seed >> 32) ^ 0xF200FAU);
        auto f2_fan_schedule = gpu_probe::generate_randomized_trial_order(
            f2_fan_conds.size(), num_blocks, f2_fan_seed);

        for (const auto& step : f2_fan_schedule) {
            auto& fc = f2_fan_conds[step.condition_index];
            if (!fc.supported) continue;

            const int w_reps = (step.block_index == 0) ? warmup_first_block : 1;
            for (int w = 0; w < w_reps; ++w) {
                (void)execute_f2_fan_single_rep(ws, fc);
            }

            std::vector<double> block_samples;
            block_samples.reserve(static_cast<std::size_t>(reps_per_block));
            for (int r = 0; r < reps_per_block; ++r) {
                double dt_us = execute_f2_fan_single_rep(ws, fc);
                block_samples.push_back(dt_us);
                fc.samples_us.push_back(dt_us);
            }
            fc.block_medians_us.push_back(
                gpu_probe::compute_sample_stats(block_samples).median);
        }
        ws.sync_all();

        // F2 Simultaneous Striped Bidirectional TX + RX across all N GPUs
        bool all_mesh_p2p = (supported_directed_pairs == n_gpus * (n_gpus - 1));
        const int k_all = n_gpus - 1;
        const std::vector<std::pair<std::string, std::size_t>> striped_specs = {
            {"per_gpu_1mib", 1ULL * kMiB},
            {"per_gpu_16mib", 16ULL * kMiB},
            {"per_gpu_64mib", 64ULL * kMiB},
            {"fixed_16mib_per_peer", 16ULL * kMiB * static_cast<std::size_t>(k_all)},
        };

        std::vector<F2StripedCondition> f2_striped_conds;
        for (bool use_cu : {false, true}) {
            for (const auto& sp : striped_specs) {
                std::size_t bpp =
                    (sp.first == "fixed_16mib_per_peer")
                        ? (16ULL * kMiB)
                        : std::max<std::size_t>(
                              4096ULL,
                              (sp.second / static_cast<std::size_t>(k_all)) & ~255ULL);
                F2StripedCondition sc;
                sc.use_cu = use_cu;
                sc.label = sp.first;
                sc.target_per_gpu_bytes = sp.second;
                sc.bytes_per_peer = bpp;
                sc.per_gpu_tx_bytes = bpp * static_cast<std::size_t>(k_all);
                sc.cluster_total_tx_bytes =
                    sc.per_gpu_tx_bytes * static_cast<std::size_t>(n_gpus);
                if (use_cu && !all_mesh_p2p) {
                    sc.supported = false;
                    sc.unsupported_reason =
                        "Full mesh direct P2P required for all-GPU CU-driven striped TX+RX";
                }
                f2_striped_conds.push_back(std::move(sc));
            }
        }

        for (auto& sc : f2_striped_conds) {
            verify_f2_striped_condition(ws, sc);
        }
        ws.sync_all();

        const std::uint32_t f2_striped_seed =
            static_cast<std::uint32_t>(opts.seed ^ (opts.seed >> 32) ^ 0xF257A1U);
        auto f2_striped_schedule = gpu_probe::generate_randomized_trial_order(
            f2_striped_conds.size(), num_blocks, f2_striped_seed);

        for (const auto& step : f2_striped_schedule) {
            auto& sc = f2_striped_conds[step.condition_index];
            if (!sc.supported) continue;

            const int w_reps = (step.block_index == 0) ? warmup_first_block : 1;
            for (int w = 0; w < w_reps; ++w) {
                (void)execute_f2_striped_single_rep(ws, sc);
            }

            std::vector<double> block_samples;
            block_samples.reserve(static_cast<std::size_t>(reps_per_block));
            for (int r = 0; r < reps_per_block; ++r) {
                double dt_us = execute_f2_striped_single_rep(ws, sc);
                block_samples.push_back(dt_us);
                sc.samples_us.push_back(dt_us);
            }
            sc.block_medians_us.push_back(
                gpu_probe::compute_sample_stats(block_samples).median);
        }
        ws.sync_all();

        // =====================================================================
        // Serialize RFC 8259 Finite JSON Report
        // =====================================================================
        gpu_probe::JsonWriter jw;
        jw.begin_object();
        jw.field("probe_id", "p50_fabric");
        jw.field("gate_id", "G9");
        jw.field("schema_version", "1.0");
        jw.field("ngpu", n_gpus);
        jw.field("randomized_blocks", num_blocks);
        jw.field("reps_per_block", reps_per_block);
        jw.field("total_timed_reps_per_condition", num_blocks * reps_per_block);
        jw.field("warmup_reps", warmup_first_block);
        jw.field("seed", static_cast<unsigned long long>(opts.seed));

        // Kernel runtime introspection attributes
        jw.key("kernel_runtime_attributes");
        jw.begin_object();
        for (const auto& ke : kernel_entries) {
            jw.key(ke.name);
            jw.begin_object();
            jw.field("block_threads", ke.block_threads);
            jw.field("num_regs", ke.attrs.num_regs);
            jw.field("shared_bytes", ke.attrs.shared_bytes);
            jw.field("local_bytes", ke.attrs.local_bytes);
            jw.field("max_threads_per_block", ke.attrs.max_threads_per_block);
            jw.field("occupancy_max_active_blocks_per_cu", ke.max_active_blocks_per_cu);
            jw.end_object();
        }
        jw.end_object();

        // F0 Topology
        jw.key("f0_topology");
        jw.begin_object();
        jw.field("ngpu", n_gpus);
        jw.field("total_directed_pairs", n_gpus * (n_gpus - 1));
        jw.field("supported_directed_pairs", supported_directed_pairs);
        jw.field("full_mesh_p2p", all_mesh_p2p);
        jw.field("numa_exposed", numa_exposed);
        jw.field("is_multi_numa", numa_groups.size() > 1);

        jw.key("devices");
        jw.begin_array();
        for (const auto& d : ws.devs) {
            jw.begin_object();
            jw.field("rank", d.rank);
            jw.field("runtime_device_id", d.runtime_device_id);
            jw.field("endpoint_id", d.endpoint_id);
            jw.field("name", d.props.name);
            jw.field("compute_unit_count", d.props.compute_unit_count);
            jw.field("wave_width", d.props.wave_width);
            jw.field("clock_rate_khz", d.props.clock_rate_khz);
            jw.field("device_memory_bytes", d.props.device_memory_bytes);
            jw.field("l2_cache_bytes", d.props.l2_cache_bytes);
            jw.field("async_engine_count", d.props.async_engine_count);
            jw.field("pci_domain", d.pci_domain);
            jw.field("pci_bus", d.pci_bus);
            jw.field("pci_device", d.pci_device);
            jw.field("pci_bdf", d.pci_bdf);
            jw.field("numa_node", d.numa_node);
            jw.field("local_cpulist", d.local_cpulist);
            jw.end_object();
        }
        jw.end_array();

        jw.key("numa_groups");
        jw.begin_object();
        for (const auto& kv : numa_groups) {
            jw.key("numa_" + std::to_string(kv.first));
            jw.begin_array();
            for (int r : kv.second) jw.value(r);
            jw.end_array();
        }
        jw.end_object();

        jw.key("representative_roots");
        jw.begin_array();
        for (int r : rep_roots) jw.value(r);
        jw.end_array();

        jw.key("p2p_can_access");
        jw.begin_array();
        for (int i = 0; i < n_gpus; ++i) {
            jw.begin_array();
            for (int j = 0; j < n_gpus; ++j) jw.value(ws.can_access[i][j]);
            jw.end_array();
        }
        jw.end_array();

        jw.key("p2p_enabled");
        jw.begin_array();
        for (int i = 0; i < n_gpus; ++i) {
            jw.begin_array();
            for (int j = 0; j < n_gpus; ++j) jw.value(ws.p2p_enabled[i][j]);
            jw.end_array();
        }
        jw.end_array();
        jw.end_object();  // f0_topology

        // F1 All Directed Pairs
        jw.key("f1_directed_pairs");
        jw.begin_object();
        jw.key("message_sizes_bytes");
        jw.begin_array();
        for (std::size_t sz : f1_sizes) jw.value(sz);
        jw.end_array();

        // Index F1 conditions by (mode, src, dst)
        std::map<std::tuple<int, int, int>, std::vector<const F1Condition*>> f1_grouped;
        for (const auto& c : f1_conds) {
            f1_grouped[std::make_tuple(static_cast<int>(c.mode), c.src, c.dst)].push_back(&c);
        }

        for (F1Mode mode : all_f1_modes) {
            jw.key(f1_mode_name(mode));
            jw.begin_array();
            for (int i = 0; i < n_gpus; ++i) {
                for (int j = 0; j < n_gpus; ++j) {
                    if (i == j) continue;
                    const auto& vec =
                        f1_grouped[std::make_tuple(static_cast<int>(mode), i, j)];
                    if (vec.empty()) continue;
                    const bool sup = vec.front()->supported;
                    const bool bidir = is_bidirectional_mode(mode);

                    jw.begin_object();
                    jw.field("mode", f1_mode_name(mode));
                    jw.field("mechanism", is_cu_mode(mode) ? "cu_remote_store" : "dma_peer_async");
                    jw.field("directionality", bidir ? "bidirectional" : "unidirectional");
                    jw.field("src", i);
                    jw.field("dst", j);
                    jw.field("src_endpoint", ws.devs[i].endpoint_id);
                    jw.field("dst_endpoint", ws.devs[j].endpoint_id);
                    jw.field("same_numa",
                             (ws.devs[i].numa_node >= 0 &&
                              ws.devs[i].numa_node == ws.devs[j].numa_node));
                    jw.field("supported", sup);
                    if (!sup) {
                        jw.field("reason", vec.front()->unsupported_reason);
                        jw.field("alpha_us", nullptr);
                        jw.field("t_min_size_us", nullptr);
                        jw.field("sustained_gbps", nullptr);
                        jw.field("peak_gbps", nullptr);
                        if (bidir) {
                            jw.field("duplex_sustained_gbps", nullptr);
                        }
                        jw.key("size_sweep");
                        jw.begin_array();
                        jw.end_array();
                    } else {
                        double t_min_us = 0.0;
                        std::size_t min_bytes = vec.front()->bytes;
                        double sustained_gbps = 0.0;
                        double duplex_sustained_gbps = 0.0;
                        double peak_gbps = 0.0;

                        for (std::size_t idx = 0; idx < vec.size(); ++idx) {
                            const auto* item = vec[idx];
                            auto st = gpu_probe::compute_sample_stats(item->samples_us);
                            double gbps = static_cast<double>(item->bytes) / (st.median * 1e3);
                            if (idx == 0) {
                                t_min_us = st.median;
                                min_bytes = item->bytes;
                            }
                            if (idx + 1 == vec.size()) {
                                sustained_gbps = gbps;
                                duplex_sustained_gbps = 2.0 * gbps;
                            }
                            if (gbps > peak_gbps) peak_gbps = gbps;
                        }

                        double wire_min_us =
                            (sustained_gbps > 0.0)
                                ? (static_cast<double>(min_bytes) / (sustained_gbps * 1e3))
                                : 0.0;
                        double alpha_us = std::max(0.0, t_min_us - wire_min_us);

                        jw.field("alpha_us", alpha_us);
                        jw.field("t_min_size_us", t_min_us);
                        jw.field("sustained_gbps", sustained_gbps);
                        jw.field("peak_gbps", peak_gbps);
                        if (bidir) {
                            jw.field("duplex_sustained_gbps", duplex_sustained_gbps);
                        }

                        jw.key("size_sweep");
                        jw.begin_array();
                        for (const auto* item : vec) {
                            auto st = gpu_probe::compute_sample_stats(item->samples_us);
                            double gbps = static_cast<double>(item->bytes) / (st.median * 1e3);
                            jw.begin_object();
                            jw.field("bytes", item->bytes);
                            jw.field("median_us", st.median);
                            jw.field("iqr_us", st.iqr);
                            jw.field("gbps", gbps);
                            if (bidir) {
                                jw.field("duplex_gbps", 2.0 * gbps);
                            }
                            jw.field("payload_verified", item->payload_verified);
                            jw.field("block_medians_us", item->block_medians_us);
                            jw.field("samples_us", item->samples_us);
                            jw.key("stats_us");
                            gpu_probe::write_sample_stats_json(jw, st);
                            jw.end_object();
                        }
                        jw.end_array();
                    }
                    jw.end_object();
                }
            }
            jw.end_array();
        }
        jw.end_object();  // f1_directed_pairs

        // F2 Multi-Peer Fan-Out, Fan-In & Striped TX+RX
        jw.key("f2_multi_peer");
        jw.begin_object();

        jw.key("fanout_fanin");
        jw.begin_array();
        for (const auto& fc : f2_fan_conds) {
            const int k = static_cast<int>(fc.peers.size());
            jw.begin_object();
            jw.field("direction", (fc.direction == F2Direction::FanOut) ? "fanout" : "fanin");
            jw.field("mechanism", fc.use_cu ? "cu_remote_store" : "dma_peer_async");
            jw.field("sizing_mode", fc.sizing_mode);
            jw.field("root", fc.root);
            jw.field("root_endpoint", ws.devs[fc.root].endpoint_id);
            jw.key("peers");
            jw.begin_array();
            for (int p : fc.peers) jw.value(p);
            jw.end_array();
            jw.field("k", k);
            jw.field("bytes_per_peer", fc.bytes_per_peer);
            jw.field("total_bytes", fc.total_bytes);
            jw.field("supported", fc.supported);
            if (!fc.supported) {
                jw.field("reason", fc.unsupported_reason);
                jw.field("median_us", nullptr);
                jw.field("iqr_us", nullptr);
                jw.field("aggregate_gbps", nullptr);
                jw.field("per_peer_gbps", nullptr);
                jw.field("payload_verified", false);
            } else {
                auto st = gpu_probe::compute_sample_stats(fc.samples_us);
                double agg_gbps = static_cast<double>(fc.total_bytes) / (st.median * 1e3);
                double per_peer_gbps = agg_gbps / static_cast<double>(k);
                jw.field("median_us", st.median);
                jw.field("iqr_us", st.iqr);
                jw.field("aggregate_gbps", agg_gbps);
                jw.field("per_peer_gbps", per_peer_gbps);
                jw.field("payload_verified", fc.payload_verified);
                jw.field("block_medians_us", fc.block_medians_us);
                jw.field("samples_us", fc.samples_us);
                jw.key("stats_us");
                gpu_probe::write_sample_stats_json(jw, st);
            }
            jw.end_object();
        }
        jw.end_array();

        jw.key("striped_bidirectional_tx_rx");
        jw.begin_array();
        for (const auto& sc : f2_striped_conds) {
            jw.begin_object();
            jw.field("label", sc.label);
            jw.field("mechanism", sc.use_cu ? "cu_remote_store" : "dma_peer_async");
            jw.field("ngpu", n_gpus);
            jw.field("peers_per_gpu", n_gpus - 1);
            jw.field("target_per_gpu_bytes", sc.target_per_gpu_bytes);
            jw.field("bytes_per_peer", sc.bytes_per_peer);
            jw.field("per_gpu_tx_bytes", sc.per_gpu_tx_bytes);
            jw.field("per_gpu_tx_plus_rx_bytes", 2ULL * sc.per_gpu_tx_bytes);
            jw.field("cluster_total_tx_bytes", sc.cluster_total_tx_bytes);
            jw.field("supported", sc.supported);
            if (!sc.supported) {
                jw.field("reason", sc.unsupported_reason);
                jw.field("median_us", nullptr);
                jw.field("iqr_us", nullptr);
                jw.field("per_gpu_egress_gbps", nullptr);
                jw.field("per_gpu_duplex_tx_rx_gbps", nullptr);
                jw.field("cluster_aggregate_tx_gbps", nullptr);
                jw.field("per_link_gbps", nullptr);
                jw.field("payload_verified", false);
            } else {
                auto st = gpu_probe::compute_sample_stats(sc.samples_us);
                double egress_gbps = static_cast<double>(sc.per_gpu_tx_bytes) / (st.median * 1e3);
                double duplex_gbps = 2.0 * egress_gbps;
                double cluster_tx_gbps =
                    static_cast<double>(sc.cluster_total_tx_bytes) / (st.median * 1e3);
                double per_link_gbps =
                    static_cast<double>(sc.bytes_per_peer) / (st.median * 1e3);
                jw.field("median_us", st.median);
                jw.field("iqr_us", st.iqr);
                jw.field("per_gpu_egress_gbps", egress_gbps);
                jw.field("per_gpu_duplex_tx_rx_gbps", duplex_gbps);
                jw.field("cluster_aggregate_tx_gbps", cluster_tx_gbps);
                jw.field("per_link_gbps", per_link_gbps);
                jw.field("payload_verified", sc.payload_verified);
                jw.field("block_medians_us", sc.block_medians_us);
                jw.field("samples_us", sc.samples_us);
                jw.key("stats_us");
                gpu_probe::write_sample_stats_json(jw, st);
            }
            jw.end_object();
        }
        jw.end_array();

        jw.end_object();  // f2_multi_peer

        // Encoded (src_rank, dst_rank, word_idx) Payload Verification Audit
        jw.key("payload_verification");
        jw.begin_object();
        jw.field("encoding_scheme", "src_rank_dst_rank_word_idx_splitmix64_u32");
        jw.field("all_passed", ws.failed_checks == 0 && ws.checks_run > 0);
        jw.field("checks_run", ws.checks_run);
        jw.field("passed_checks", ws.passed_checks);
        jw.field("failed_checks", ws.failed_checks);
        jw.field("total_words_verified", ws.total_words_verified);
        jw.field("total_bytes_verified", ws.total_bytes_verified);
        jw.field("mismatch_words", ws.total_mismatch_words);
        jw.end_object();

        jw.end_object();  // root

        const bool ok = (ws.failed_checks == 0 && ws.checks_run > 0);
        ws.destroy();
        gpu_probe::emit_json_output(opts, jw.str());
        return ok ? 0 : 2;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL [p50_fabric]: %s\n", ex.what());
        return 1;
    }
}
