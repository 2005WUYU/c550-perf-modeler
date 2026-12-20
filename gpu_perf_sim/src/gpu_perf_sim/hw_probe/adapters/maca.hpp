#pragma once
// Thin MetaX MACA runtime & subgroup adapter for gpu_perf_sim/hw_probe (<= 250 lines).
// Isolates <mc_runtime.h> behind the portable gpu_probe:: interface.

#include <mc_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

#define GPU_CHECK(expr)                                                                     \
    do {                                                                                    \
        mcError_t gpu_rc__ = (expr);                                                        \
        if (gpu_rc__ != mcSuccess) {                                                        \
            std::fprintf(stderr, "GPU runtime error at %s:%d (%s): %s (%d)\n", __FILE__,    \
                         __LINE__, #expr, mcGetErrorString(gpu_rc__),                       \
                         static_cast<int>(gpu_rc__));                                       \
            std::exit(2);                                                                   \
        }                                                                                   \
    } while (0)

namespace gpu_probe {

struct DeviceProperties {
    int device_id = 0, compute_unit_count = 0, wave_width = 0;
    int max_threads_per_block = 0, max_threads_per_cu = 0;
    int regs_per_block = 0, regs_per_cu = 0, l2_cache_bytes = 0;
    int clock_rate_khz = 0, memory_clock_rate_khz = 0, memory_bus_width_bits = 0;
    int major = 0, minor = 0, async_engine_count = 0;
    std::size_t shared_mem_per_block = 0, shared_mem_per_cu = 0, device_memory_bytes = 0;
    std::string name;
};

struct KernelAttributes {
    int num_regs = 0;
    std::size_t shared_bytes = 0, local_bytes = 0;
    int max_threads_per_block = 0;
};

enum class MemcpyKind { HostToDevice, DeviceToHost, DeviceToDevice };

inline int get_device_count() {
    int count = 0;
    GPU_CHECK(mcGetDeviceCount(&count));
    return count;
}

inline void set_device(int device_id) { GPU_CHECK(mcSetDevice(device_id)); }

inline void device_synchronize() { GPU_CHECK(mcDeviceSynchronize()); }

inline DeviceProperties get_device_properties(int device_id = 0) {
    mcDeviceProp_t p{};
    GPU_CHECK(mcGetDeviceProperties(&p, device_id));
    DeviceProperties out;
    out.device_id = device_id;
    out.name = p.name;
    out.compute_unit_count = p.multiProcessorCount;
    out.wave_width = (p.waveSize > 0) ? p.waveSize : p.warpSize;
    out.max_threads_per_block = p.maxThreadsPerBlock;
    out.max_threads_per_cu = p.maxThreadsPerMultiProcessor;
    out.regs_per_block = p.regsPerBlock;
    out.regs_per_cu = p.regsPerMultiprocessor;
    out.shared_mem_per_block = p.sharedMemPerBlock;
    out.shared_mem_per_cu = p.sharedMemPerMultiprocessor;
    out.device_memory_bytes = p.totalGlobalMem;
    out.l2_cache_bytes = p.l2CacheSize;
    out.clock_rate_khz = p.clockRate;
    out.memory_clock_rate_khz = p.memoryClockRate;
    out.memory_bus_width_bits = p.memoryBusWidth;
    out.major = p.major;
    out.minor = p.minor;
    out.async_engine_count = p.asyncEngineCount;
    return out;
}

class Stream {
public:
    explicit Stream(bool non_blocking = false) {
        GPU_CHECK(mcStreamCreateWithFlags(
            &stream_, non_blocking ? mcStreamNonBlocking : mcStreamDefault));
    }
    ~Stream() { if (stream_ != nullptr) (void)mcStreamDestroy(stream_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    Stream(Stream&& other) noexcept : stream_(std::exchange(other.stream_, nullptr)) {}
    Stream& operator=(Stream&& other) noexcept {
        if (this != &other) {
            if (stream_ != nullptr) (void)mcStreamDestroy(stream_);
            stream_ = std::exchange(other.stream_, nullptr);
        }
        return *this;
    }
    void synchronize() const { GPU_CHECK(mcStreamSynchronize(stream_)); }
    mcStream_t raw() const noexcept { return stream_; }

private:
    mcStream_t stream_ = nullptr;
};

class Event {
public:
    explicit Event(bool enable_timing = true) {
        GPU_CHECK(mcEventCreateWithFlags(
            &ev_, enable_timing ? mcEventDefault : mcEventDisableTiming));
    }
    ~Event() { if (ev_ != nullptr) (void)mcEventDestroy(ev_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    Event(Event&& other) noexcept : ev_(std::exchange(other.ev_, nullptr)) {}
    Event& operator=(Event&& other) noexcept {
        if (this != &other) {
            if (ev_ != nullptr) (void)mcEventDestroy(ev_);
            ev_ = std::exchange(other.ev_, nullptr);
        }
        return *this;
    }
    void record(mcStream_t stream = nullptr) const { GPU_CHECK(mcEventRecord(ev_, stream)); }
    void record(const Stream& stream) const { record(stream.raw()); }
    void synchronize() const { GPU_CHECK(mcEventSynchronize(ev_)); }
    mcEvent_t raw() const noexcept { return ev_; }

    static double elapsed_us(const Event& start, const Event& stop) {
        float ms = 0.0f;
        GPU_CHECK(mcEventElapsedTime(&ms, start.raw(), stop.raw()));
        return static_cast<double>(ms) * 1000.0;
    }

private:
    mcEvent_t ev_ = nullptr;
};

inline mcMemcpyKind to_native_memcpy_kind(MemcpyKind kind) noexcept {
    switch (kind) {
        case MemcpyKind::HostToDevice: return mcMemcpyHostToDevice;
        case MemcpyKind::DeviceToHost: return mcMemcpyDeviceToHost;
        case MemcpyKind::DeviceToDevice: return mcMemcpyDeviceToDevice;
    }
    return mcMemcpyDefault;
}

inline void* malloc(std::size_t bytes) {
    void* ptr = nullptr;
    GPU_CHECK(mcMalloc(&ptr, bytes));
    return ptr;
}

template <typename T>
inline T* malloc_typed(std::size_t count) {
    return static_cast<T*>(malloc(count * sizeof(T)));
}

inline void free(void* ptr) {
    if (ptr != nullptr) {
        GPU_CHECK(mcFree(ptr));
    }
}

inline void memcpy(void* dst, const void* src, std::size_t bytes, MemcpyKind kind) {
    GPU_CHECK(mcMemcpy(dst, src, bytes, to_native_memcpy_kind(kind)));
}

inline void memcpy_async(void* dst, const void* src, std::size_t bytes, MemcpyKind kind,
                         const Stream& stream) {
    GPU_CHECK(mcMemcpyAsync(dst, src, bytes, to_native_memcpy_kind(kind), stream.raw()));
}

inline void memset(void* dst, int value, std::size_t bytes) {
    GPU_CHECK(mcMemset(dst, value, bytes));
}

template <typename KernelFn>
inline KernelAttributes get_kernel_attributes(KernelFn fn) {
    mcFuncAttributes a{};
    GPU_CHECK(mcFuncGetAttributes(&a, reinterpret_cast<const void*>(fn)));
    return KernelAttributes{a.numRegs, a.sharedSizeBytes, a.localSizeBytes, a.maxThreadsPerBlock};
}

template <typename KernelFn>
inline int occupancy_max_active_blocks(KernelFn fn, int block_size,
                                       std::size_t dynamic_smem_bytes = 0) {
    int num_blocks = 0;
    GPU_CHECK(mcOccupancyMaxActiveBlocksPerMultiprocessor(&num_blocks, fn, block_size,
                                                          dynamic_smem_bytes));
    return num_blocks;
}

template <typename KernelFn, typename... Args>
inline void launch_kernel(KernelFn kernel, dim3 grid, dim3 block, std::size_t dynamic_smem_bytes,
                          mcStream_t stream, Args... args) {
    kernel<<<grid, block, dynamic_smem_bytes, stream>>>(args...);
    GPU_CHECK(mcGetLastError());
}

template <typename KernelFn, typename... Args>
inline void launch_kernel(KernelFn kernel, dim3 grid, dim3 block, std::size_t dynamic_smem_bytes,
                          const Stream& stream, Args... args) {
    launch_kernel(kernel, grid, block, dynamic_smem_bytes, stream.raw(), args...);
}

__host__ __device__ constexpr int warp_width() noexcept { return 64; }

__device__ __forceinline__ int lane_id() {
    return static_cast<int>(__builtin_mxc_mbcnt_hi(-1, __builtin_mxc_mbcnt_lo(-1, 0)));
}

__device__ __forceinline__ void sync_threads() { __syncthreads(); }

__device__ __forceinline__ float shfl_xor_f32(float val, int lane_mask, int width = 64) {
    return __shfl_xor_sync(static_cast<std::uint64_t>(-1), val, lane_mask, width);
}

__device__ __forceinline__ std::uint64_t device_clock64() {
    return static_cast<std::uint64_t>(clock64());
}

template <typename T>
__device__ __forceinline__ T atomic_add(T* addr, T val) {
    return atomicAdd(addr, val);
}

template <typename T>
__device__ __forceinline__ T atomic_max(T* addr, T val) {
    return atomicMax(addr, val);
}

inline bool p2p_can_access(int device_id, int peer_device_id) {
    int can_access = 0;
    GPU_CHECK(mcDeviceCanAccessPeer(&can_access, device_id, peer_device_id));
    return can_access != 0;
}

inline void memcpy_peer_async(void* dst, int dst_device, const void* src, int src_device,
                              std::size_t bytes, mcStream_t stream = nullptr) {
    GPU_CHECK(mcMemcpyPeerAsync(dst, dst_device, src, src_device, bytes, stream));
}

inline void memcpy_peer_async(void* dst, int dst_device, const void* src, int src_device,
                              std::size_t bytes, const Stream& stream) {
    memcpy_peer_async(dst, dst_device, src, src_device, bytes, stream.raw());
}

}  // namespace gpu_probe
