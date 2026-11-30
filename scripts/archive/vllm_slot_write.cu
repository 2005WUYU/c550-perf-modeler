// Materialize a masked indexed write with independently strided source rows and a packed K/V arena.
#include <mc_runtime.h>
#include <cstdint>

struct Layout {
    int tokens, heads, width, page_size;
    int key_token, key_head, key_column;
    int value_token, value_head, value_column;
    int cache_page, cache_head, cache_token, cache_column;
};

struct RuntimeLayout {
    static constexpr bool flat_slots = false;
    static constexpr bool full_vectors = false;
    __device__ static Layout resolve(Layout shape) { return shape; }
};

#ifdef STATIC_SLOT_LAYOUTS
#include "kv_layouts.inc"
#endif

template<int Elements, bool FullVectors>
__device__ inline void copy_channels(uint16_t *dst, int dst_stride, const uint16_t *src,
                                     int src_stride, int count) {
    using Vector = uint16_t __attribute__((ext_vector_type(Elements)));
    if (FullVectors || (count == Elements && src_stride == 1 && dst_stride == 1 &&
        reinterpret_cast<uintptr_t>(src) % sizeof(Vector) == 0 &&
        reinterpret_cast<uintptr_t>(dst) % sizeof(Vector) == 0)) {
        *reinterpret_cast<Vector *>(dst) = *reinterpret_cast<const Vector *>(src);
    } else {
        for (int i = 0; i < count; ++i) dst[i * dst_stride] = src[i * src_stride];
    }
}

template<int Rows, int Heads, int Columns, int Threads, int Elements, typename Shape>
__global__ void write_slots(const uint16_t *key, const uint16_t *value, uint16_t *cache,
                            const int64_t *slots, Layout runtime_layout) {
    const Layout layout = Shape::resolve(runtime_layout);
    constexpr int vectors = (Columns + Elements - 1) / Elements;
    for (int item = threadIdx.x; item < Rows * Heads * vectors; item += Threads) {
        int token = blockIdx.z * Rows + item / (Heads * vectors);
        int head = blockIdx.y * Heads + (item / vectors) % Heads;
        int in_tile = (item % vectors) * Elements;
        int channel = blockIdx.x * Columns + in_tile;
        if (token >= layout.tokens || head >= layout.heads || channel >= layout.width) continue;
        int64_t slot = slots[token];
        if (slot < 0) continue;
        // Merge page and row coordinates when the contract describes adjacent rows.
        const int64_t row_offset = Shape::flat_slots ? slot * layout.cache_token
            : (slot / layout.page_size) * layout.cache_page + (slot % layout.page_size) * layout.cache_token;
        auto *dst = cache + row_offset + head * layout.cache_head + channel * layout.cache_column;
        const auto *k = key + token * layout.key_token + head * layout.key_head + channel * layout.key_column;
        const auto *v = value + token * layout.value_token + head * layout.value_head + channel * layout.value_column;
        const int count = min(Elements, min(Columns - in_tile, layout.width - channel));
        copy_channels<Elements,Shape::full_vectors>(dst, layout.cache_column, k, layout.key_column, count);
        copy_channels<Elements,Shape::full_vectors>(dst + layout.width * layout.cache_column, layout.cache_column,
                                v, layout.value_column, count);
    }
}

template<int Rows, int Heads, int Columns, int Threads, int Elements, typename Shape = RuntimeLayout>
mcError_t enqueue(const uint16_t *key, const uint16_t *value, uint16_t *cache, const int64_t *slots,
                  Layout layout, mcStream_t stream) {
    dim3 grid((layout.width + Columns - 1) / Columns, (layout.heads + Heads - 1) / Heads,
              (layout.tokens + Rows - 1) / Rows);
    const void *kernel = reinterpret_cast<const void *>(write_slots<Rows, Heads, Columns, Threads, Elements, Shape>);
    void *arguments[] = {&key, &value, &cache, &slots, &layout};
    return mcLaunchKernel(kernel, grid, dim3(Threads), arguments, 0, stream);
}

extern "C" int launch_write(int signature, const uint16_t *key, const uint16_t *value,
                            uint16_t *cache, const int64_t *slots, Layout layout, mcStream_t stream) {
    switch (signature) {
#include "kv_bindings.inc"
        default: return mcErrorInvalidValue;
    }
}
