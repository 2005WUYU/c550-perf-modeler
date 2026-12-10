// Lower a PyTorch expression at one output coordinate for each active vector lane.
#include "operator_diverse_tiles.cu"

enum class Layout { Dense, Channel, Row, Scalar, Unused };

__device__ float pointwise_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

template<Layout L, int V>
__device__ Pack<V> operand(const float* x, int row, int col, int n, int count) {
    if constexpr (L == Layout::Dense) return read_pack<V>(x + row*n + col, count);
    if constexpr (L == Layout::Channel) return read_pack<V>(x + col, count);
    Pack<V> result{};
    if constexpr (L == Layout::Row || L == Layout::Scalar) {
        const float value = x[L == Layout::Row ? row : 0];
        for (int j = 0; j < count; ++j) result.value[j] = value;
    }
    return result;
}

template<class Expr, int M, int N, int Rows, int Cols, int Threads, int V, bool Flat,
         Layout A, Layout B, Layout C>
__global__ void pointwise(const float* a, const float* b, const float* c, float* out) {
    constexpr int row_packs = (N+V-1)/V, tile_packs = (Cols+V-1)/V, column_tiles = (N+Cols-1)/Cols;
    const int first_row = blockIdx.x / column_tiles * Rows, first_col = blockIdx.x % column_tiles * Cols;
    for (int p = threadIdx.x; p < (Flat ? Threads : Rows*tile_packs); p += Threads) {
        int pack = blockIdx.x*Threads + p;
        int row = Flat ? pack/row_packs : first_row+p/tile_packs;
        int col = Flat ? pack%row_packs*V : first_col+p%tile_packs*V;
        int count = min(V, Flat ? N-col : min(N-col, first_col+Cols-col));
        if (row >= M || count <= 0) continue;
        auto lhs = operand<A,V>(a,row,col,N,count);
        auto rhs = operand<B,V>(b,row,col,N,count);
        auto side = operand<C,V>(c,row,col,N,count);
        Pack<V> result{};
        for (int j=0;j<count;++j) result.value[j] = Expr::eval(lhs.value[j],rhs.value[j],side.value[j]);
        float* dst = out+row*N+col;
        if (count==V && reinterpret_cast<uintptr_t>(dst)%alignof(Pack<V>)==0)
            *reinterpret_cast<Pack<V>*>(dst) = result;
        else for (int j=0;j<count;++j) dst[j]=result.value[j];
    }
}

// A dense contiguous view permits a full vector to cross a logical row boundary.
// Every full pack starts on an aligned address. Only the very last pack may be partial.
template<Layout L, int V>
__device__ Pack<V> contiguous_operand(const float* x, int64_t offset, int count) {
    if constexpr (L != Layout::Dense) return operand<L,V>(x, 0, 0, 1, count);
    if (count == V) return *reinterpret_cast<const Pack<V>*>(x + offset);
    Pack<V> result{};
    for (int i = 0; i < count; ++i) result.value[i] = x[offset+i];
    return result;
}

template<class Expr, int64_t Elements, int Threads, int V, Layout A, Layout B, Layout C>
__global__ void contiguous_pointwise(const float* a, const float* b, const float* c, float* out) {
    const int64_t offset = (int64_t(blockIdx.x) * Threads + threadIdx.x) * V;
    if (offset >= Elements) return;
    const int count = Elements - offset < V ? int(Elements - offset) : V;
    auto lhs = contiguous_operand<A,V>(a, offset, count);
    auto rhs = contiguous_operand<B,V>(b, offset, count);
    auto side = contiguous_operand<C,V>(c, offset, count);
    Pack<V> result{};
    for (int i = 0; i < count; ++i) result.value[i] = Expr::eval(lhs.value[i],rhs.value[i],side.value[i]);
    if (count == V) *reinterpret_cast<Pack<V>*>(out+offset) = result;
    else for (int i = 0; i < count; ++i) out[offset+i] = result.value[i];
}

// Keep the compile-time trip count in full packs. The exceptional pack is
// handled separately, so ordinary lanes need no variable-length value loop.
template<class Expr, int V, int Count, Layout A, Layout B, Layout C>
__device__ void fixed_pack(const float* a, const float* b, const float* c, float* out, int64_t offset) {
    auto lhs = contiguous_operand<A,V>(a, offset, Count);
    auto rhs = contiguous_operand<B,V>(b, offset, Count);
    auto side = contiguous_operand<C,V>(c, offset, Count);
    Pack<V> result{};
    #pragma unroll
    for (int i = 0; i < Count; ++i) result.value[i] = Expr::eval(lhs.value[i], rhs.value[i], side.value[i]);
    if constexpr (Count == V) *reinterpret_cast<Pack<V>*>(out + offset) = result;
    else for (int i = 0; i < Count; ++i) out[offset+i] = result.value[i];
}

template<class Expr, int64_t Elements, int Threads, int V, Layout A, Layout B, Layout C>
__global__ void fixed_contiguous_pointwise(const float* a, const float* b, const float* c, float* out) {
    const int64_t pack = int64_t(blockIdx.x) * Threads + threadIdx.x;
    if (pack < Elements / V) fixed_pack<Expr,V,V,A,B,C>(a, b, c, out, pack * V);
    if constexpr (Elements % V != 0) {
        if (pack == Elements / V) fixed_pack<Expr,V,Elements % V,A,B,C>(a, b, c, out, pack * V);
    }
}

#include "pointwise_bindings.inc"
