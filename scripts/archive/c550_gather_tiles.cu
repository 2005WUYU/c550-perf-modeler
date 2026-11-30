#include <mc_runtime.h>
#include <cstdint>

template<int V> using Vec = float __attribute__((ext_vector_type(V), aligned(4)));
template<int V> struct alignas(V*4) Guarded { float x[V]; };

// The old Cartesian code issues one dynamically aligned pack per logical lane group.
template<int V>
__device__ Guarded<V> guarded_load(const float* src, int count) {
    Guarded<V> p{};
    if (count == V && reinterpret_cast<uintptr_t>(src) % alignof(Guarded<V>) == 0)
        return *reinterpret_cast<const Guarded<V>*>(src);
    for (int j=0; j<count; ++j) p.x[j] = src[j];
    return p;
}

enum LookupSide { Channel, DenseRows, SecondTable };
enum LookupEpilogue { Add, Multiply };

template<LookupEpilogue op, typename T>
__device__ T combine(T a, T b) {
    if constexpr (op == Multiply) return a * b;
    return a + b;
}

template<int Mode, int M, int N, int R, int C, int T, int V, bool Wave, bool IdentityControl, int Vocab, int SideVocab,
         LookupEpilogue op = Add>
__global__ void lookup(const float* table, const int64_t* ids, const float* side,
                       const int64_t* side_ids, float* out, int offset, int side_offset) {
    constexpr int stripes = (N+C-1)/C;
    int r0 = blockIdx.x / stripes * R;
    int c0 = blockIdx.x % stripes * C;
    if constexpr (Wave) {
        int row = r0 + threadIdx.x / 64;
        if (row >= M) return;
        int lane = threadIdx.x % 64;
        int64_t id = IdentityControl ? (row+offset)%Vocab : reinterpret_cast<const volatile int64_t*>(ids)[row];
        int64_t side_row = 0;
        if constexpr (Mode == SecondTable)
            side_row = IdentityControl ? (row+side_offset)%SideVocab : reinterpret_cast<const volatile int64_t*>(side_ids)[row];
        else if constexpr (Mode == DenseRows) side_row = row;
        int cols = min(N-c0,C);
        const float* a = table + id*N + c0;
        const float* b = side + side_row*N + c0;
        float* dst = out + row*N + c0;
        for (int p = lane; p < cols/V; p += 64) {
            auto x = *reinterpret_cast<const volatile Vec<V>*>(a+p*V);
            auto y = *reinterpret_cast<const volatile Vec<V>*>(b+p*V);
            *reinterpret_cast<Vec<V>*>(dst+p*V) = combine<op>(x, y);
        }
        if (lane < cols%V) {
            int col = cols/V*V + lane;
            dst[col] = combine<op>(reinterpret_cast<const volatile float*>(a)[col],
                                   reinterpret_cast<const volatile float*>(b)[col]);
        }
    } else {
        constexpr int packs = (C+V-1)/V;
        for (int p = threadIdx.x; p < R*packs; p += T) {
            int row = r0+p/packs;
            int col = c0+(p%packs)*V;
            int count = min(V,min(N-col,c0+C-col));
            if (row>=M || count<=0) continue;
            int64_t id = ids[row];
            int64_t sr = Mode == Channel ? 0 : Mode == DenseRows ? row : side_ids[row];
            auto x = guarded_load<V>(table+id*N+col,count);
            auto y = guarded_load<V>(side+sr*N+col,count);
            Guarded<V> v{};
            for (int j=0; j<count; ++j) v.x[j]=combine<op>(x.x[j], y.x[j]);
            float* dst=out+row*N+col;
            if (count==V && reinterpret_cast<uintptr_t>(dst)%alignof(Guarded<V>)==0)
                *reinterpret_cast<Guarded<V>*>(dst)=v;
            else for (int j=0;j<count;++j) dst[j]=v.x[j];
        }
    }
}
#include "gather_bindings.inc"
