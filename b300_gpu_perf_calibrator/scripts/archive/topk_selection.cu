// One wave sums the rank of a candidate or reduces a (value, original index) pair.
#include <mc_runtime.h>
#include <cstdint>
#include <type_traits>

template<class T> __device__ uint32_t order_key(T value) {
    uint32_t bits;
    if constexpr (sizeof(T) == 2) bits = static_cast<uint32_t>(value) << 16;
    else bits = value;
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude == 0) bits = 0;                     // +0 and -0 tie
    if (magnitude > 0x7f800000u) return 0xffffffffu; // all NaNs above numbers
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

__device__ inline bool precedes(uint32_t key, int source, uint32_t incumbent, int other, bool largest) {
    return key == incumbent ? source < other : (largest ? key > incumbent : key < incumbent);
}

template<class T, int V> using Packed = T __attribute__((ext_vector_type(V)));

template<class T, int V, bool Single>
__global__ void topk_rank(const T* input, T* values, int64_t* indices, int width, int inner, int k,
                          int outer, int tile_outer, int tile_inner, int tile_keys, int tile_scan, bool largest) {
    const int lane = threadIdx.x % warpSize;
    const int warp = threadIdx.x / warpSize;
    const int warps = blockDim.x / warpSize;
    const int jobs = tile_outer * tile_inner * tile_keys;
    for (int job = warp; job < jobs; job += warps) {
        const int candidate = blockIdx.x * tile_keys + job % tile_keys;
        const int row_job = job / tile_keys;
        const int col = blockIdx.y * tile_inner + row_job % tile_inner;
        const int row = blockIdx.z * tile_outer + row_job / tile_inner;
        if (col >= inner || row >= outer || candidate >= width) continue;
        const T* slice = input + row * width * inner + col;
        const uint32_t needle = Single ? 0 : order_key(slice[candidate * inner]);
        uint32_t best = 0;
        int best_index = width;
        uint32_t rank = 0;
        for (int tile = 0; tile < width; tile += tile_scan) {
            int stop = tile + tile_scan < width ? tile + tile_scan : width;
            for (int first = tile + lane * V; first < stop; first += warpSize * V) {
                const T* pointer = slice + first * inner;
                Packed<T,V> packed{};
                const bool aligned = inner == 1 && first + V <= stop
                    && reinterpret_cast<uintptr_t>(pointer) % sizeof(packed) == 0;
                if (aligned) packed = *reinterpret_cast<const Packed<T,V>*>(pointer);
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    if (first + v >= stop) break;
                    const uint32_t key = order_key(aligned ? packed[v] : pointer[v * inner]);
                    if constexpr (Single) {
                        if (best_index == width || precedes(key, first+v, best, best_index, largest)) {
                            best = key;
                            best_index = first+v;
                        }
                    } else {
                        rank += precedes(key, first+v, needle, candidate, largest);
                    }
                }
            }
        }
        for (int distance = warpSize/2; distance; distance /= 2) {
            if constexpr (Single) {
                const uint32_t key = __shfl_xor(best, distance, warpSize);
                const int index = __shfl_xor(best_index, distance, warpSize);
                if (index < width && (best_index == width || precedes(key, index, best, best_index, largest))) {
                    best = key;
                    best_index = index;
                }
            } else {
                rank += __shfl_xor(rank, distance, warpSize);
            }
        }
        if (!lane && rank < k) {
            const int winner = Single ? best_index : candidate;
            const int offset = (row * k + rank) * inner + col;
            values[offset] = slice[winner * inner];
            indices[offset] = winner;
        }
    }
}

struct Plan { int outer, width, inner, k, outer_tile, inner_tile, keys, scan, block, vector; bool largest; };

template<class T>
__global__ void shared_bitonic(const T* input, T* values, int64_t* indices, int width, int inner,
                               int k, int padded, bool largest) {
    extern __shared__ uint32_t scratch[];
    uint32_t* ids[2] = {scratch, scratch+padded};
    T* keys[2];
    keys[0] = reinterpret_cast<T*>(scratch+2*padded);
    keys[1] = keys[0]+padded;
    const int col = blockIdx.x % inner;
    const int row = blockIdx.x / inner;
    const T* data = input + row*width*inner + col;
    int write = 0;
    for (int level = 2; level <= padded; level *= 2) {
        for (int distance = level/2; distance; distance /= 2) {
            for (int pair = threadIdx.x; pair < padded/2; pair += blockDim.x) {
                #ifdef DIVIDED_PARTNERS
                const int a = (pair/distance)*(2*distance) + (pair % distance);
                #else
                const int mask = distance - 1;
                const int a = ((pair & ~mask) << 1) | (pair & mask);
                #endif
                const int b = a+distance;
                uint32_t ia = a, ib = b;
                T ka{}, kb{};
                if (level == 2) {
                    if (a < width) ka = data[a*inner];
                    if (b < width) kb = data[b*inner];
                } else {
                    ka = keys[1-write][a]; kb = keys[1-write][b];
                    ia = ids[1-write][a]; ib = ids[1-write][b];
                }
                const bool a_first = ib >= width ||
                     (ia < width && precedes(order_key(ka), ia, order_key(kb), ib, largest));
                if (a_first != ((a & level) == 0)) {
                    const T temp_key = ka; ka = kb; kb = temp_key;
                    const uint32_t temp_index = ia; ia = ib; ib = temp_index;
                }
                if (level == padded && distance == 1) {
                    const int base = row*k*inner + col;
                    if (a < k) { values[base+a*inner]=ka; indices[base+a*inner]=ia; }
                    if (b < k) { values[base+b*inner]=kb; indices[base+b*inner]=ib; }
                } else {
                    keys[write][a]=ka; keys[write][b]=kb;
                    ids[write][a]=ia; ids[write][b]=ib;
                }
            }
            __syncthreads();
            write = 1-write;
        }
    }
}

extern "C" int launch_shared(const void* x, void* values, void* indices, int outer, int width, int inner,
                             int k, int block, int largest, int bytes, void* stream) {
    int padded = 1;
    while (padded < width) padded *= 2;
    const int scratch = 2 * padded * (bytes + sizeof(uint32_t));
    auto invoke = [&](auto input) {
        using T = typename std::remove_const<typename std::remove_pointer<decltype(input)>::type>::type;
        shared_bitonic<T><<<outer*inner, block, scratch, static_cast<mcStream_t>(stream)>>>
            (input, static_cast<T*>(values), static_cast<int64_t*>(indices), width, inner, k, padded, largest);
    };
    if (bytes == 2) invoke(static_cast<const uint16_t*>(x));
    else invoke(static_cast<const uint32_t*>(x));
    return mcGetLastError();
}

template<class T, int V>
void submit(const void* input, void* values, void* indices, const Plan& p, mcStream_t stream) {
    auto grid = dim3(p.k == 1 ? 1 : (p.width + p.keys - 1) / p.keys,
                     (p.inner + p.inner_tile - 1) / p.inner_tile,
                     (p.outer + p.outer_tile - 1) / p.outer_tile);
    auto invoke = [&](auto kernel) {
        kernel<<<grid, p.block, 0, stream>>>(static_cast<const T*>(input), static_cast<T*>(values),
            static_cast<int64_t*>(indices), p.width, p.inner, p.k, p.outer, p.outer_tile, p.inner_tile, p.keys, p.scan, p.largest);
    };
    if (p.k == 1) invoke(topk_rank<T,V,true>);
    else invoke(topk_rank<T,V,false>);
}

template<class T>
void submit_pack(const void* input, void* values, void* indices, const Plan& p, mcStream_t stream) {
    switch (p.vector) {
        case 8: submit<T,8>(input, values, indices, p, stream); break;
        case 4: submit<T,4>(input, values, indices, p, stream); break;
        case 2: submit<T,2>(input, values, indices, p, stream); break;
        case 1: submit<T,1>(input, values, indices, p, stream); break;
    }
}

extern "C" int launch_selection(const void* input, void* values, void* indices, int outer, int width,
                                 int inner, int k, int outer_tile, int inner_tile, int keys, int scan,
                                 int block, int vector, int largest, int bytes, void* stream) {
    Plan p{outer,width,inner,k,outer_tile,inner_tile,keys,scan,block,vector,largest != 0};
    if (bytes == 2) submit_pack<uint16_t>(input,values,indices,p,static_cast<mcStream_t>(stream));
    else submit_pack<uint32_t>(input,values,indices,p,static_cast<mcStream_t>(stream));
    return mcGetLastError();
}
