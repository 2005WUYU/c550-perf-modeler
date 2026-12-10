// Two independent global-to-shared streams. The circular K address is uniform
// across lanes; every issued vector is 16 bytes and all rows are line-aligned.
#include <mc_runtime.h>

using Vector = unsigned __attribute__((ext_vector_type(4)));

template<int Threads>
__device__ void copy_operand(const Vector* source, Vector* shared, int rows,
                             int group, int trip, int period) {
    constexpr int vectors_per_row = 8;
    for (int i = threadIdx.x; i < rows * vectors_per_row; i += Threads) {
        const int row = i / vectors_per_row;
        const int column = (i % vectors_per_row) ^ (row % vectors_per_row);
        const int address = ((group * rows + row) * period + (trip & (period - 1)))
                              * vectors_per_row + column;
        __builtin_mxc_ldg_b128_bsm(shared + i, const_cast<Vector*>(source + address),
                                  0, -1, true, true, false, true);
    }
}

template<int Threads, int Group, int Slots>
__global__ void producer(const Vector* a, const Vector* b, unsigned* result, int trips,
                         int rows, int period, int a_groups, int b_groups) {
    extern __shared__ __align__(16) Vector ring[];
    const int slot_vectors = rows * 8 * 2;
    const int a_group = (blockIdx.x / b_groups) % a_groups;
    const int b_group = blockIdx.x % b_groups;
    auto load = [&](int trip) {
        Vector* slot = ring + (trip % Slots) * slot_vectors;
        copy_operand<Threads>(a, slot, rows, a_group, trip, period);
        copy_operand<Threads>(b, slot + rows * 8, rows, b_group, trip, period);
    };
    if constexpr (Group == 1) {
        for (int t=0; t<Slots-1 && t<trips; ++t) load(t);
        for (int t=0; t<trips; ++t) {
            __builtin_mxc_arrive(64);
            __syncthreads();
            if (t+Slots-1<trips) load(t+Slots-1);
        }
    } else {
        if constexpr (Slots > Group) {
            #pragma unroll
            for (int j=0; j<Group; ++j) load(j);
        }
        for (int first=0; first<trips; first+=Group) {
            if constexpr (Slots == Group) {
                if (first) __syncthreads();
                #pragma unroll
                for (int j=0; j<Group; ++j) load(first+j);
            }
            __builtin_mxc_arrive(64);
            __syncthreads();
            if constexpr (Slots > Group) {
                if (first + Group < trips) {
                    #pragma unroll
                    for (int j=0; j<Group; ++j) load(first+Group+j);
                }
            }
        }
    }
    if (!threadIdx.x) result[blockIdx.x] = ring[0][0] + ring[slot_vectors + rows*8][0];
}

extern "C" int run(int threads, int group, int slots, const Vector* a, const Vector* b, unsigned* result,
                   int grid, int trips, int rows, int period, int a_groups, int b_groups, mcStream_t stream) {
    const int shared = slots * 2 * rows * 128;
    #define RUN(T,G,S) producer<T,G,S><<<grid,T,shared,stream>>>(a,b,result,trips,rows,period,a_groups,b_groups)
    #define DISPATCH(T) \
        if (slots == 2 && group == 1) { RUN(T,1,2); } \
        else if (slots == 2) { RUN(T,2,2); } \
        else if (group == 1) { RUN(T,1,4); } \
        else if (group == 2) { RUN(T,2,4); } \
        else { RUN(T,4,4); }
    if (threads == 64) { DISPATCH(64); }
    else if (threads == 128) { DISPATCH(128); }
    else if (threads == 256) { DISPATCH(256); }
    else if (threads == 512) { DISPATCH(512); }
    else { DISPATCH(1024); }
    return mcGetLastError();
}
