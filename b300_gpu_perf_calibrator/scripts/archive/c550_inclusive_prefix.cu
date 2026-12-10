// One CTA owns the independent line (outer index, inner index) through a strided tensor.
#include <mc_runtime.h>
#include <cstdint>

struct BFloat16 {
    uint16_t bits;
    __device__ operator float() const { return __uint_as_float(static_cast<unsigned>(bits)<<16); }
};

constexpr int wave = 64;
constexpr unsigned long long mask = 0xffffffffffffffffULL;

template<class T>
__device__ T preceding(T x, int distance) {
    return __shfl_up_sync(mask, x, distance, wave);
}
template<>
__device__ uint64_t preceding(uint64_t x, int distance) {
    unsigned lo = __shfl_up_sync(mask, static_cast<unsigned>(x), distance, wave);
    unsigned hi = __shfl_up_sync(mask, static_cast<unsigned>(x >> 32), distance, wave);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

template<class T>
__device__ T last(T x) {
    return __shfl_sync(mask, x, wave-1, wave);
}
template<>
__device__ uint64_t last(uint64_t x) {
    unsigned lo = __shfl_sync(mask, static_cast<unsigned>(x), wave-1, wave);
    unsigned hi = __shfl_sync(mask, static_cast<unsigned>(x >> 32), wave-1, wave);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

template<class T>
__device__ T inclusive(T x, int width, int lane) {
    for (int shift=1; shift<width; shift*=2) {
        T v = preceding(x,shift);
        if (lane>=shift) x+=v;
    }
    return x;
}

template<class Input, class Acc, int Waves>
__global__ void row_prefix(const Input *x, Acc *y, int length, int inner) {
    constexpr int threads = Waves*wave;
    const int lane = threadIdx.x%wave;
    const int group = threadIdx.x/wave;
    const long long base = static_cast<long long>(blockIdx.x/inner)*length*inner + blockIdx.x%inner;
    __shared__ Acc totals[Waves];
    Acc carry = 0;
    for (int start=0; start<length; start+=threads) {
        const int i=start+threadIdx.x;
        Acc prefix = i<length ? static_cast<Acc>(x[base+static_cast<long long>(i)*inner]) : Acc(0);
        prefix=inclusive(prefix, length<wave ? length : wave, lane);
        if constexpr (Waves>1) {
            if (start!=0) __syncthreads();  // All consumers have read the previous shared totals.
            if (lane==wave-1) totals[group]=prefix;
            __syncthreads();
            if (group==0) {
                Acc s=lane<Waves ? totals[lane] : Acc(0);
                s=inclusive(s,Waves,lane);
                if (lane<Waves) totals[lane]=s;
            }
            __syncthreads();
            if (group>0) prefix+=totals[group-1];
        }
        if (start!=0) prefix+=carry;
        if (i<length) y[base+static_cast<long long>(i)*inner]=prefix;
        if (start+threads<length) {
            if constexpr (Waves>1) carry+=totals[Waves-1];
            else carry=last(prefix);
        }
    }
}

template<class Input, class Acc>
int enqueue(void *x, void *y, int rows, int length, int inner, int waves, mcStream_t s) {
    const auto *in=static_cast<const Input*>(x);
    auto *out=static_cast<Acc*>(y);
#define SCAN(W) case W: row_prefix<Input,Acc,W><<<rows,wave*W,0,s>>>(in,out,length,inner); break
    switch (waves) {
        SCAN(1); SCAN(2); SCAN(4); SCAN(8); SCAN(16);
        default: return -1;
    }
#undef SCAN
    return mcGetLastError();
}

extern "C" int scan_launch(void *x, void *y, int outer, int length, int inner,
                           int dtype_code, int waves, void *stream) {
    auto s=reinterpret_cast<mcStream_t>(stream);
    int rows=outer*inner;
    if (!rows || !length) return 0;
    switch (dtype_code) {
        case 0: return enqueue<int32_t,uint64_t>(x,y,rows,length,inner,waves,s);
        case 1: return enqueue<int64_t,uint64_t>(x,y,rows,length,inner,waves,s);
        case 2: return enqueue<float,float>(x,y,rows,length,inner,waves,s);
        case 3: return enqueue<int32_t,uint32_t>(x,y,rows,length,inner,waves,s);
        case 4: return enqueue<int16_t,uint64_t>(x,y,rows,length,inner,waves,s);
        case 5: return enqueue<BFloat16,float>(x,y,rows,length,inner,waves,s);
        case 6: return enqueue<uint8_t,uint64_t>(x,y,rows,length,inner,waves,s);
        case 7: return enqueue<int16_t,uint32_t>(x,y,rows,length,inner,waves,s);
        default: return -2;
    }
}
