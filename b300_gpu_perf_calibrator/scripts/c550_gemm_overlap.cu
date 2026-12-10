// The first and second 32-column output groups have independent accumulator chains.
struct GemmPairInputs {
    Vector16 a[2], b[4];
};

__device__ Acc pin_fragment(Acc v) {
    // A compiler-only dependence holds each scheduled phase at this point. It
    // adds no device instruction and leaves the hardware scoreboard untouched.
    #pragma unroll
    for (int i=0; i<4; ++i) {
        union {float f; unsigned u;} word={v[i]};
        asm volatile("" : "+r"(word.u) :: "memory");
        v[i]=word.f;
    }
    return v;
}

template<int Half>
__device__ void consume_half(const GemmPairInputs& src, Acc (&sum)[4]) {
    #pragma unroll
    for (int r=0;r<2;++r) {
        #pragma unroll
        for (int c=0;c<2;++c) {
            #pragma unroll
            for (int h=0;h<2;++h) {
                const Pair a={int(src.a[r][2*h]),int(src.a[r][2*h+1])};
                const Pair b={int(src.b[Half*2+c][2*h]),int(src.b[Half*2+c][2*h+1])};
                sum[2*r+c]=__builtin_mxc_mma_16x16x16bf16(a,b,sum[2*r+c]);
            }
        }
    }
}

__device__ GemmPairInputs read_operands(const Word* a,const Word* b,int pair,int wave,int lane) {
    GemmPairInputs result;
    const int subk=(pair*4+wave)*32+(lane/16)*8;
    #pragma unroll
    for (int r=0;r<2;++r) result.a[r]=packed_k_pair<256,true>(a,r*16+lane%16,subk);
    #pragma unroll
    for (int c=0;c<4;++c) result.b[c]=packed_k_pair<256,true>(b,c*16+lane%16,subk);
    return result;
}

__device__ void publish_half(volatile Acc* scratch, int wave,int lane,const Acc (&local)[4]) {
    #pragma unroll
    for (int f=0; f<4; ++f) scratch[(wave*4+f)*64+lane]=local[f];
}

__device__ void read_partial(volatile Acc* scratch,int wave,int lane,Acc (&values)[4]) {
    #pragma unroll
    for (int source=0;source<4;++source) values[source]=scratch[(source*4+wave)*64+lane];
}

__device__ Acc fold_partial(const Acc (&received)[4]) {
    Acc sum=received[0]+received[1];
    sum+=received[2];
    return sum+received[3];
}

template<int Span,int Order,bool Timed>
__global__ void tiled_overlap_gemm(const Word* x, const Word* weight, Word* y,int m,int n,int k,
                                   unsigned long long* records) {
    constexpr int tm=32,tn=64,tk=256;
    const int lane=threadIdx.x%64, wave=threadIdx.x/64;
    const int nc=(n+tn-1)/tn;
    const int row0=blockIdx.x/nc*tm,col0=blockIdx.x%nc*tn;
    extern __shared__ __align__(16) unsigned char storage[];
    Word* panel_a=reinterpret_cast<Word*>(storage);
    Word* panel_b=panel_a+tm*tk;
    volatile Acc* scratch=reinterpret_cast<volatile Acc*>(panel_b+tn*tk);
    const int trips=(k+tk-1)/tk;
    Acc output_a={},output_b={};
    for (int segment=0;segment<trips;segment+=Span) {
        Acc a[4]={},b[4]={};
        GemmPairInputs last[2];
        const int end=min(segment+Span,trips);
        for (int trip=segment;trip<end;++trip) {
            fill_panel<tm,tk,256,true,true>(x,panel_a,row0,trip*tk,m,k);
            fill_panel<tn,tk,256,true,true>(weight,panel_b,col0,trip*tk,n,k);
            __builtin_mxc_arrive(64);
            __syncthreads();
            #pragma unroll
            for (int p=0;p<2;++p) {
                const auto in=read_operands(panel_a,panel_b,p,wave,lane);
                consume_half<0>(in,a);
                if (trip+1==end) last[p]=in;
                else consume_half<1>(in,b);
            }
            // Both shared operands are fully in registers before retiring this panel.
            __syncthreads();
        }
        unsigned long long stamp[9];
        auto mark=[&](int slot) {
            if constexpr (Timed) {
                asm volatile("" ::: "memory");
                stamp[slot]=clock64();
                asm volatile("" ::: "memory");
            }
        };
        auto finish_b=[&]() {
            mark(5);
            #pragma unroll
            for (int f=0;f<4;++f) b[f]=pin_fragment(b[f]);
            consume_half<1>(last[0],b);
            consume_half<1>(last[1],b);
            #pragma unroll
            for (int f=0;f<4;++f) b[f]=pin_fragment(b[f]);
            mark(6);
        };
        mark(0);
        publish_half(scratch,wave,lane,a);
        mark(1);
        if constexpr (Order==1) finish_b();
        __syncthreads();
        mark(2);
        Acc partials[4];
        read_partial(scratch,wave,lane,partials);
        mark(3);
        if constexpr (Order==2) finish_b();
        output_a=pin_fragment(output_a+fold_partial(partials));
        mark(4);
        if constexpr (Order==0) finish_b();
        __syncthreads();
        mark(7);
        publish_half(scratch,wave,lane,b);
        __syncthreads();
        read_partial(scratch,wave,lane,partials);
        output_b=pin_fragment(output_b+fold_partial(partials));
        __syncthreads();
        mark(8);
        if constexpr (Timed) {
            if (!lane) {
                const int chunks=(trips+Span-1)/Span;
                auto* destination=records+(((long long)blockIdx.x*chunks+segment/Span)*4+wave)*9;
                #pragma unroll
                for (int s=0;s<9;++s) destination[s]=stamp[s];
            }
        }
    }
    const int column=col0+(wave%2)*16+lane%16;
    const int row=row0+(wave/2)*16+(lane/16)*4;
    #pragma unroll
    for (int h=0;h<4;++h) {
        if (row+h<m && column<n) y[(long long)(row+h)*n+column]=round_bf16(output_a[h]);
        if (row+h<m && column+32<n) y[(long long)(row+h)*n+column+32]=round_bf16(output_b[h]);
    }
}

#define OVERLAP_WRAPPER(SPAN, ORDER) \
extern "C" int overlap_##SPAN##_##ORDER(const Word* x,const Word* w,Word* y,int m,int n,int k,mcStream_t s, \
                                         unsigned long long* stamp) { \
    const int grid=((m+31)/32)*((n+63)/64); \
    if (stamp) tiled_overlap_gemm<SPAN,ORDER,true><<<grid,256,65536,s>>>(x,w,y,m,n,k,stamp); \
    else tiled_overlap_gemm<SPAN,ORDER,false><<<grid,256,65536,s>>>(x,w,y,m,n,k,nullptr); \
    return mcGetLastError(); \
}
#define OVERLAP_SPAN(SPAN) OVERLAP_WRAPPER(SPAN,0) OVERLAP_WRAPPER(SPAN,1) OVERLAP_WRAPPER(SPAN,2)
OVERLAP_SPAN(1)
OVERLAP_SPAN(2)
OVERLAP_SPAN(4)
OVERLAP_SPAN(8)
