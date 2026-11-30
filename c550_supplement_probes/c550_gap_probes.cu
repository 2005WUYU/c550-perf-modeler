// 沐曦 C550 (xcore1002 / MACA 3.7+) 原生硬件补充微探针套件
// 真机编译与运行: bash c550_supplement_probes/run_supplement.sh
// 说明: 直接调用 __builtin_mxc_mma_16x16x16{i8,f16,bf16} 原生矩阵指令并做逐通道数值核验，严禁退化为整数循环。

#if __has_include(<mc_runtime.h>) || defined(__MACA__) || defined(__MXCC__) || defined(__METAX__)

// Compile with MACA mxcc -x maca -std=c++17 -O3 and link libmcruntime.
#include <mc_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

static void checked(mcError_t rc, const char* operation, int line) {
    if (rc != mcSuccess) {
        std::fprintf(stderr, "line %d: %s: %s\n", line, operation, mcGetErrorString(rc));
        std::exit(2);
    }
}
#define MC(call) checked((call), #call, __LINE__)
constexpr int threads = 256;
constexpr int repetitions = 9;
static mcEvent_t start, stop;
static unsigned *sink, *counts;
static float *input, *output;
static int compute_units;

template <typename T> T* allocate(size_t n) {
    T* ptr = nullptr;
    MC(mcMalloc((void**)&ptr, n * sizeof(T)));
    return ptr;
}
template <typename T> std::vector<T> download(T* src, size_t n) {
    std::vector<T> host(n);
    MC(mcMemcpy(host.data(), src, n * sizeof(T), mcMemcpyDeviceToHost));
    return host;
}
static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size()/2];
}
static void samples(const std::vector<double>& values) {
    std::printf("\"samples_us\":[");
    for (size_t i=0; i<values.size(); ++i) std::printf("%s%.8f", i?",":"", values[i]);
    std::printf("],\"median_us\":%.8f", median(values));
}
template<typename Launch> std::vector<double> timed(Launch launch) {
    for(int i=0; i<3; ++i) launch();
    MC(mcDeviceSynchronize());
    std::vector<double> values;
    for(int i=0; i<repetitions; ++i) {
        MC(mcEventRecord(start));
        launch();
        MC(mcGetLastError());
        MC(mcEventRecord(stop));
        MC(mcEventSynchronize(stop));
        float ms;
        MC(mcEventElapsedTime(&ms, start, stop));
        values.push_back(ms * 1000.);
    }
    return values;
}
template<typename F> int occupancy(F fn, int shared) {
    int slots;
    MC(mcOccupancyMaxActiveBlocksPerMultiprocessor(&slots, fn, threads, shared));
    return slots;
}
template<typename F> mcFuncAttributes resources(F fn) {
    mcFuncAttributes attr{};
    MC(mcFuncGetAttributes(&attr, (const void*)fn));
    return attr;
}

// Each CTA stays live after incrementing a global counter. The observed overlap
// is a device-wide lower bound. The SDK reports the independent per-CU limit.
__global__ void residency(unsigned* counters, unsigned long long hold_ticks) {
    if (threadIdx.x==0) {
        unsigned current = atomicAdd(counters,1u)+1;
        atomicMax(counters+1,current);
        unsigned long long begin=clock64();
        while(clock64()-begin < hold_ticks) {}
        atomicSub(counters,1u);
    }
}
template<int N> __global__ void register_chains(const float* x, float* y, int depth) {
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    float acc[N];
    #pragma unroll
    for(int j=0;j<N;++j) acc[j]=x[(tid+97*j)&4095];
    #pragma unroll 1
    for(int r=0;r<depth;++r) {
        float scale=acc[0]*0.000001f+1.000122f;
        #pragma unroll
        for(int j=0;j<N;++j) acc[j]=__builtin_fmaf(scale,acc[j],0.000244f * (j+1));
    }
    float sum=0;
    #pragma unroll
    for(int j=0;j<N;++j) sum+=acc[j];
    y[tid]=sum;
}
template<int N> void reg_point(bool& comma) {
    auto attr=resources(register_chains<N>);
    std::printf("%s{\"chains\":%d,\"num_regs\":%d,\"local_bytes\":%zu,\"blocks_per_cu\":%d}",
                comma?",":"",N,attr.numRegs,attr.localSizeBytes,occupancy(register_chains<N>,0));
    comma=true;
}
template<int N> void dense_reg_ladder(bool& comma) {
    if constexpr(N<=80) {reg_point<N>(comma); dense_reg_ladder<N+1>(comma);}
}

using Int2=int __attribute__((ext_vector_type(2)));
using Int4=int __attribute__((ext_vector_type(4)));
using Float4=float __attribute__((ext_vector_type(4)));
template<int Type> struct Mma;
template<> struct Mma<0>{using Acc=Int4; using Input=int;
    __device__ static Acc eval(Input a,Acc c){return __builtin_mxc_mma_16x16x16i8(a,a,c);}};
template<> struct Mma<1>{using Acc=Float4; using Input=Int2;
    __device__ static Acc eval(Input a,Acc c){return __builtin_mxc_mma_16x16x16f16(a,a,c);}};
template<> struct Mma<2>{using Acc=Float4; using Input=Int2;
    __device__ static Acc eval(Input a,Acc c){return __builtin_mxc_mma_16x16x16bf16(a,a,c);}};

template<int Type> __global__ void bare_mma(unsigned* dst,typename Mma<Type>::Input ones, int depth) {
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    using Acc=typename Mma<Type>::Acc;
    Acc a[4];
    #pragma unroll
    for(int j=0;j<4;++j) a[j]=Acc{}+int(tid%7+j);
    #pragma unroll 1
    for(int r=0;r<depth;++r) {
        #pragma unroll
        for(int j=0;j<4;++j) a[j]=Mma<Type>::eval(ones,a[j]);
    }
    unsigned sum=0;
    #pragma unroll
    for(int j=0;j<4;++j) {
        #pragma unroll
        for(int k=0;k<4;++k) sum+=unsigned(a[j][k]);
    }
    dst[tid]=sum;
}
template<int Type> void mma_grid(const char* name) {
    constexpr int rounds=512;
    typename Mma<Type>::Input ones;
    if constexpr(Type==0) ones=0x01010101;
    if constexpr(Type==1) ones=Int2{0x3c003c00,0x3c003c00};
    if constexpr(Type==2) ones=Int2{0x3f803f80,0x3f803f80};
    std::printf("\"%s\":[",name);
    for(int grid : {1,26,52,104,208,416}) {
        auto t=timed([&]{bare_mma<Type><<<grid,threads>>>(sink,ones,rounds);});
        auto got=download(sink,grid*threads);
        size_t bad=0;
        for(size_t i=0;i<got.size();++i) bad+=got[i] != (16*(i%7+16*rounds)+24);
        if(bad){std::fprintf(stderr,"%s: %zu MMA checksum mismatches\n",name,bad);std::exit(3);}
        long long ops=1LL*grid*(threads/64)*rounds*4*2*16*16*16;
        std::printf("%s{\"grid\":%d,\"ops\":%lld,\"threads\":256,\"wave_size\":64,"
                    "\"rounds\":512,\"independent_mma_per_round\":4,\"checked_lanes\":%zu,"
                    "\"unit\":\"%s\",\"achieved_tops\":%.8f,",grid==1?"":",",grid,ops,
                    got.size(),Type==0?"TOP/s":"TFLOP/s",ops/(median(t)*1e6));
        samples(t);std::printf("}");
    }
    std::printf("]");
}

// Use the same 64-KiB shared reservation for every local bucket count. Timing
// excludes the optional checksum reduction. Each CTA owns its own local bins.
template<bool Shared> __global__ void atomic_bins(unsigned* global,unsigned* block_sum,
                                                  unsigned bins,int rounds,bool verify) {
    extern __shared__ unsigned local[];
    if constexpr(Shared) {
        // Clear the same number of addresses for every shape, in a separate
        // control/timed kernel with rounds=0 as well as the measured launch.
        for(unsigned j=threadIdx.x;j<16384;j+=blockDim.x) local[j]=0;
        __syncthreads();
    }
    unsigned state=(blockIdx.x*blockDim.x+threadIdx.x)*1664525u+1013904223u;
    for(int r=0;r<rounds;++r) {
        state=state*1664525u+1013904223u;
        if constexpr(Shared) atomicAdd(local+(state&(bins-1)),1u);
        else atomicAdd(global+(state&(bins-1)),1u);
    }
    if constexpr(Shared) {
        __syncthreads();
        if(verify && threadIdx.x==0) {
            unsigned sum=0;for(unsigned i=0;i<bins;++i) sum+=local[i];
            block_sum[blockIdx.x]=sum;
        }
    }
}
template<bool Shared> void atomic_ladder() {
    constexpr int rounds=64;
    int grid=compute_units;
    int reserved=Shared?65536:0;
    auto base=timed([&]{atomic_bins<Shared><<<grid,threads,reserved>>>(counts,sink,1,0,false);});
    std::printf("[");
    for(unsigned b : {1,2,4,8,16,32,64,128,256,1024,4096,16384}) {
        auto t=timed([&]{atomic_bins<Shared><<<grid,threads,reserved>>>(counts,sink,b,rounds,false);});
        MC(mcMemset(counts,0,16384*sizeof(unsigned)));
        atomic_bins<Shared><<<grid,threads,reserved>>>(counts,sink,b,rounds,true);
        auto out=Shared?download(sink,grid):download(counts,b);
        unsigned total=std::accumulate(out.begin(),out.end(),0u);
        unsigned ops=grid*threads*rounds;
        if(total!=ops){std::fprintf(stderr,"Atomic checksum %u != %u\n",total,ops);std::exit(3);}
        std::printf("%s{\"buckets\":%u,\"ops\":%u,\"checksum\":%u,\"reserved_shared_bytes\":%d,"
                    "\"blocks_per_cu\":%d,\"setup_control_us\":%.8f,\"gops\":%.8f,",b==1?"":",",b,ops,total,
                    reserved,occupancy(atomic_bins<Shared>,reserved),median(base),ops/(median(t)*1000.));
        samples(t);std::printf("}");
    }
    std::printf("]");
}
template<int N> __global__ void private_frame(const unsigned* seeds,unsigned* dst,int rounds) {
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned s=seeds[tid&4095] ^ (tid*2654435761u);
    unsigned frame[N];
    for(int i=0;i<N;++i){s=s*1664525u+1013904223u; frame[i]=s;}
    for(int r=0;r<rounds;++r) {
        unsigned index=(s>>16)%N;
        s=frame[index]+r*3u+1u; frame[(index+7)%N]=s;
    }
    dst[tid]=s;
}
constexpr int one_block_shared=33*1024;
template<int N> void frame_point(bool& comma) {
    constexpr int rounds=256;
    auto attr=resources(private_frame<N>);
    int slots=occupancy(private_frame<N>,one_block_shared);
    auto run=[&](int r){private_frame<N><<<compute_units,threads,one_block_shared>>>(counts,sink,r);};
    auto zero=timed([&]{run(0);});auto t=timed([&]{run(rounds);});
    auto got=download(sink,threads);
    for(unsigned tid=0;tid<got.size();++tid) {
        unsigned s=tid*2654435761u;
        unsigned frame[N];
        for(int i=0;i<N;++i){s=s*1664525u+1013904223u;frame[i]=s;}
        for(int r=0;r<rounds;++r){unsigned i=(s>>16)%N;s=frame[i]+r*3u+1u;frame[(i+7)%N]=s;}
        if(got[tid]!=s){std::fprintf(stderr,"frame %d checksum mismatch\n",N);std::exit(3);}
    }
    std::printf("%s{\"frame_bytes\":%d,\"reported_local_bytes\":%zu,\"num_regs\":%d,"
                "\"blocks_per_cu\":%d,\"reserved_shared_bytes\":%d,\"rounds\":%d,"
                "\"init_only_us\":%.8f,\"checked_lanes\":%d,",comma?",":"",N*4,attr.localSizeBytes,
                attr.numRegs,slots,one_block_shared,rounds,median(zero),threads);
    samples(t);std::printf("}");comma=true;
}

// Keep source-level indexing compile-time constant. A nonzero PrivateSize on
// these kernels diagnoses compiler-generated spill space separately from frames.
template<int N> void spill_point(bool& comma) {
    auto attr=resources(register_chains<N>);
    int slots=occupancy(register_chains<N>,one_block_shared);
    auto t=timed([&]{register_chains<N><<<compute_units,threads,one_block_shared>>>(input,output,12);});
    auto host=download(output,1);
    std::printf("%s{\"live_accumulators\":%d,\"reported_local_bytes\":%zu,\"num_regs\":%d,"
                "\"blocks_per_cu\":%d,\"reserved_shared_bytes\":%d,\"first_output\":%.8g,",
                comma?",":"",N,attr.localSizeBytes,attr.numRegs,slots,one_block_shared,host[0]);
    samples(t);std::printf("}");comma=true;
}

struct Edge {int src,dst;};
struct Peers {
    static constexpr size_t bytes=64ULL<<20;
    static constexpr int copies=4;
    std::vector<unsigned char*> src,dst;
    std::vector<mcStream_t> streams;
    explicit Peers(int n):src(n),dst(n),streams(n) {
        for(int d=0;d<n;++d) {
            MC(mcSetDevice(d));src[d]=allocate<unsigned char>(bytes);dst[d]=allocate<unsigned char>(bytes);
            MC(mcMemset(src[d],d+1,bytes));MC(mcStreamCreate(&streams[d]));
            MC(mcDeviceSynchronize());
            for(int p=0;p<n;++p) if(d!=p) {
                int can=0;MC(mcDeviceCanAccessPeer(&can,d,p));
                if(!can){std::fprintf(stderr,"No peer access from %d to %d\n",d,p);std::exit(2);}
                auto rc=mcDeviceEnablePeerAccess(p,0);
                if(rc!=mcErrorPeerAccessAlreadyEnabled) MC(rc);
            }
        }
    }
    double measure(const std::vector<Edge>& edges) {
        for(auto e:edges) {
            MC(mcSetDevice(e.dst));MC(mcMemset(dst[e.dst],0,bytes));MC(mcDeviceSynchronize());
        }
        std::vector<double> times;
        for(int i=0;i<repetitions+1;++i) {
            auto begin=std::chrono::steady_clock::now();
            for(int c=0;c<copies;++c) for(auto e:edges) {
                MC(mcSetDevice(e.src));
                MC(mcMemcpyPeerAsync(dst[e.dst],e.dst,src[e.src],e.src,bytes,streams[e.src]));
            }
            for(auto e:edges) {
                MC(mcSetDevice(e.src));MC(mcStreamSynchronize(streams[e.src]));
            }
            auto end=std::chrono::steady_clock::now();
            if(i)times.push_back(std::chrono::duration<double,std::micro>(end-begin).count());
        }
        for(auto e:edges) {
            MC(mcSetDevice(e.dst));
            for(size_t offset : {size_t(0),bytes/2,bytes-1}) {
                auto got=download(dst[e.dst]+offset,1);
                if(got[0]!=e.src+1){std::fprintf(stderr,"P2P %d -> %d data mismatch\n",e.src,e.dst);std::exit(3);}
            }
        }
        size_t total=edges.size()*bytes*copies;
        std::printf("\"edges\":[");
        for(size_t i=0;i<edges.size();++i)std::printf("%s[%d,%d]",i?",":"",edges[i].src,edges[i].dst);
        std::printf("],\"bytes\":%zu,\"bytes_per_copy\":%zu,\"copies_per_edge\":%d,",total,bytes,copies);
        samples(times);return total/(median(times)*1000.);
    }
    ~Peers(){for(size_t d=0;d<src.size();++d){MC(mcSetDevice(d));MC(mcStreamDestroy(streams[d]));MC(mcFree(src[d]));MC(mcFree(dst[d]));}}
};
void run_peers(int n) {
    Peers p(n);
    std::printf(",\"intra_node_p2p_unidirectional_gbs\":[");
    bool comma=false;
    for(int a=0;a<n;++a) for(int b=0;b<n;++b) if(a!=b) {
        std::printf("%s{\"src\":%d,\"dst\":%d,",comma?",":"",a,b);
        double rate=p.measure({{a,b}});
        std::printf(",\"uni_bw_gbs\":%.8f}",rate);comma=true;
    }
    std::printf("],\"intra_node_p2p_bidirectional_gbs\":[");comma=false;
    for(int a=0;a<n;++a) for(int b=a+1;b<n;++b) {
        std::printf("%s{\"dev_a\":%d,\"dev_b\":%d,",comma?",":"",a,b);
        double rate=p.measure({{a,b},{b,a}});
        std::printf(",\"bidir_sum_bw_gbs\":%.8f}",rate);comma=true;
    }
    std::printf("],\"ring\":{");
    std::vector<Edge> ring;for(int a=0;a<n;++a) ring.push_back({a,(a+1)%n});
    double rate=p.measure(ring);
    std::printf("},\"all_devices_ring_concurrent_agg_bw_gbs\":%.8f",rate);
}
int main(int argc,char** argv) {
    int n;MC(mcGetDeviceCount(&n));MC(mcSetDevice(0));
    mcDeviceProp_t p{};MC(mcGetDeviceProperties(&p,0));compute_units=p.multiProcessorCount;
    std::printf("{\"detected_devices\":%d,\"device\":\"%s\",\"compute_units\":%d,"
                "\"device_ordinal\":0,\"warp_size\":%d,\"kernel_timing\":\"MACA Event single dispatch\","
                "\"copy_timing\":\"host steady_clock enqueue through all stream completions\",\"pci_bus_ids\":[",
                n,p.name,compute_units,p.warpSize);
    for(int d=0;d<n;++d){char bdf[64];MC(mcDeviceGetPCIBusId(bdf,sizeof(bdf),d));std::printf("%s\"%s\"",d?",":"",bdf);}
    std::printf("]");
    const bool p2p_only=argc==2 && std::string(argv[1])=="--p2p";
    const bool compute_only=argc==2 && std::string(argv[1])=="--compute";
    if(!compute_only)run_peers(n);
    if(p2p_only){std::puts("}");return 0;}
    MC(mcSetDevice(0));MC(mcEventCreate(&start));MC(mcEventCreate(&stop));
    sink=allocate<unsigned>(416*threads);counts=allocate<unsigned>(16384);
    input=allocate<float>(4096);output=allocate<float>(compute_units*threads);
    std::vector<float> seed(4096);for(size_t i=0;i<seed.size();++i) seed[i]=float(i%97)/97.;
    MC(mcMemcpy(input,seed.data(),4096*sizeof(float),mcMemcpyHostToDevice));
    std::printf(",\"smem_occupancy_ladder_1kib_256thr\":[");
    for(int kb=0;kb<=64;++kb) {
        int slots=occupancy(residency,kb*1024);unsigned maximum=0;
        for(int i=0;i<3;++i) {
            MC(mcMemset(counts,0,2*sizeof(unsigned)));
            residency<<<compute_units*(slots+2),threads,kb*1024>>>(counts,300000);
            maximum=std::max(maximum,download(counts+1,1)[0]);
        }
        std::printf("%s{\"smem_kib\":%d,\"blocks_per_cu\":%d,\"observed_device_peak_ctas\":%u}",
                    kb?",":"",kb,slots,maximum);
    }
    std::printf("],\"register_granularity_ladder_256thr\":[");
    bool comma=false;reg_point<8>(comma);reg_point<16>(comma);dense_reg_ladder<24>(comma);
    reg_point<88>(comma);reg_point<96>(comma);reg_point<112>(comma);reg_point<128>(comma);reg_point<160>(comma);
    reg_point<192>(comma);reg_point<224>(comma);reg_point<256>(comma);reg_point<288>(comma);
    std::printf("],\"bare_mma_multi_cu_scaling\":{");
    mma_grid<0>("mma_16x16x16_i8");std::printf(",");mma_grid<1>("mma_16x16x16_f16");
    std::printf(",");mma_grid<2>("mma_16x16x16_bf16");
    std::printf("},\"atomic_bucket_sweep_grid104x256\":{\"global_u32\":");atomic_ladder<false>();
    std::printf(",\"shared_u32\":");atomic_ladder<true>();
    MC(mcMemset(counts,0,16384*sizeof(unsigned)));
    std::printf("},\"fixed_occupancy_local_spill_curve\":[");comma=false;
    frame_point<16>(comma);frame_point<64>(comma);frame_point<128>(comma);frame_point<256>(comma);
    frame_point<384>(comma);frame_point<512>(comma);frame_point<768>(comma);
    std::printf("],\"compiler_spill_pressure_curve\":[");comma=false;
    spill_point<128>(comma);spill_point<160>(comma);spill_point<192>(comma);
    spill_point<224>(comma);spill_point<256>(comma);spill_point<288>(comma);
    std::puts("]}");
    MC(mcFree(counts));MC(mcFree(sink));MC(mcFree(input));MC(mcFree(output));
    MC(mcEventDestroy(start));MC(mcEventDestroy(stop));
}

#else
#error "C550 supplement probes require MACA <mc_runtime.h> and __builtin_mxc_mma_16x16x16{i8,f16,bf16} builtins; integer fallback is strictly forbidden."
#endif
