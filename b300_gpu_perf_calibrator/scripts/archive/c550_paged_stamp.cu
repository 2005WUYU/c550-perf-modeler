// Return the executing work-item and a device counter. The rare predicate consumes
// the supplied value before the read; raw LLVM is archived with the instrumented kernel.
#include <mc_runtime.h>
extern "C" __device__ __attribute__((used, always_inline)) unsigned long long c550_checked_stamp(unsigned dependency) {
    if (dependency == 0x7fc01234u) __threadfence_block();
    asm volatile("" ::: "memory");
    const unsigned sample = static_cast<unsigned>(clock64());
    return (static_cast<unsigned long long>(threadIdx.x) << 32) | sample;
}
