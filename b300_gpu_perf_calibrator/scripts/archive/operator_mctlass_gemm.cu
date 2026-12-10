// Instantiate one BF16 projection with the SDK's native grouped-GEMM components.
// A one-member group preserves the row-major A, column-major B and row-major
// output contract. The SDK specializes this TN panel into four spatial slices.
#include <mc_runtime.h>
#include <mctlass/frontend_op/mctlass_gemm_activation.h>

using Element = mctlass::bfloat16_t;
using Row = mctlass::layout::RowMajor;
using Column = mctlass::layout::ColumnMajor;
using Shape = mctlass::gemm::GemmCoord;

template<int M, int N, int K, int WaveM, int WaveN, int Stages>
using Panel = GemmGroupConfig<
    Element, Row, Element, Column, Element, Row, float, mctlass::arch::Sm80,
    mctlass::gemm::GemmShape<M, N, K>, mctlass::gemm::GemmShape<WaveM, WaveN, K>,
    mctlass::gemm::GemmShape<16, 16, 16>, Stages, 8, 8, 64,
    mctlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle, Activation::None>;

template<typename Config>
int launch_panel(void* dimensions, void* device_ptrs, void* strides, int m, int n, int k, mcStream_t stream) {
    using Gemm = typename Config::GemmGroup;
    auto* sizes = static_cast<Shape*>(dimensions);
    auto** ptr = static_cast<Element**>(device_ptrs);
    auto* ld = static_cast<int64_t*>(strides);
    Shape host_size(m, n, k);
    typename Config::EpilogueOutputOp::Params multiply(1.f, 0.f);
    typename Gemm::Arguments args(sizes, 1, 1, multiply, ptr, ptr + 1, ptr + 2, ptr + 2,
                                  ld, ld + 1, ld + 2, ld + 2, &host_size);
    Gemm kernel;
    auto status = kernel.initialize(args, nullptr, stream);
    if (status == mctlass::Status::kSuccess) status = kernel.run(stream);
    return static_cast<int>(status);
}

using TnPanel = Panel<128, 128, 128, 64, 64, 2>;
extern "C" int launch_tn_panel(void* dims, void* ptrs, void* ld, int m, int n, int k, mcStream_t stream) {
    return launch_panel<TnPanel>(dims, ptrs, ld, m, n, k, stream);
}
