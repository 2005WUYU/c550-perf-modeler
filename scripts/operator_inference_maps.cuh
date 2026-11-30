enum class InferenceMap { GuidanceBlend, GeGlu, ChannelDequant, HeadJoin, EmbeddingBias };

template<InferenceMap Op, int M, int N, int Rows, int Cols, int Threads, int V, bool Flat, int LeftWidth>
__global__ void inference_map(const void* a, const void* b, const void* c, float* output) {
    constexpr int row_packs = (N + V - 1) / V;
    constexpr int tile_packs = (Cols + V - 1) / V;
    constexpr int tiles_per_row = (N + Cols - 1) / Cols;
    const int first_row = blockIdx.x / tiles_per_row * Rows;
    const int first_col = blockIdx.x % tiles_per_row * Cols;
    const float* first = static_cast<const float*>(a);
    const float* second = static_cast<const float*>(b);
    const float* channel = static_cast<const float*>(c);
    for (int pack = threadIdx.x; pack < (Flat ? Threads : Rows * tile_packs); pack += Threads) {
        int flat_pack = blockIdx.x * Threads + pack;
        int row = Flat ? flat_pack / row_packs : first_row + pack / tile_packs;
        int col = Flat ? flat_pack % row_packs * V : first_col + (pack % tile_packs) * V;
        int count = min(V, Flat ? N-col : min(N-col, first_col+Cols-col));
        if (row >= M || count <= 0) continue;
        int start = row*N+col;
        Pack<V> result{};
        if constexpr (Op == InferenceMap::HeadJoin) {
            for (int j = 0; j < count; ++j) {
                int i = col+j;
                result.value[j] = i < LeftWidth ? first[row*LeftWidth+i] : second[row*(N-LeftWidth)+i-LeftWidth];
            }
        } else if constexpr (Op == InferenceMap::EmbeddingBias) {
            int64_t index = static_cast<const int64_t*>(b)[row];
            auto entry = read_pack<V>(first + index*N+col, count);
            auto bias = read_pack<V>(channel+col, count);
            for (int j = 0; j < count; ++j) result.value[j] = entry.value[j] + bias.value[j];
        } else if constexpr (Op == InferenceMap::ChannelDequant) {
            auto zero = read_pack<V>(second+col, count);
            auto scale = read_pack<V>(channel+col, count);
            for (int j = 0; j < count; ++j)
                result.value[j] = (static_cast<float>(static_cast<const int8_t*>(a)[start+j])-zero.value[j])*scale.value[j];
        } else {
            auto lhs = read_pack<V>(first+start, count);
            auto rhs = read_pack<V>(second+start, count);
            for (int j = 0; j < count; ++j) {
                float x = lhs.value[j], g = rhs.value[j];
                if constexpr (Op == InferenceMap::GuidanceBlend) result.value[j] = x + (g-x)*6.5f;
                else result.value[j] = x*(0.5f*g*(1.0f+tanhf(0.7978845608028654f*(g+0.044715f*g*g*g))));
            }
        }
        if (count == V && reinterpret_cast<uintptr_t>(output+start) % alignof(Pack<V>) == 0)
            *reinterpret_cast<Pack<V>*>(output+start) = result;
        else for (int j = 0; j < count; ++j) output[start+j] = result.value[j];
    }
}
