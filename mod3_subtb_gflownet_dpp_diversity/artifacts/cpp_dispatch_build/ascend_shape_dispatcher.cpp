#include <cstdint>

// Slot 0: cand_id=261, dsl=AscendC_RegBase, tile=(16,32,64), split_k=1, pad=1, mc2=1
// Slot 1: cand_id=89, dsl=AscendC_RegBase, tile=(16,16,64), split_k=4, pad=1, mc2=0
// Slot 2: cand_id=124, dsl=AscendC_RegBase, tile=(128,32,16), split_k=1, pad=1, mc2=1
// Slot 3: cand_id=205, dsl=CATLASS, tile=(256,16,32), split_k=1, pad=0, mc2=1
namespace ascend_cais {

static constexpr int32_t kShapeSlotLUT[20] = { 0, 1, 0, 0, 3, 1, 0, 3, 3, 1, 0, 3, 3, 1, 2, 3, 3, 1, 2, 3 };

extern "C" int32_t dispatch_cann_shape_id(int32_t shape_id) noexcept {
    if (shape_id < 0 || shape_id >= 20) {
        return 0;
    }
    return kShapeSlotLUT[shape_id];
}

extern "C" int32_t dispatch_by_descriptor(
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t has_ragged_tail,
    int32_t has_mc2_comm
) noexcept {
    int32_t scale_bin = 0;
    const int64_t mn = static_cast<int64_t>(M) * static_cast<int64_t>(N);
    if (mn >= 16000000LL) scale_bin = 4;
    else if (mn >= 2000000LL) scale_bin = 3;
    else if (mn >= 250000LL) scale_bin = 2;
    else if (mn >= 32768LL) scale_bin = 1;
    else scale_bin = 0;

    int32_t regime_bin = 0;
    if (has_ragged_tail != 0) regime_bin = 2;
    else if (has_mc2_comm != 0) regime_bin = 3;
    else if (M * 8 <= N && K >= 256) regime_bin = 1;
    else regime_bin = 0;

    return kShapeSlotLUT[scale_bin * 4 + regime_bin];
}

}  // namespace ascend_cais
