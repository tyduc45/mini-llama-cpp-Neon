#include <cuda_fp16.h>

#include "../kernels/linear.cuh"
#include "../kernels/read_row.cuh"
#include "../../../include/mini-llama/quantized_block.h"

namespace mini_llama::cuda {

struct Q80 {
  using Block = BlockQ80;
  static constexpr int kElements = Block::kElements;

  __device__ static float Decode(const Block* row, int i) {
    const Block& block = row[i / kElements];
    const float scale = __half2float(__ushort_as_half(block.scale));
    return scale * block.weights[i % kElements];
  }
};

QuantOps MakeOps_q8_0() {
  return {GgmlType::kQ8_0, LaunchLinear<Q80>, LaunchReadRow<Q80>};
}

}  // namespace mini_llama::cuda
