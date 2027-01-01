#include "../kernels/linear.cuh"
#include "../kernels/read_row.cuh"

namespace mini_llama::cuda {

struct F32 {
  using Block = float;
  static constexpr int kElements = 1;

  __device__ static float Decode(const Block* row, int i) { return row[i]; }
};

QuantOps MakeOps_f32() {
  return {GgmlType::kF32, LaunchLinear<F32>, LaunchReadRow<F32>};
}

}  // namespace mini_llama::cuda
