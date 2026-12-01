#include "../include/mini-llama/tensor.h"
#include <cstddef>

// replace static
namespace {}

namespace mini_llama {
Tensor::Tensor(const std::vector<int> &input_shape, float fill)
    : shape(input_shape) {
  int elem_num = 1;
  for (const auto &dim : shape) {
    elem_num *= dim;
  }
  data = std::vector<float>(elem_num, fill);
}
// shape {dim_x , dim_y , dim_z};
// {1,2,3} -> 3 + 2 * dim_z + 1 * dim_y * dim_z
// dim_z left to right (0..n), dim_y : top to down(0..n)
int Tensor::FlatIndex(const std::vector<int> &indices) {
  if (shape.size() != indices.size()) {
    return -1;
  }
  std::size_t flat = 0;
  std::size_t stride = 1;
  for (int i = static_cast<size_t>(shape.size()) - 1; i >= 0; i--) {
    flat += static_cast<size_t>(indices[i]) * stride;
    stride *= static_cast<std::size_t>(shape[i]);
  }
  return flat;
}
// index accessors
float &Tensor::at(const std::vector<int> &indices) {
  return data[FlatIndex(indices)];
}
Tensor MakeTensor1D(int dim_x, float fill) { return Tensor({dim_x}, fill); }
Tensor MakeTensor2D(int dim_x, int dim_y, float fill) {
  return Tensor({dim_x, dim_y}, fill);
}
Tensor MakeTensor3D(int dim_x, int dim_y, int dim_z, float fill) {
  return Tensor({dim_x, dim_y, dim_z}, fill);
}
Tensor MakeTensor4D(int dim_x, int dim_y, int dim_z, int dim_w, float fill) {
  return Tensor({dim_x, dim_y, dim_z, dim_w}, fill);
}
} // namespace mini_llama
