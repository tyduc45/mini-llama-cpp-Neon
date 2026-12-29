#ifndef INCLUDE_MINI_LLAMA_TENSOR_H
#define INCLUDE_MINI_LLAMA_TENSOR_H

#include <cstddef>
#include <vector>

namespace mini_llama {
// tensor for f32
struct Tensor {
  std::vector<float> data;
  std::vector<int> shape;

  Tensor() = default;
  explicit Tensor(const std::vector<int>& input_shape, float fill = 0.0f);

  // total number of elements
  std::size_t size() const { return data.size(); }
  std::size_t totalElemNum() const { return data.size(); }
  void ValidateStorage(const char* caller) const;

  std::size_t FlatIndex(const std::vector<int>& indices) const;

  int num_dims() const { return shape.size(); }

  // index accessors
  float& at(const std::vector<int>& indices);
  float& at1(int i);
  float& at2(int i, int j);
  float& at3(int i, int j, int k);
  float& at4(int i, int j, int k, int w);

  float at(const std::vector<int>& indices) const;
  float at1(int i) const;
  float at2(int i, int j) const;
  float at3(int i, int j, int k) const;
  float at4(int i, int j, int k, int w) const;
};
Tensor MakeTensor1D(int i, float fill = 0.0);
Tensor MakeTensor2D(int i, int j, float fill = 0.0f);
Tensor MakeTensor3D(int i, int j, int k, float fill = 0.0f);
Tensor MakeTensor4D(int i, int j, int k, int w, float fill = 0.0f);
}  // namespace mini_llama
#endif
