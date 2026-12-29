#include "../include/mini-llama/tensor.h"

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace mini_llama {
namespace {

std::string ShapeString(const std::vector<int>& shape) {
  std::string result = "[";
  for (std::size_t axis = 0; axis < shape.size(); ++axis) {
    if (axis > 0) {
      result += ", ";
    }
    result += std::to_string(shape[axis]);
  }
  return result + "]";
}

std::size_t CheckedElementCount(const Tensor& tensor, const char* caller) {
  std::size_t count = 1;
  for (std::size_t axis = 0; axis < tensor.shape.size(); ++axis) {
    const int dim = tensor.shape[axis];
    if (dim <= 0) {
      throw std::runtime_error(std::string(caller) + ": dimension at axis " +
                               std::to_string(axis) +
                               " must be positive, got " + std::to_string(dim) +
                               " in shape " + ShapeString(tensor.shape));
    }
    if (count > tensor.data.max_size() / static_cast<std::size_t>(dim)) {
      throw std::runtime_error(std::string(caller) +
                               ": shape exceeds maximum element count for " +
                               ShapeString(tensor.shape));
    }
    count *= static_cast<std::size_t>(dim);
  }
  return count;
}

std::size_t CheckedIndex(const Tensor& tensor, const int* indices,
                         std::size_t rank, const char* caller) {
  if (rank != tensor.shape.size()) {
    throw std::runtime_error(std::string(caller) + ": index count " +
                             std::to_string(rank) + ", expected " +
                             std::to_string(tensor.shape.size()) +
                             " for shape " + ShapeString(tensor.shape));
  }
  tensor.ValidateStorage(caller);

  std::size_t flat = 0;
  for (std::size_t axis = 0; axis < rank; ++axis) {
    const int dim = tensor.shape[axis];
    const int index = indices[axis];
    if (index < 0 || index >= dim) {
      throw std::out_of_range(
          std::string(caller) + ": index " + std::to_string(index) +
          " out of range for axis " + std::to_string(axis) + " with size " +
          std::to_string(dim) + " in shape " + ShapeString(tensor.shape));
    }
    flat =
        flat * static_cast<std::size_t>(dim) + static_cast<std::size_t>(index);
  }
  return flat;
}

std::size_t CheckedIndex(const Tensor& tensor,
                         std::initializer_list<int> indices,
                         const char* caller) {
  return CheckedIndex(tensor, indices.begin(), indices.size(), caller);
}

}  // namespace

Tensor::Tensor(const std::vector<int>& input_shape, float fill)
    : shape(input_shape) {
  data.resize(CheckedElementCount(*this, "Tensor constructor"), fill);
}

std::size_t Tensor::FlatIndex(const std::vector<int>& indices) const {
  return CheckedIndex(*this, indices.data(), indices.size(),
                      "Tensor::FlatIndex");
}

void Tensor::ValidateStorage(const char* caller) const {
  if (!caller) {
    caller = "Tensor";
  }
  const std::size_t count = CheckedElementCount(*this, caller);
  if (count != data.size()) {
    throw std::runtime_error(
        std::string(caller) + ": shape " + ShapeString(shape) + " requires " +
        std::to_string(count) + " elements, storage contains " +
        std::to_string(data.size()));
  }
}

float& Tensor::at(const std::vector<int>& indices) {
  return data[CheckedIndex(*this, indices.data(), indices.size(),
                           "Tensor::at")];
}

float& Tensor::at1(int i) {
  return data[CheckedIndex(*this, {i}, "Tensor::at1")];
}

float& Tensor::at2(int i, int j) {
  return data[CheckedIndex(*this, {i, j}, "Tensor::at2")];
}

float& Tensor::at3(int i, int j, int k) {
  return data[CheckedIndex(*this, {i, j, k}, "Tensor::at3")];
}

float& Tensor::at4(int i, int j, int k, int w) {
  return data[CheckedIndex(*this, {i, j, k, w}, "Tensor::at4")];
}

float Tensor::at(const std::vector<int>& indices) const {
  return data[CheckedIndex(*this, indices.data(), indices.size(),
                           "Tensor::at")];
}

float Tensor::at1(int i) const {
  return data[CheckedIndex(*this, {i}, "Tensor::at1")];
}

float Tensor::at2(int i, int j) const {
  return data[CheckedIndex(*this, {i, j}, "Tensor::at2")];
}

float Tensor::at3(int i, int j, int k) const {
  return data[CheckedIndex(*this, {i, j, k}, "Tensor::at3")];
}

float Tensor::at4(int i, int j, int k, int w) const {
  return data[CheckedIndex(*this, {i, j, k, w}, "Tensor::at4")];
}

Tensor MakeTensor1D(int i, float fill) { return Tensor({i}, fill); }
Tensor MakeTensor2D(int i, int j, float fill) { return Tensor({i, j}, fill); }
Tensor MakeTensor3D(int i, int j, int k, float fill) {
  return Tensor({i, j, k}, fill);
}
Tensor MakeTensor4D(int i, int j, int k, int w, float fill) {
  return Tensor({i, j, k, w}, fill);
}
}  // namespace mini_llama
