#include "test_main.h"
#include "test_names.h"

namespace {
bool CheckProjection(const std::vector<int> &input_shape,
                     const std::vector<int> &output_shape) {
  Tensor x(input_shape);
  x.data = {1, 2, 3};
  Tensor weight({2, 3});
  weight.data = {4, 5, 6, -1, 0, 1};

  const Tensor result = mini_llama::Linear(x, weight);
  const std::vector<float> expected = {32, 2};
  MINI_LLAMA_ASSERT_EQ(result.shape, output_shape);
  MINI_LLAMA_ASSERT_EQ(result.data, expected);
  return true;
}

struct LinearTests {
  LinearTests() {
    RegistryTest("linear_vector", [] { return CheckProjection({3}, {2}); });
    RegistryTest("linear_single_row",
                 [] { return CheckProjection({1, 3}, {1, 2}); });
  }
} linear_tests;
} // namespace
