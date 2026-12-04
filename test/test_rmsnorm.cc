#include "test_main.h"
#include "test_names.h"

namespace {
bool CheckRmsNorm(const std::vector<float> &input,
                  const std::vector<float> &weights, float eps,
                  const std::vector<float> &expected) {
  const std::vector<int> shape = {static_cast<int>(input.size())};
  Tensor x(shape);
  x.data = input;
  Tensor weight(shape);
  weight.data = weights;

  const Tensor result = mini_llama::RmsNorm(x, weight, eps);
  MINI_LLAMA_ASSERT_EQ(result.shape, shape);
  MINI_LLAMA_ASSERT_EQ(result.data.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    MINI_LLAMA_ASSERT_TRUE(std::isfinite(result.data[i]));
    MINI_LLAMA_ASSERT_NEAR(result.data[i], expected[i], 1e-6f);
  }
  return true;
}

struct RmsNormTests {
  RmsNormTests() {
    RegistryTest("rmsnorm_weighted_vector", [] {
      return CheckRmsNorm({-2, 2, -2}, {3, 0, -1}, 0, {-3, 0, 1});
    });
    RegistryTest("rmsnorm_fractional_input", [] {
      return CheckRmsNorm({0.5f, -0.5f}, {1, 1}, 0, {1, -1});
    });
    RegistryTest("rmsnorm_epsilon", [] {
      return CheckRmsNorm({1, -1}, {1, 1}, 3, {0.5f, -0.5f});
    });
    RegistryTest("rmsnorm_zero_input", [] {
      return CheckRmsNorm({0, 0}, {2, -3}, 1e-5f, {0, 0});
    });
  }
} rmsnorm_tests;
} // namespace
