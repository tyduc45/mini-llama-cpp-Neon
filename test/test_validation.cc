#include "mini-llama/validation.h"
#include "test_main.h"

namespace mini_llama {
namespace {
bool CheckPositiveValues() {
  using validation::PositiveFloat;
  using validation::PositiveInt;
  const auto max = std::numeric_limits<int>::max();
  MINI_LLAMA_ASSERT_EQ(PositiveInt(max, "count"), max);
  MINI_LLAMA_ASSERT_THROWS_WITH(PositiveInt(0, "count"), std::runtime_error,
                                "count");
  MINI_LLAMA_ASSERT_THROWS_WITH(PositiveInt(uint64_t{1} + max, "count"),
                                std::runtime_error, "count");
  MINI_LLAMA_ASSERT_EQ(PositiveFloat(0.5f, "scale"), 0.5f);
  for (float v : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                  std::numeric_limits<float>::quiet_NaN()}) {
    MINI_LLAMA_ASSERT_THROWS_WITH(PositiveFloat(v, "scale"), std::runtime_error,
                                  "scale");
  }
  MINI_LLAMA_ASSERT_TRUE(validation::IsNonnegativeFinite(0.0f));
  MINI_LLAMA_ASSERT_THROWS_WITH(validation::CheckedProduct(UINT64_MAX, 2),
                                std::runtime_error, "dimensions");
  return true;
}

struct ValidationTests {
  ValidationTests() {
    RegistryTest("validation_positive_values", CheckPositiveValues);
  }
} validation_tests;
}  // namespace
}  // namespace mini_llama
