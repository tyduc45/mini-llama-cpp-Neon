#include "test_main.h"
#include "test_names.h"

#include <stdexcept>
#include <string>

namespace {
bool CheckValues(const Tensor &result, const std::vector<int> &shape,
                 const std::vector<float> &expected) {
  MINI_LLAMA_ASSERT_EQ(result.shape, shape);
  MINI_LLAMA_ASSERT_EQ(result.data.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    MINI_LLAMA_ASSERT_TRUE(std::isfinite(result.data[i]));
    MINI_LLAMA_ASSERT_NEAR(result.data[i], expected[i], 1e-6f);
  }
  return true;
}

bool CheckProduct(const Tensor &a, const Tensor &b, const Tensor &expected) {
  try {
    const Tensor actual = Matmul(a, b);
    MINI_LLAMA_ASSERT_EQ(actual.shape, expected.shape);
    MINI_LLAMA_ASSERT_EQ(actual.data, expected.data);
  } catch (const std::exception &error) {
    MINI_LLAMA_ASSERT_FAIL("valid Matmul threw: " << error.what());
  }
  return true;
}

bool ThreadedProduct() {
  Tensor b({3, 2});
  b.data = {1, -2, 0, 3, 4, 1};
  for (int rows : {1, 37}) {
    Tensor a({rows, 3});
    for (int i = 0; i < rows; ++i) {
      a.at2(i, 0) = i;
      a.at2(i, 1) = i + 1;
      a.at2(i, 2) = -1;
    }
    const Tensor expected = MatmulNaive(a, b);
    const Tensor actual = MatmulThreaded(a, b);
    MINI_LLAMA_ASSERT_EQ(actual.shape, expected.shape);
    MINI_LLAMA_ASSERT_EQ(actual.data, expected.data);
  }
  return true;
}

bool ThreadedSquareProduct() {
  Tensor a({2, 2});
  a.data = {1, 2, 3, 4};
  Tensor b({2, 2});
  b.data = {0, 1, 1, 0};
  return CheckValues(MatmulThreaded(a, b), {2, 2}, {2, 1, 4, 3});
}

bool ThreadedWideProduct() {
  Tensor a({1, 3});
  a.data = {1, -2, 0.5f};
  Tensor b({3, 4096});
  for (int j = 0; j < b.shape[1]; ++j) {
    b.at2(0, j) = j;
    b.at2(1, j) = 1;
    b.at2(2, j) = j % 7;
  }
  const Tensor expected = MatmulNaive(a, b);
  return CheckValues(MatmulThreaded(a, b), expected.shape, expected.data);
}

bool RectangularProduct() {
  Tensor a({2, 3});
  a.data = {1, 2, 3, -1, 0, 2};
  Tensor b({3, 4});
  b.data = {1, 2, 0, -1, 0, 1, 3, 2, 2, -1, 1, 0};
  Tensor expected({2, 4});
  expected.data = {7, 1, 9, 3, 3, -4, 2, 1};
  return CheckProduct(a, b, expected);
}

bool RowTimesColumn() {
  Tensor row({1, 3});
  row.data = {0.5f, -2.0f, 1.5f};
  Tensor column({3, 1});
  column.data = {2, 3, -1};
  return CheckProduct(row, column, Tensor({1, 1}, -6.5f));
}

bool ColumnTimesRow() {
  Tensor column({2, 1});
  column.data = {0, -2};
  Tensor row({1, 3});
  row.data = {1, -3, 0.5f};
  Tensor expected({2, 3});
  expected.data = {0, 0, 0, -2, 6, -1};
  return CheckProduct(column, row, expected);
}

bool RejectsInvalidShapes(const Tensor &a, const Tensor &b,
                          const char *message) {
  try {
    Matmul(a, b);
  } catch (const std::runtime_error &error) {
    MINI_LLAMA_ASSERT_TRUE(std::string(error.what()).find(message) !=
                           std::string::npos);
    return true;
  } catch (const std::exception &error) {
    MINI_LLAMA_ASSERT_FAIL("expected shape error, got: " << error.what());
  }
  MINI_LLAMA_ASSERT_FAIL("Matmul accepted incompatible shapes");
}

bool MismatchedInnerDimensions() {
  return RejectsInvalidShapes(
      Tensor({2, 3}), Tensor({4, 2}),
      "left column count 3 must match right row count 4");
}

bool InvalidLeftRank() {
  return RejectsInvalidShapes(Tensor({2, 3, 1}), Tensor({3, 2}),
                              "Matmul left input: expected rank 2, got 3");
}

bool InvalidRightRank() {
  return RejectsInvalidShapes(Tensor({2, 3}), Tensor({3, 2, 1}),
                              "Matmul right input: expected rank 2, got 3");
}

bool MissingAxes() {
  return RejectsInvalidShapes(Tensor{}, Tensor({1, 1}),
                              "Matmul left input: expected rank 2, got 0") &&
         RejectsInvalidShapes(Tensor({1, 1}), Tensor({1}),
                              "Matmul right input: expected rank 2, got 1");
}

bool InvalidDimension() {
  Tensor a({2, 3});
  a.shape[1] = 0;
  return RejectsInvalidShapes(
      a, Tensor({3, 1}),
      "Matmul left input: dimension at axis 1 must be positive");
}

bool InvalidStorage() {
  Tensor b({3, 1});
  b.data.pop_back();
  return RejectsInvalidShapes(
      Tensor({2, 3}), b,
      "Matmul right input: shape [3, 1] requires 3 elements");
}

struct MatmulTests {
  MatmulTests() {
    RegistryTest("matmul_threaded", ThreadedProduct);
    RegistryTest("matmul_threaded_square", ThreadedSquareProduct);
    RegistryTest("matmul_threaded_wide", ThreadedWideProduct);
    RegistryTest("matmul_rectangular", RectangularProduct);
    RegistryTest("matmul_row_times_column", RowTimesColumn);
    RegistryTest("matmul_column_times_row", ColumnTimesRow);
    RegistryTest("matmul_mismatched_inner_dimensions",
                 MismatchedInnerDimensions);
    RegistryTest("matmul_invalid_left_rank", InvalidLeftRank);
    RegistryTest("matmul_invalid_right_rank", InvalidRightRank);
    RegistryTest("matmul_missing_axes", MissingAxes);
    RegistryTest("matmul_invalid_dimension", InvalidDimension);
    RegistryTest("matmul_invalid_storage", InvalidStorage);
  }
} matmul_tests;

bool CheckProjection(const std::vector<int> &input_shape,
                     const std::vector<int> &output_shape) {
  Tensor x(input_shape);
  x.data = {1, 2, 3};
  Tensor weight({2, 3});
  weight.data = {4, 5, 6, -1, 0, 1};

  const Tensor result = Linear(x, weight);
  const std::vector<float> expected = {32, 2};
  MINI_LLAMA_ASSERT_EQ(result.shape, output_shape);
  MINI_LLAMA_ASSERT_EQ(result.data, expected);
  return true;
}

bool ThreadedProjection(const std::vector<int> &shape) {
  Tensor x(shape);
  x.data = {0.5f, -2, 3};
  for (int outputs : {1, 37, 4096}) {
    Tensor weight({outputs, 3});
    for (int j = 0; j < outputs; ++j) {
      weight.at2(j, 0) = j;
      weight.at2(j, 1) = j % 5;
      weight.at2(j, 2) = -1;
    }
    const Tensor expected = LinearNaive(x, weight);
    const Tensor actual = LinearThreaded(x, weight);
    if (!CheckValues(actual, expected.shape, expected.data)) {
      return false;
    }
  }
  return true;
}

bool SimdBoundaries(Tensor (*linear)(const Tensor &, const Tensor &)) {
  for (int k : {1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 32, 33}) {
    for (int n : {1, 37, 4097}) {
      Tensor weight({n, k});
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < k; ++i) {
          weight.data[j * k + i] = ((j * 13 + i * 7) % 101 - 50) / 16.0f;
        }
      }
      for (const std::vector<int> &shape : {std::vector<int>{k}, {1, k}}) {
        Tensor x(shape);
        for (int i = 0; i < k; ++i) {
          x.data[i] = ((i * 5) % 17 - 8) / 8.0f;
        }
        const Tensor expected = LinearNaive(x, weight);
        const Tensor actual = linear(x, weight);
        if (actual.shape != expected.shape || actual.data != expected.data) {
          MINI_LLAMA_ASSERT_FAIL("k=" << k << " n=" << n << " rank=" << shape.size());
        }
      }
    }
  }
  return true;
}

bool SimdLongProjection() {
  constexpr int k = 1025;
  constexpr int n = 37;
  Tensor x({1, k});
  Tensor weight({n, k});
  std::vector<float> expected(n);
  for (int i = 0; i < k; ++i) {
    x.data[i] = ((i * 17) % 113 - 56) / 127.0f;
  }
  for (int j = 0; j < n; ++j) {
    double sum = 0;
    for (int i = 0; i < k; ++i) {
      float &w = weight.data[j * k + i];
      w = ((i * (j + 3) + j) % 97 - 48) / 101.0f;
      sum += static_cast<double>(x.data[i]) * w;
    }
    expected[j] = static_cast<float>(sum);
  }
  const Tensor simd = LinearDispatch(x, weight, MatmulMode::kSimd);
  const Tensor threaded = LinearDispatch(x, weight, MatmulMode::kThreadedSimd);
  MINI_LLAMA_ASSERT_EQ(simd.shape, std::vector<int>({1, n}));
  MINI_LLAMA_ASSERT_EQ(simd.data.size(), expected.size());
  MINI_LLAMA_ASSERT_EQ(threaded.shape, simd.shape);
  MINI_LLAMA_ASSERT_EQ(threaded.data, simd.data);
  for (int j = 0; j < n; ++j) {
    MINI_LLAMA_ASSERT_TRUE(std::isfinite(simd.data[j]));
    MINI_LLAMA_ASSERT_NEAR(simd.data[j], expected[j], 1e-5f * (1 + std::fabs(expected[j])));
  }
  return true;
}

bool MatmulSimdFallback() {
  Tensor a({3, 9});
  Tensor b({9, 5});
  for (int i = 0; i < 3 * 9; ++i) {
    a.data[i] = i - 13;
  }
  for (int i = 0; i < 9 * 5; ++i) {
    b.data[i] = i % 11 - 5;
  }
  const Tensor expected = MatmulNaive(a, b);
  for (auto mode : {MatmulMode::kSimd, MatmulMode::kThreadedSimd}) {
    const Tensor result = MatmulDispatch(a, b, mode);
    MINI_LLAMA_ASSERT_TRUE(CheckValues(result, expected.shape, expected.data));
  }
  return true;
}

struct SimdTests {
  SimdTests() {
    RegistryTest("linear_simd_boundaries", [] {
      return SimdBoundaries(LinearSimd);
    });
    RegistryTest("linear_threaded_simd_boundaries", [] {
      return SimdBoundaries(LinearThreadedSimd);
    });
    RegistryTest("linear_simd_long_projection", SimdLongProjection);
    RegistryTest("matmul_simd_fallback", MatmulSimdFallback);
  }
} simd_tests;

struct LinearTests {
  LinearTests() {
    RegistryTest("linear_threaded_vector", [] { return ThreadedProjection({3}); });
    RegistryTest("linear_threaded_single_row", [] { return ThreadedProjection({1, 3}); });
    RegistryTest("linear_vector", [] { return CheckProjection({3}, {2}); });
    RegistryTest("linear_single_row",
                 [] { return CheckProjection({1, 3}, {1, 2}); });
  }
} linear_tests;

bool CheckRmsNorm(const std::vector<float> &input,
                  const std::vector<float> &weights, float eps,
                  const std::vector<float> &expected) {
  const std::vector<int> shape = {static_cast<int>(input.size())};
  Tensor x(shape);
  x.data = input;
  Tensor weight(shape);
  weight.data = weights;

  const Tensor result = RmsNorm(x, weight, eps);
  return CheckValues(result, shape, expected);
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

bool SoftmaxNormalizes() {
  Tensor x({3});
  x.data = {0, std::log(2.0f), std::log(3.0f)};
  return CheckValues(Softmax(x), {3}, {1.0f / 6, 1.0f / 3, 0.5f});
}

bool SoftmaxLargeLogits() {
  const Tensor x({2}, 1000.0f);
  return CheckValues(Softmax(x), {2}, {0.5f, 0.5f});
}

bool SiluSignedInput() {
  Tensor x({3});
  x.data = {-1, 0, 1};
  return CheckValues(Silu(x), {3},
                     {-0.26894142f, 0, 0.73105858f});
}

bool ElementwiseProduct() {
  Tensor a({2, 2});
  a.data = {1.5f, -2, 0, 4};
  Tensor b({2, 2});
  b.data = {2, -3, 5, 0.5f};
  return CheckValues(ElementwiseMul(a, b), {2, 2}, {3, 6, 0, 2});
}

bool SwiGluWeightedGate() {
  Tensor gate({3});
  gate.data = {-1, 0, 1};
  Tensor up({3});
  up.data = {2, 3, -2};
  return CheckValues(SwiGlu(gate, up), {3},
                     {-0.53788284f, 0, -1.46211716f});
}

bool ArgMaxFlatIndex() {
  Tensor x({2, 2});
  x.data = {-4, -3, -1, -2};
  MINI_LLAMA_ASSERT_EQ(ArgMax(x), 2);
  return true;
}

bool RopeLayouts() {
  using mini_llama::Rope;
  using mini_llama::RopeType;
  Tensor q({2, 4});
  Tensor k({1, 4});
  q.data = {1, 0, 0, 0, 0, 1, 0, 0};
  k.data = {0, 0, 1, 0};
  Tensor q_neox = q;
  Tensor k_neox = k;
  Rope(q, k, 0, 16.0f);
  MINI_LLAMA_ASSERT_EQ(q.data, q_neox.data);
  MINI_LLAMA_ASSERT_EQ(k.data, k_neox.data);

  // 两个旋转角分别为 2 和 2 / sqrt(16) = 0.5。
  const float c = std::cos(2.0f), s = std::sin(2.0f);
  const float c2 = std::cos(0.5f), s2 = std::sin(0.5f);
  Rope(q, k, 2, 16.0f);
  Rope(q_neox, k_neox, 2, 16.0f, RopeType::kNeoX);
  return CheckValues(q, {2, 4}, {c, s, 0, 0, -s, c, 0, 0}) &&
         CheckValues(k, {1, 4}, {0, 0, c2, s2}) &&
         CheckValues(q_neox, {2, 4}, {c, 0, s, 0, 0, c2, 0, s2}) &&
         CheckValues(k_neox, {1, 4}, {-s, 0, c, 0});
}

bool RopeInvalidInputs() {
  using mini_llama::Rope;
  Tensor q({2, 4}, 1.0f);
  Tensor k({1, 4});
  Tensor odd_q({2, 3}), odd_k({1, 3});
  MINI_LLAMA_ASSERT_THROWS_WITH(Rope(odd_q, odd_k, 1, 16.0f),
                                std::invalid_argument, "head_dim");
  MINI_LLAMA_ASSERT_THROWS_WITH(Rope(q, odd_k, 1, 16.0f),
                                std::invalid_argument, "head_dim");
  MINI_LLAMA_ASSERT_THROWS_WITH(Rope(q, k, -1, 16.0f), std::out_of_range,
                                "position");
  MINI_LLAMA_ASSERT_THROWS_WITH(Rope(q, k, 1, 0.0f), std::invalid_argument,
                                "theta");
  k.data.pop_back();
  MINI_LLAMA_ASSERT_THROWS_WITH(Rope(q, k, 1, 16.0f), std::runtime_error,
                                "storage");
  MINI_LLAMA_ASSERT_EQ(q.data, std::vector<float>(8, 1.0f));
  return true;
}

struct RemainingOpTests {
  RemainingOpTests() {
    RegistryTest("softmax_normalizes", SoftmaxNormalizes);
    RegistryTest("softmax_large_logits", SoftmaxLargeLogits);
    RegistryTest("silu_signed_input", SiluSignedInput);
    RegistryTest("elementwise_product", ElementwiseProduct);
    RegistryTest("swiglu_weighted_gate", SwiGluWeightedGate);
    RegistryTest("rope_layouts", RopeLayouts);
    RegistryTest("rope_invalid_inputs", RopeInvalidInputs);
    RegistryTest("argmax_flat_index", ArgMaxFlatIndex);
  }
} remaining_op_tests;
} // namespace
