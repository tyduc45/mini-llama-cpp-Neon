#include "test_main.h"
#include "test_names.h"

#include <stdexcept>
#include <string>

namespace {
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
} // namespace
