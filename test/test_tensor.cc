#include "test_main.h"
#include "test_names.h"
#include <limits>
#include <stdexcept>
#include <string>

namespace {
template <typename Exception, typename Function>
bool ThrowsWith(Function call, const std::string &expected_message) {
  try {
    call();
  } catch (const Exception &error) {
    MINI_LLAMA_ASSERT_TRUE(std::string(error.what()).find(expected_message) !=
                           std::string::npos);
    return true;
  } catch (const std::exception &error) {
    MINI_LLAMA_ASSERT_FAIL("unexpected exception: " << error.what());
  }
  MINI_LLAMA_ASSERT_FAIL("expected exception containing " << expected_message);
}
} // namespace

bool FlatIndexTest() {
  Tensor t{{1, 2, 3}, 0};
  MINI_LLAMA_ASSERT_EQ(t.FlatIndex({0, 1, 2}), 5);
  MINI_LLAMA_ASSERT_TRUE(ThrowsWith<std::out_of_range>(
      [&] { t.FlatIndex({1, 2, 3}); }, "index 1 out of range for axis 0"));
  Tensor t1{{2, 3, 4}, 0};
  MINI_LLAMA_ASSERT_EQ(t1.FlatIndex({1, 2, 3}), 23);
  return true;
}

bool AtTest() {
  Tensor tensor({2, 3, 4, 2, 3});
  const Tensor &view = tensor;

  tensor.at({0, 0, 0, 0, 0}) = 1.0f;
  tensor.at({1, 0, 2, 1, 0}) = 2.0f;
  tensor.at({1, 2, 3, 1, 2}) = 3.0f;
  MINI_LLAMA_ASSERT_EQ(tensor.data[0], 1.0f);
  MINI_LLAMA_ASSERT_EQ(tensor.data[87], 2.0f);
  MINI_LLAMA_ASSERT_EQ(tensor.data[143], 3.0f);
  MINI_LLAMA_ASSERT_EQ(view.at({0, 0, 0, 0, 0}), 1.0f);
  MINI_LLAMA_ASSERT_EQ(view.at({1, 0, 2, 1, 0}), 2.0f);
  MINI_LLAMA_ASSERT_EQ(view.at({1, 2, 3, 1, 2}), 3.0f);
  return true;
}

bool At1Test() {
  Tensor tensor({2});
  const Tensor &view = tensor;
  int offset = 0;

  for (int i = 0; i < 2; ++i) {
    const float value = static_cast<float>(offset + 1);
    tensor.at1(i) = value;
    MINI_LLAMA_ASSERT_EQ(tensor.data[offset], value);
    MINI_LLAMA_ASSERT_EQ(view.at1(i), value);
    ++offset;
  }
  return true;
}

bool At2Test() {
  Tensor tensor({2, 3});
  const Tensor &view = tensor;
  int offset = 0;

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      const float value = static_cast<float>(offset + 1);
      tensor.at2(i, j) = value;
      MINI_LLAMA_ASSERT_EQ(tensor.data[offset], value);
      MINI_LLAMA_ASSERT_EQ(view.at2(i, j), value);
      ++offset;
    }
  }
  return true;
}

bool At3Test() {
  Tensor tensor({2, 3, 4});
  const Tensor &view = tensor;
  int offset = 0;

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 4; ++k) {
        const float value = static_cast<float>(offset + 1);
        tensor.at3(i, j, k) = value;
        MINI_LLAMA_ASSERT_EQ(tensor.data[offset], value);
        MINI_LLAMA_ASSERT_EQ(view.at3(i, j, k), value);
        ++offset;
      }
    }
  }
  return true;
}

bool At4Test() {
  Tensor tensor({2, 3, 4, 5});
  const Tensor &view = tensor;
  int offset = 0;

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 4; ++k) {
        for (int w = 0; w < 5; ++w) {
          const float value = static_cast<float>(offset + 1);
          tensor.at4(i, j, k, w) = value;
          MINI_LLAMA_ASSERT_EQ(tensor.data[offset], value);
          MINI_LLAMA_ASSERT_EQ(view.at4(i, j, k, w), value);
          ++offset;
        }
      }
    }
  }
  return true;
}

bool TensorConstructionContractTest() {
  MINI_LLAMA_ASSERT_TRUE(ThrowsWith<std::runtime_error>(
      [] { Tensor({2, 0}); }, "dimension at axis 1 must be positive, got 0"));
  MINI_LLAMA_ASSERT_TRUE(
      ThrowsWith<std::runtime_error>([] { mini_llama::MakeTensor1D(-2); },
                                     "dimension at axis 0 must be positive"));
  const int large = std::numeric_limits<int>::max();
  MINI_LLAMA_ASSERT_TRUE(ThrowsWith<std::runtime_error>(
      [&] { Tensor({large, large, large}); }, "exceeds maximum element count"));

  const Tensor scalar(std::vector<int>{}, 7.0f);
  MINI_LLAMA_ASSERT_EQ(scalar.at({}), 7.0f);
  return true;
}

bool TensorIndexContractTest() {
  Tensor matrix({2, 3});
  const Tensor &view = matrix;
  MINI_LLAMA_ASSERT_TRUE(ThrowsWith<std::runtime_error>(
      [&] { matrix.FlatIndex({0}); }, "index count 1, expected 2"));
  MINI_LLAMA_ASSERT_TRUE(ThrowsWith<std::runtime_error>(
      [&] { view.at({0, 0, 0}); }, "Tensor::at: index count 3, expected 2"));
  MINI_LLAMA_ASSERT_TRUE(ThrowsWith<std::runtime_error>(
      [&] { matrix.at1(0); }, "Tensor::at1: index count 1, expected 2"));
  MINI_LLAMA_ASSERT_TRUE(ThrowsWith<std::runtime_error>(
      [&] { view.at3(0, 0, 0); }, "Tensor::at3: index count 3, expected 2"));
  MINI_LLAMA_ASSERT_TRUE(ThrowsWith<std::out_of_range>(
      [&] { matrix.at({0, -1}); }, "index -1 out of range for axis 1"));
  MINI_LLAMA_ASSERT_TRUE(ThrowsWith<std::out_of_range>(
      [&] { view.at2(0, 3); }, "index 3 out of range for axis 1 with size 3"));

  Tensor four_dimensional({2, 3, 4, 5});
  MINI_LLAMA_ASSERT_TRUE(
      ThrowsWith<std::out_of_range>([&] { four_dimensional.at4(0, 0, 0, 5); },
                                    "index 5 out of range for axis 3"));
  matrix.data.pop_back();
  MINI_LLAMA_ASSERT_TRUE(ThrowsWith<std::runtime_error>(
      [&] { matrix.at2(1, 2); }, "requires 6 elements, storage contains 5"));
  return true;
}

static struct TensorTestRegistar {
  TensorTestRegistar() {
    RegistryTest("test_flat_index", FlatIndexTest);
    RegistryTest("test_at", AtTest);
    RegistryTest("test_at1", At1Test);
    RegistryTest("test_at2", At2Test);
    RegistryTest("test_at3", At3Test);
    RegistryTest("test_at4", At4Test);
    RegistryTest("test_tensor_construction_contract",
                 TensorConstructionContractTest);
    RegistryTest("test_tensor_index_contract", TensorIndexContractTest);
  }
} tensor_test_registar;
