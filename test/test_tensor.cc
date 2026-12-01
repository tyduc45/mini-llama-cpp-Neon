#include "test_main.h"
#include "test_names.h"
#include <cassert>

bool FlatIndexTest() {
  Tensor t{{1, 2, 3}, 0};
  std::cout << "\n" << t.FlatIndex({1, 2, 3}) << "\n";
  MINI_LLAMA_ASSERT_EQ(t.FlatIndex({1, 2, 3}), 15);
  return true;
}

static struct TensorTestRegistar {
  TensorTestRegistar() { RegistryTest("test_flat_index", FlatIndexTest); }
} tensor_test_registar;