#include "mini-llama/cpu/kv_cache.h"
#include "test_main.h"

#include <stdexcept>
#include <vector>

namespace {

using mini_llama::KVCache;
using mini_llama::Tensor;

bool StorageShape() {
  KVCache cache(2, 8, 3, 4);
  for (const Tensor *t : {&cache.keys, &cache.values}) {
    MINI_LLAMA_ASSERT_EQ(t->shape, std::vector<int>({2, 8, 3, 4}));
    MINI_LLAMA_ASSERT_EQ(t->size(), 2 * 8 * 3 * 4);
    for (float x : t->data) {
      MINI_LLAMA_ASSERT_EQ(x, 0.0f);
    }
  }
  return true;
}

bool WriteAndReadHeads() {
  KVCache cache(2, 4, 2, 3);
  Tensor k({2, 3});
  Tensor v({2, 3});
  k.data = {1, 2, 3, 4, 5, 6};
  v.data = {100, 101, 102, 103, 104, 105};
  cache.Write(1, 2, k, v);

  for (int head = 0; head < 2; ++head) {
    const float *key = cache.KeyPtr(1, 2, head);
    const float *value = cache.ValuePtr(1, 2, head);
    MINI_LLAMA_ASSERT_EQ(key, &cache.keys.at4(1, 2, head, 0));
    MINI_LLAMA_ASSERT_EQ(value, &cache.values.at4(1, 2, head, 0));
    for (int i = 0; i < 3; ++i) {
      MINI_LLAMA_ASSERT_EQ(key[i], k.at2(head, i));
      MINI_LLAMA_ASSERT_EQ(value[i], v.at2(head, i));
    }
  }
  return true;
}

bool WritePreservesOtherPositions() {
  KVCache cache(2, 3, 1, 2);
  Tensor k({1, 2});
  Tensor v({1, 2});
  k.data = {7, 8};
  v.data = {9, 10};
  cache.Write(0, 1, k, v);
  cache.Write(1, 1, k, v);
  cache.Write(1, 2, k, v);
  cache.Write(1, 1, v, k);

  for (int i = 0; i < 2; ++i) {
    MINI_LLAMA_ASSERT_EQ(cache.KeyPtr(0, 0, 0)[i], 0.0f);
    MINI_LLAMA_ASSERT_EQ(cache.ValuePtr(0, 2, 0)[i], 0.0f);
    MINI_LLAMA_ASSERT_EQ(cache.KeyPtr(0, 1, 0)[i], k.at2(0, i));
    MINI_LLAMA_ASSERT_EQ(cache.ValuePtr(0, 1, 0)[i], v.at2(0, i));
    MINI_LLAMA_ASSERT_EQ(cache.KeyPtr(1, 1, 0)[i], v.at2(0, i));
    MINI_LLAMA_ASSERT_EQ(cache.ValuePtr(1, 1, 0)[i], k.at2(0, i));
    MINI_LLAMA_ASSERT_EQ(cache.KeyPtr(1, 2, 0)[i], k.at2(0, i));
    MINI_LLAMA_ASSERT_EQ(cache.ValuePtr(1, 2, 0)[i], v.at2(0, i));
  }
  return true;
}

bool GrowPreservesEachLayer() {
  KVCache cache(2, 2, 2, 3);
  for (int layer = 0; layer < 2; ++layer) {
    for (int pos = 0; pos < 2; ++pos) {
      const float x = 1 + layer * 2 + pos;
      cache.Write(layer, pos, Tensor({2, 3}, x), Tensor({2, 3}, -x));
    }
  }
  cache.Reserve(5);
  cache.Reserve(3);
  MINI_LLAMA_ASSERT_EQ(cache.capacity(), 5);
  for (int layer = 0; layer < 2; ++layer) {
    for (int pos = 0; pos < 5; ++pos) {
      const float x = pos < 2 ? 1 + layer * 2 + pos : 0;
      MINI_LLAMA_ASSERT_EQ(cache.KeyPtr(layer, pos, 1)[2], x);
      MINI_LLAMA_ASSERT_EQ(cache.ValuePtr(layer, pos, 0)[0], -x);
    }
  }
  return true;
}

bool RejectBadIndices() {
  KVCache cache(1, 2, 1, 2);
  Tensor t({1, 2});
  for (int layer : {-1, 1}) {
    MINI_LLAMA_ASSERT_THROWS_WITH(cache.Write(layer, 0, t, t),
                                  std::out_of_range, "out of range");
  }
  for (int pos : {-1, 2}) {
    MINI_LLAMA_ASSERT_THROWS_WITH(cache.Write(0, pos, t, t),
                                  std::out_of_range, "out of range");
  }
  for (auto read : {&KVCache::KeyPtr, &KVCache::ValuePtr}) {
    for (int index : {-1, 1}) {
      MINI_LLAMA_ASSERT_THROWS_WITH((cache.*read)(index, 0, 0),
                                    std::out_of_range, "out of range");
      MINI_LLAMA_ASSERT_THROWS_WITH((cache.*read)(0, 0, index),
                                    std::out_of_range, "out of range");
    }
    for (int pos : {-1, 2}) {
      MINI_LLAMA_ASSERT_THROWS_WITH((cache.*read)(0, pos, 0),
                                    std::out_of_range, "out of range");
    }
  }
  return true;
}

bool RejectBadTensorShapes() {
  KVCache cache(1, 2, 1, 2);
  Tensor good({1, 2}, 1.0f);
  for (const auto &bad : {Tensor({1, 1, 2}), Tensor({2, 2}), Tensor({1, 3})}) {
    MINI_LLAMA_ASSERT_THROWS_WITH(cache.Write(0, 0, bad, good),
                                  std::out_of_range, "head_dim");
    MINI_LLAMA_ASSERT_THROWS_WITH(cache.Write(0, 0, good, bad),
                                  std::out_of_range, "head_dim");
    MINI_LLAMA_ASSERT_THROWS_WITH(cache.Write(0, 0, bad, bad),
                                  std::out_of_range, "head_dim");
  }
  MINI_LLAMA_ASSERT_EQ(cache.keys.at4(0, 0, 0, 0), 0.0f);
  return true;
}

bool RejectInvalidStorage() {
  KVCache cache(1, 2, 1, 2);
  Tensor k({1, 2}, 1.0f);
  Tensor v({1, 2}, 2.0f);
  cache.Write(0, 1, k, v);
  v.data.pop_back();
  MINI_LLAMA_ASSERT_THROWS_WITH(cache.Write(0, 1, Tensor({1, 2}), v),
                                std::runtime_error, "storage");
  MINI_LLAMA_ASSERT_EQ(cache.KeyPtr(0, 1, 0)[0], 1.0f);
  MINI_LLAMA_ASSERT_EQ(cache.ValuePtr(0, 1, 0)[1], 2.0f);

  cache.values.data.clear();
  MINI_LLAMA_ASSERT_THROWS_WITH(cache.Reserve(4), std::runtime_error, "storage");
  MINI_LLAMA_ASSERT_THROWS_WITH(cache.ValuePtr(0, 1, 0), std::runtime_error,
                                "storage");
  MINI_LLAMA_ASSERT_THROWS_WITH(cache.Write(0, 1, k, k), std::runtime_error,
                                "storage");
  cache.keys = Tensor({1, 2});
  MINI_LLAMA_ASSERT_THROWS_WITH(cache.KeyPtr(0, 0, 0), std::runtime_error, "4D");
  return true;
}

struct KVCacheTestRegistrar {
  KVCacheTestRegistrar() {
    RegistryTest("kv_cache_grow_preserves_layers", GrowPreservesEachLayer);
    RegistryTest("kv_cache_constructs_expected_storage_shape", StorageShape);
    RegistryTest("kv_cache_write_and_ptr_readback", WriteAndReadHeads);
    RegistryTest("kv_cache_write_preserves_other_positions", WritePreservesOtherPositions);
    RegistryTest("kv_cache_rejects_bad_indices", RejectBadIndices);
    RegistryTest("kv_cache_rejects_bad_tensor_shapes", RejectBadTensorShapes);
    RegistryTest("kv_cache_rejects_invalid_storage", RejectInvalidStorage);
  }
} kv_cache_test_registrar;

} // namespace
