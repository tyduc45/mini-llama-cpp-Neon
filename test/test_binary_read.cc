#include "mini-llama/binary_read.h"
#include "test_main.h"

#include <stdexcept>

namespace mini_llama {
namespace {

bool UnalignedRead() {
  const std::byte bytes[] = {std::byte{7}, std::byte{1}, std::byte{2}};
  BinaryReadContext context{0, {bytes, [](const std::byte *) {}}, sizeof(bytes)};
  MINI_LLAMA_ASSERT_EQ(Read<uint8_t>(context), 7u);
  MINI_LLAMA_ASSERT_EQ(context.Current(), bytes + 1);
  MINI_LLAMA_ASSERT_EQ(context.Remaining(), sizeof(uint16_t));
  MINI_LLAMA_ASSERT_EQ(Read<uint16_t>(context), 1u + 2 * 256);
  MINI_LLAMA_ASSERT_EQ(context.Remaining(), 0u);
  return true;
}

bool TruncatedRead() {
  const auto byte = std::make_shared<std::byte>(std::byte{42});
  BinaryReadContext context{0, byte, 1};
  MINI_LLAMA_ASSERT_THROWS_WITH(Read<uint32_t>(context), std::runtime_error, "truncated");
  MINI_LLAMA_ASSERT_EQ(context.pos, 0u);
  MINI_LLAMA_ASSERT_EQ(Read<uint8_t>(context), 42u);
  MINI_LLAMA_ASSERT_THROWS_WITH(Take(context, UINT64_MAX), std::runtime_error, "truncated");
  MINI_LLAMA_ASSERT_EQ(context.pos, 1u);
  return true;
}

struct BinaryReadTests {
  BinaryReadTests() {
    RegistryTest("binary_unaligned_read", UnalignedRead);
    RegistryTest("binary_truncated_read", TruncatedRead);
  }
} binary_read_tests;

} // namespace
} // namespace mini_llama
