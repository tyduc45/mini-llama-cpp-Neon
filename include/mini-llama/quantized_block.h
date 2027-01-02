#ifndef INCLUDE_MINI_LLAMA_QUANTIZED_BLOCK_H_
#define INCLUDE_MINI_LLAMA_QUANTIZED_BLOCK_H_

#include <cstdint>

namespace mini_llama {

// scale 和 min 保存 FP16 的原始位模式。
struct BlockQ80 {
  static constexpr std::uint32_t kElements = 32;

  std::uint16_t scale;
  std::int8_t weights[kElements];
};

// Q4 的一个字节分别用高、低四位存储两个权重。
struct BlockQ40 {
  static constexpr std::uint32_t kElements = 32;

  std::uint16_t scale;
  std::uint8_t weights[kElements / 2];
};

struct BlockQ41 {
  static constexpr std::uint32_t kElements = 32;

  std::uint16_t scale;
  std::uint16_t min;
  std::uint8_t weights[kElements / 2];
};

struct BlockQ50 {
  static constexpr std::uint32_t kElements = 32;

  std::uint16_t scale;
  std::uint8_t high_bits[kElements / 8];
  std::uint8_t low_bits[kElements / 2];
};

struct BlockQ51 {
  static constexpr std::uint32_t kElements = 32;

  std::uint16_t scale;
  std::uint16_t min;
  std::uint8_t high_bits[kElements / 8];
  std::uint8_t low_bits[kElements / 2];
};

struct BlockQ81 {
  static constexpr std::uint32_t kElements = 32;

  std::uint16_t scale;
  std::uint16_t scaled_sum;
  std::int8_t weights[kElements];
};

// K 系列将多个小组打包在同一个块中，组内参数也需要占用空间。
struct BlockQ2K {
  static constexpr std::uint32_t kElements = 256;

  std::uint8_t group_scales_and_mins[kElements / 16];
  std::uint8_t weights[kElements / 4];
  std::uint16_t scale;
  std::uint16_t min_scale;
};

struct BlockQ3K {
  static constexpr std::uint32_t kElements = 256;

  std::uint8_t high_bits[kElements / 8];
  std::uint8_t low_bits[kElements / 4];
  std::uint8_t group_scales[12];
  std::uint16_t scale;
};

struct BlockQ4K {
  static constexpr std::uint32_t kElements = 256;

  std::uint16_t scale;
  std::uint16_t min_scale;
  std::uint8_t group_scales_and_mins[12];
  std::uint8_t weights[kElements / 2];
};

struct BlockQ5K {
  static constexpr std::uint32_t kElements = 256;

  std::uint16_t scale;
  std::uint16_t min_scale;
  std::uint8_t group_scales_and_mins[12];
  std::uint8_t high_bits[kElements / 8];
  std::uint8_t low_bits[kElements / 2];
};

struct BlockQ6K {
  static constexpr std::uint32_t kElements = 256;

  std::uint8_t low_bits[kElements / 2];
  std::uint8_t high_bits[kElements / 4];
  std::int8_t group_scales[kElements / 16];
  std::uint16_t scale;
};

struct BlockQ8K {
  static constexpr std::uint32_t kElements = 256;

  float scale;
  std::int8_t weights[kElements];
  std::int16_t group_sums[kElements / 16];
};

struct BlockIQ2XXS {
  static constexpr std::uint32_t kElements = 256;

  std::uint16_t scale;
  std::uint16_t codes[kElements / 8];
};

struct BlockIQ2XS {
  static constexpr std::uint32_t kElements = 256;

  std::uint16_t scale;
  std::uint16_t codes[kElements / 8];
  std::uint8_t group_scales[kElements / 32];
};

struct BlockIQ3XXS {
  static constexpr std::uint32_t kElements = 256;

  std::uint16_t scale;
  std::uint8_t codes[3 * kElements / 8];
};

struct BlockIQ1S {
  static constexpr std::uint32_t kElements = 256;

  std::uint16_t scale;
  std::uint8_t low_bits[kElements / 8];
  std::uint16_t high_bits[kElements / 32];
};

struct BlockIQ4NL {
  static constexpr std::uint32_t kElements = 32;

  std::uint16_t scale;
  std::uint8_t codes[kElements / 2];
};

struct BlockIQ3S {
  static constexpr std::uint32_t kElements = 256;

  std::uint16_t scale;
  std::uint8_t low_bits[kElements / 4];
  std::uint8_t high_bits[kElements / 32];
  std::uint8_t signs[kElements / 8];
  std::uint8_t group_scales[kElements / 64];
};

struct BlockIQ2S {
  static constexpr std::uint32_t kElements = 256;

  std::uint16_t scale;
  std::uint8_t codes[kElements / 4];
  std::uint8_t high_bits[kElements / 32];
  std::uint8_t group_scales[kElements / 32];
};

struct BlockIQ4XS {
  static constexpr std::uint32_t kElements = 256;

  std::uint16_t scale;
  std::uint16_t scale_high_bits;
  std::uint8_t scale_low_bits[kElements / 64];
  std::uint8_t codes[kElements / 2];
};

struct BlockIQ1M {
  static constexpr std::uint32_t kElements = 256;

  std::uint8_t low_bits[kElements / 8];
  std::uint8_t high_bits[kElements / 16];
  std::uint8_t group_scales[kElements / 32];
};

struct BlockTQ10 {
  static constexpr std::uint32_t kElements = 256;

  // 前 240 个三值权重每字节存 5 个，余下 16 个每字节存 4 个。
  std::uint8_t groups_of_five[240 / 5];
  std::uint8_t groups_of_four[16 / 4];
  std::uint16_t scale;
};

struct BlockTQ20 {
  static constexpr std::uint32_t kElements = 256;

  std::uint8_t weights[kElements / 4];
  std::uint16_t scale;
};

struct BlockMXFP4 {
  static constexpr std::uint32_t kElements = 32;

  std::uint8_t exponent;
  std::uint8_t weights[kElements / 2];
};

struct BlockNVFP4 {
  static constexpr std::uint32_t kElements = 64;

  std::uint8_t group_scales[kElements / 16];
  std::uint8_t weights[kElements / 2];
};

struct BlockQ10 {
  static constexpr std::uint32_t kElements = 128;

  std::uint16_t scale;
  std::uint8_t weights[kElements / 8];
};

struct BlockQ20 {
  static constexpr std::uint32_t kElements = 64;

  std::uint16_t scale;
  std::uint8_t weights[kElements / 4];
};

// 文件中的块紧密排列，结构体填充会使后续块的偏移出错。
static_assert(sizeof(BlockQ40) == 18);
static_assert(sizeof(BlockQ41) == 20);
static_assert(sizeof(BlockQ50) == 22);
static_assert(sizeof(BlockQ51) == 24);
static_assert(sizeof(BlockQ80) == 34);
static_assert(sizeof(BlockQ81) == 36);
static_assert(sizeof(BlockQ2K) == 84);
static_assert(sizeof(BlockQ3K) == 110);
static_assert(sizeof(BlockQ4K) == 144);
static_assert(sizeof(BlockQ5K) == 176);
static_assert(sizeof(BlockQ6K) == 210);
static_assert(sizeof(BlockQ8K) == 292);
static_assert(sizeof(BlockIQ2XXS) == 66);
static_assert(sizeof(BlockIQ2XS) == 74);
static_assert(sizeof(BlockIQ3XXS) == 98);
static_assert(sizeof(BlockIQ1S) == 50);
static_assert(sizeof(BlockIQ4NL) == 18);
static_assert(sizeof(BlockIQ3S) == 110);
static_assert(sizeof(BlockIQ2S) == 82);
static_assert(sizeof(BlockIQ4XS) == 136);
static_assert(sizeof(BlockIQ1M) == 56);
static_assert(sizeof(BlockTQ10) == 54);
static_assert(sizeof(BlockTQ20) == 66);
static_assert(sizeof(BlockMXFP4) == 17);
static_assert(sizeof(BlockNVFP4) == 36);
static_assert(sizeof(BlockQ10) == 18);
static_assert(sizeof(BlockQ20) == 18);

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_QUANTIZED_BLOCK_H_
