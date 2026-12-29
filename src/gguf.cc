#include "../include/mini-llama/gguf.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace mini_llama {
namespace {

void ReadMetadata(GgufContent& content);
void SetAlignmentFromMetadata(GgufContent& content);
void ReadTensorInfos(GgufContent& content);
void InitTensorData(GgufContent& content);
void ValidateTensorRanges(const GgufContent& content);

}  // namespace

void InitGgufContent(GgufContent& content) {
  // 从映射开头重新解析，全部成功后再替换原内容。
  GgufContent result;
  result.context = {{0, content.context.base, content.context.size}};

  GetGgufHeader(result.header, result.context);
  ReadMetadata(result);
  SetAlignmentFromMetadata(result);
  ReadTensorInfos(result);
  InitTensorData(result);
  ValidateTensorRanges(result);

  content = std::move(result);
}

namespace {

void ReadMetadata(GgufContent& content) {
  std::unordered_set<std::string_view> keys;
  for (uint64_t i = 0; i < content.header.metadata_kv_count; ++i) {
    auto& kv = content.metadata.emplace_back();
    GetGgufMetadataKv(kv, content.context);
    if (!keys.insert(kv.key.View()).second) {
      throw std::runtime_error("duplicate GGUF metadata key");
    }
  }
}

void SetAlignmentFromMetadata(GgufContent& content) {
  for (const auto& kv : content.metadata) {
    if (kv.key.View() != "general.alignment") {
      continue;
    }
    const auto* alignment = std::get_if<uint32_t>(&kv.value);
    if (!alignment || *alignment == 0 || *alignment % 8 != 0) {
      throw std::runtime_error("invalid GGUF general.alignment");
    }
    content.alignment = *alignment;
    return;
  }
}

void ReadTensorInfos(GgufContent& content) {
  std::unordered_set<std::string_view> names;
  for (uint64_t i = 0; i < content.header.tensor_count; ++i) {
    auto& info = content.tensors_info.emplace_back();
    GetGgufTensorInfo(info, content.context);
    if (!names.insert(info.key.View()).second) {
      throw std::runtime_error("duplicate GGUF tensor name");
    }
  }
}

void InitTensorData(GgufContent& content) {
  if (content.tensors_info.empty()) {
    return;
  }
  auto& context = content.context;
  const auto offset = GetDataOffset(context.pos, content.alignment);
  content.padding = static_cast<uint32_t>(offset - context.pos);
  Take(context, content.padding);
  content.raw_data = context.Current();
  content.data_size = context.Remaining();
}

void ValidateTensorRange(const GgufTensorInfo& info,
                         const GgufContent& content) {
  if (info.offset % content.alignment != 0 || info.offset > content.data_size ||
      info.byte_size > content.data_size - info.offset) {
    throw std::runtime_error("invalid GGUF tensor range for " +
                             std::string(info.key.View()));
  }
}

using TensorRange = std::pair<uint64_t, uint64_t>;

void CheckForOverlap(std::vector<TensorRange>& ranges) {
  // 张量目录的顺序可能与实际存储顺序不同。
  std::sort(ranges.begin(), ranges.end());
  for (std::size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].first < ranges[i - 1].second) {
      throw std::runtime_error("overlapping GGUF tensors");
    }
  }
}

void ValidateTensorRanges(const GgufContent& content) {
  std::vector<TensorRange> ranges;
  for (const auto& info : content.tensors_info) {
    ValidateTensorRange(info, content);
    ranges.emplace_back(info.offset, info.offset + info.byte_size);
  }
  CheckForOverlap(ranges);
}

}  // namespace

uint64_t GetDataOffset(uint64_t current_pos, uint64_t alignment) {
  if (alignment == 0) {
    throw std::runtime_error("invalid GGUF alignment");
  }
  const auto padding = (alignment - current_pos % alignment) % alignment;
  if (current_pos > UINT64_MAX - padding) {
    throw std::runtime_error("GGUF data offset overflow");
  }
  return current_pos + padding;
}

}  // namespace mini_llama
