// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_RADIX_TREE_H_
#define INCLUDE_MINI_LLAMA_RADIX_TREE_H_

#include <cstddef>
#include <map>
#include <memory>
#include <vector>

namespace mini_llama {

// 压缩前缀树。size() 统计不同的完整序列，空序列也占一个。
class RadixTree {
public:
  RadixTree();
  ~RadixTree();

  RadixTree(const RadixTree &) = delete;
  RadixTree &operator=(const RadixTree &) = delete;
  RadixTree(RadixTree &&) noexcept;
  RadixTree &operator=(RadixTree &&) noexcept;

  void Clear();
  bool empty() const;
  std::size_t size() const;

  void Insert(const std::vector<int> &tokens);
  // 返回从开头连续匹配的 token 数，允许停在一条边的中间。
  std::size_t LongestPrefix(const std::vector<int> &tokens) const;

private:
  struct Node {
    std::vector<int> key;  // 父节点到当前节点这条边上的 token，根节点为空。
    bool terminal = false; // 是否插入过恰好在这里结束的序列。
    // 用每条出边的第一个 token 找到对应的子节点。
    std::map<int, std::unique_ptr<Node>> children;
  };

  static std::size_t CommonPrefixLength(const std::vector<int> &a,
                                        std::size_t a_offset,
                                        const std::vector<int> &b);
  void InsertInto(Node *parent, std::vector<int> suffix);

  Node root_;
  std::size_t terminal_count_ = 0;
};

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_RADIX_TREE_H_
