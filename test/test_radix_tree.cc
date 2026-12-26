// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini-llama/radix_tree.h"
#include "test_main.h"

namespace {
using mini_llama::RadixTree;

static bool TestRadixTreeEmptyMiss() {
  RadixTree tree;
  MINI_LLAMA_ASSERT_TRUE(tree.empty());
  MINI_LLAMA_ASSERT_EQ(tree.size(), 0);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 3}), 0);
  return true;
}

static bool TestRadixTreeExactMatch() {
  RadixTree tree;
  tree.Insert({1, 2, 3});
  MINI_LLAMA_ASSERT_TRUE(!tree.empty());
  MINI_LLAMA_ASSERT_EQ(tree.size(), 1);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 3}), 3);
  return true;
}

static bool TestRadixTreeQueryIsStoredPrefix() {
  RadixTree tree;
  tree.Insert({1, 2, 3, 4});
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2}), 2);
  return true;
}

static bool TestRadixTreeStoredSequenceIsQueryPrefix() {
  RadixTree tree;
  tree.Insert({1, 2});
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 3, 4}), 2);
  return true;
}

static bool TestRadixTreeSplitOnBranch() {
  RadixTree tree;
  tree.Insert({1, 2, 3, 4});
  tree.Insert({1, 2, 9});
  MINI_LLAMA_ASSERT_EQ(tree.size(), 2);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 8}), 1);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 3}), 3);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 9, 8}), 3);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 8}), 2);
  return true;
}

static bool TestRadixTreeSplitWithInsertedMiddlePrefix() {
  RadixTree tree;
  tree.Insert({1, 2, 3, 4, 5});
  tree.Insert({1, 2, 3});
  tree.Insert({1, 2, 3, 9});
  MINI_LLAMA_ASSERT_EQ(tree.size(), 3);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 3, 4}), 4);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 3, 9, 8}), 4);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 3, 8}), 3);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 8}), 2);
  return true;
}

static bool TestRadixTreeDuplicateInsertStable() {
  RadixTree tree;
  tree.Insert({4, 5, 6});
  tree.Insert({4, 5, 6});
  MINI_LLAMA_ASSERT_EQ(tree.size(), 1);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({4, 5, 6, 7}), 3);
  return true;
}

static bool TestRadixTreeClear() {
  RadixTree tree;
  tree.Insert({1, 2, 3});
  tree.Clear();
  MINI_LLAMA_ASSERT_TRUE(tree.empty());
  MINI_LLAMA_ASSERT_EQ(tree.size(), 0);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 3}), 0);
  return true;
}

bool EmptySequence() {
  RadixTree tree;
  tree.Insert({});
  tree.Insert({});
  MINI_LLAMA_ASSERT_EQ(tree.size(), 1u);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1}), 0u);
  tree.Insert({1});
  MINI_LLAMA_ASSERT_EQ(tree.size(), 2u);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({}), 0u);
  tree.Clear();
  tree.Insert({});
  MINI_LLAMA_ASSERT_EQ(tree.size(), 1u);
  return true;
}

bool PreserveBranches() {
  RadixTree tree;
  tree.Insert({1, 2, 3, 4});
  tree.Insert({1, 2, 3, 5});
  tree.Insert({1, 2, 9});
  tree.Insert({1, 2, 3});
  tree.Insert({1, 2, 3});
  MINI_LLAMA_ASSERT_EQ(tree.size(), 4u);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 3, 4}), 4u);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 3, 5}), 4u);
  MINI_LLAMA_ASSERT_EQ(tree.LongestPrefix({1, 2, 9}), 3u);
  return true;
}

struct Registrar {
  Registrar() {
    RegistryTest("radix_tree_empty_miss", TestRadixTreeEmptyMiss);
    RegistryTest("radix_tree_exact_match", TestRadixTreeExactMatch);
    RegistryTest("radix_tree_query_is_stored_prefix",
                 TestRadixTreeQueryIsStoredPrefix);
    RegistryTest("radix_tree_stored_sequence_is_query_prefix",
                 TestRadixTreeStoredSequenceIsQueryPrefix);
    RegistryTest("radix_tree_split_on_branch", TestRadixTreeSplitOnBranch);
    RegistryTest("radix_tree_split_with_inserted_middle_prefix",
                 TestRadixTreeSplitWithInsertedMiddlePrefix);
    RegistryTest("radix_tree_duplicate_insert_stable",
                 TestRadixTreeDuplicateInsertStable);
    RegistryTest("radix_tree_clear", TestRadixTreeClear);
    RegistryTest("empty_sequence", EmptySequence);
    RegistryTest("preserve_branches", PreserveBranches);
  }
} registrar;
} // namespace
