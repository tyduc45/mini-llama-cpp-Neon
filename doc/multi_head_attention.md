# 什么是多头注意力？
输入大矩阵 X
4 x 4096 
先计算一次qkv
得到3个 4 x 4096

拆成32份
(4 x 128) q k v [0] (4 x 128) ... ...(4 x 128) q k v [31]
head 0               head 1             head 31

每一个head计算一次注意力：A softmax（Qt * K / sqrt（128）+ mask）
以及A * V

输出32个(4 x 128) 最后拼起来 成4 x 4096 这个结果和单头注意力不等价
这个结果的意义在于，主动将一个 4096 维的注意力计算变成 32 个独立的 128 维注意力计算，使模型能够同时学习多套 Token 之间的关联关系。

多头注意力的kvcache机制：

1. 用户输入文本，经过 Tokenizer，得到一系列 Token。
2. 每个 Token 经过 Embedding，得到一个向量。
3. 向量经过三个学习矩阵的投影，得到 Q、K、V。
4. 当前 Q 需要与历史 K 计算注意力权重，再对 V 加权求和。
5. 历史 K、V 可以复用，历史 Q 可以丢弃。
6. 因此，需要缓存每个 Token 的 K、V 向量。
   keys[pos][dim]
7. 多头注意力中，每个 KV Head 都有自己的历史 K、V。
   keys[head][pos][dim]
8. 至此，一个多头注意力模块需要两个三维张量 keys_cache && values_cache。
9. 一个 Transformer 模型包含多个 Layer。
10. 每个 Layer 都包含一个独立的多头注意力模块。
11. 每个 Layer 的输入和学习矩阵不同，产生的 K、V 也不同。
12. 因此，每个 Layer 都需要独立的 KV Cache。
    keys[layer][head][pos][dim]
13. 为了集中管理所有 Layer 的缓存，使用两个四维张量。
14. 每次推理会产生当前 Layer、当前 Token 的全部 Head 的 K、V。
15. 为了让这些数据连续写入，交换 pos 和 head 的维度顺序。
    keys[layer][pos][head][dim]
16. 最终得到源码的设计。
keys   = MakeTensor4D(n_layers, max_seq_len, n_kv_heads, head_dim);
values = MakeTensor4D(n_layers, max_seq_len, n_kv_heads, head_dim);

- n_layers：Transformer Block 堆叠的层数。
- max_seq_len：KV Cache 能够容纳的最大 Token 数量，包括输入和已缓存的生成内容。一个 Token 不一定对应一个字。
- n_kv_heads：单层 Transformer 中 KV Head 的数量。标准 MHA 中等于 Query Head 数量，GQA 中则更少。
- head_dim：单个 Head 的 Q、K、V 向量各自的维度。