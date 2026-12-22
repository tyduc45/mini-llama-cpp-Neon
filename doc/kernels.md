# 常用算子
- 1. 矩阵乘法
- 2. linear： y = WX + b
- 3. rmsnorm： 方差归一化
- 4. softmax：attention 概率归一化
- 5. swiglu： 一种用于FFN的激活函数 ， 带有门控机制
- 6. rope ： 旋转位置编码：将位置信息引入注意力机制
- 7. argmax：贪婪采样， 选取分数最大的索引

# 什么是门控机制
- 就是决定一个数是大还是小
- 怎么决定的？ 一个数可以通过乘以另一个数改变， 乘数大了，那么结果就大，乘数小了，结果就小
- 有什么作用？ 决定一个数的大小， 就是决定这个数代表的信息被保留多少， 从而影响模型效果

# 什么叫旋转位置编码 rope
- 一个向量，其中的数字两两成对， 每一对都可以看成一个二维坐标
- 每一个二维向量， 旋转一个和其位置相关的角度theta
- 这样，处理之后的向量在内积的时候就会包含位置信息

# 工业界两种rope模式： NeonX 和 Knormal
- 区别在于 前者是传统连续匹配，即（i， i + 1），后者是（i， i + half）

# theta是多大？
- theta = p * 10000 ^（-2*i / d）
- d和多头注意力有关， 暂不深究
- p和i都是什么玩意？
我喜欢苹果 tokerizer之后 -> [我, 喜欢, 苹果]，「苹果」在位置 2。
假设「苹果」的 embedding 投影得到 8 维的 Q 向量。按相邻维度配对（NeonX），
            p   i
(q₀, q₁)	2	0
(q₂, q₃)	2	1
(q₄, q₅)	2	2
(q₆, q₇)	2	3

此处的i 并非从0 - 7 ， 而是从0 - head_dim / 2
```cpp
for (int i = 0; i < head_dim; i += 2) 
      float freq = 1.0f / std::pow(theta, static_cast<float>(i) /
                                              static_cast<float>(head_dim));
```



