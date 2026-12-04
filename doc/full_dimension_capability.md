# 全维度适配
- 今天在实现这个算子的时候遇到了问题：如何做全维度适配？
```cpp
// Element-wise multiplication
Tensor ElementwiseMul(const Tensor &a, const Tensor &b) { Tensor result; }
```
这就是提供std::vector<float> data 公开访问的好处
既然是逐元素乘法，那么肯定就是
```cpp
for(int i = 0 ; i < a.data.size(); i++) {
    result.data[i] = a.data[i] * b.data[i];
}
```
