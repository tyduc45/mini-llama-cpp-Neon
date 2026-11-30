# 如何设计一个可扩展策略的算子调用系统

- 分层设计
- Layer 1： 公开接口 给外界调用， 比如matmul ， linear
- Layer 2: 对应的分发函数：matmul dispatch， linear dispatch
- layer 3: 执行路径（hot path）， 分发函数通过switch case切换到不同策略的具体实现如naive ， thread ， simd， thread——simd

下层不依赖上层， 仅仅根据状态和入口做跳转，跳转到真正干活的hot path，优化点是集中优化hot path

layer2 作为中间层，会实现一些业务逻辑
比如上层为
```cpp
Tensor Matmul(const Tensor& a , const Tensor& b) {
    return MatmulDispatch(a , b , DefaultMatmulMode());
}
```
DefaultMatmul : thread simd
a是按照行取出的， 但是b是按照列取出的 ， 造成大量缓存miss， 因此不适合用simd，应该回退到thread
这个回退逻辑就是从MatmulDispatch中实现


# 补充：专业gemm并未放弃simd
- simd对于matmul不优化的根因在于， 列中数据并非连续，若矩阵巨大超出cache，每一次取数据都是一次cache miss。
那么只要让列数据连续就好了， 因此gemm是先转置，这两两个矩阵都是row major，可以simd
