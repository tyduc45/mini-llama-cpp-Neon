## how to design the tensor class

```cpp
// allows following usage:
// create a matrix of 2x3, with 0 for initial value
Tensor t({2, 3} , 0.0f);

// create tensor at any form: 1d 2d 3d
auto t = make_tensor_1d(128,0.0f) // vector of dim 128
auto t = make_tensor_2d(128,64, 0.0f) 
auto t = make_tensor_1d(128, 64, 32, 0.0f) 


// locate value by indexing
// t[a][n] = value
t.at({a , b}) = value; // generalized locating
t.at2(0, 1) = value; // assert shape.size() == 2;
t.at3(0,1,2) = value; // assert shape.size() == 3;
```


## 什么是row major（行优先）
- 矩阵中同一行元素中相邻的元素在内存中连续排列的方式，就叫做行优先
- 矩阵中同一列元素中相邻的元素在内存中连续排列的方式，就叫做列优先