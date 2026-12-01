# how to write test?

- 我实现了一个函数FlatIndex，想测试他的正确性， 应该怎么办呢？
- 当然是直接跑一下看看是否对得上预期啊
- 我们把运行函数，测试预期的行为，抽象成：测试用例（test case）
```cpp
struct TestCase {
    std::string name;
    std::function<bool()> fn;
}
```
- 现在，问题转化为如何设计一个test framework来方便的做这个工作
main 定义一个global std::vector<TestCase> tests;
- 一个朴素的想法： 按照不同类型分为多个文件， 每一个文件都定义好自己的test_function
然后main，引用所有
```cpp
// test_registry.h — after the definition of TestCase
extern std::vector<TestCase> tests;

// test_case.cc — includes test_registry.h
bool TestAddtion(){
    bool flag;
    assert(math.add(1,2) == 3 , flag);
    //...
    return flag;
}
void AddMathTests() {
    tests.push_back({"addition", TestAddition});
}

// main_test.cc — includes test_registry.h
std::vector<TestCase> tests;
void AddMathTests();

int main() {
    AddMathTests();
    // Run the tests here.
    for(auto test: tests){
        test.fn() ....
    }
}
```
但是， 这么做会导致main依赖于所有test case ， 增删模块的时候， main中的测试也要跟着增删， main有大量的代码需要改

一个好的解决方案是,使用test self-register 模式， 让测试自己注册自己 ，main仅提供注册工具/接口：
```cpp

// 其余test.cc
bool TestAddtion(){
    bool flag;
    assert(math.add(1,2) == 3 , flag);
    //...
    return flag;
}

static struct MathTestRegister {
    MathTestRegister(){
        RegisterTest("add_test", TestAddtion)
    }
} math_test_register;

// main.cc
std::vector<TestCase>& TestRegistry() {
  static std::vector<TestCase> registry;
  return registry;
}

void RegisterTest(const std::string& name, std::function<bool()> fn) {
  TestRegistry().push_back({name, fn});
}

int main() {
    auto tests = RegisterTest();
    for(const auto& test : tests) {
        bool ok = test.fn();
        if(ok) {
            // ...
        } else {
            // ...
        }
    }
}
```



