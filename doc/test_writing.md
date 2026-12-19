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

## 新模块如何接入测试审查？

假设新增了 `src/scale.cc`，其中 `int Scale(int n)` 的约定是返回 `2 * n`。
模块测试本质上就是把输入、预期结果和可重复执行的断言注册到项目的测试程序里。

在 WSL 的 VS Code 里执行「C++: 打开或新建模块测试」。
在 `test/test_names.h` 中统一包含项目头文件，并引入测试用到的名字。

```cpp
#include "mini-llama/scale.h"

using mini_llama::Scale;
```

在 `test/test_scale.cc` 中包含 `test_names.h`，直接使用 `Scale`。

```cpp
#include "test_main.h"
#include "test_names.h"

namespace {
bool DoublePositiveInput() {
  MINI_LLAMA_ASSERT_EQ(Scale(3), 2 * 3);
  return true;
}

struct ScaleTests {
  ScaleTests() {
    RegistryTest("scale_positive", DoublePositiveInput);
  }
} scale_tests;
} // namespace
```

- `RegistryTest` 负责登记用例。测试程序调用 `DoublePositiveInput` 检查返回值。
- CMake 根据文件名生成 `scale_tests` 目标，并为 CTest 测试设置 `module:scale` 标签。
- 在实现、头文件或测试文件里按 `Ctrl+Alt+F8` 都会运行这个模块。占位用例不会通过。
- 一个模块只用一个测试文件。插件先在副本里验证新用例，再追加到
  `test/test_scale.cc` 末尾，保留已有用例和断言。
- 单模块测试默认编译同名的 `src/scale.cc`。需要额外实现文件时，在
  `test/CMakeLists.txt` 的模块循环前添加 `set(extra_sources_scale tensor.cc)`。
  用 `source:文件名` 标签关联其他入口，文件名去掉最后一个扩展名。
  也可以直接执行「C++: 选择模块测试审查」。

终端运行同一组测试时使用下面的命令。

```bash
cmake -S . -B build-test -DBUILD_TESTING=ON
cmake --build build-test --target scale_tests -j4
(cd build-test && ctest -L '^module:scale$' --output-on-failure)
```

## 功能只写了一部分，如何单独验证？

在 `test/test_thread_pool.cc` 里，线程池停止和并行分块有各自的注册项。

```cpp
RegistryTest("parallel_for_covers_range_once", CoverRangeOnce);
RegistryTest("stop", StopTwice);
```

- 当你只写完 `Stop()` 时，在当前模块按 `Ctrl+Alt+Shift+F8`，勾选 `stop` 后回车。
  阶段测试只运行你选中的用例，不补测，也不更新完整审查快照。
- 阶段测试只注册所选用例。链接器能移除未使用的函数及其依赖。
  参与构建的文件仍需能编译，所选用例依赖的函数仍需有定义。
- 阶段测试只刷新 `// TODO[阶段测试]` 注释。写完模块后按 `Ctrl+Alt+F8`，
  运行包括 `parallel_for_covers_range_once` 在内的完整模块测试。
