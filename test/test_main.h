#ifndef TESTS_TEST_MAIN_H_
#define TESTS_TEST_MAIN_H_

#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

struct TestCase {
  std::string name;
  std::function<bool()> fn;
};

std::vector<TestCase> &CreateTestSet();
void RegistryTest(const std::string &name, std::function<bool()> test);

// 阶段测试只注册选中的用例，让链接器能移除其他用例依赖的未实现函数。
#ifdef MINI_LLAMA_CASES
#include <string_view>
#define RegistryTest(name, ...)                                                \
  do {                                                                         \
    if constexpr (std::string_view(MINI_LLAMA_CASES).find("|" name "|") !=     \
                  std::string_view::npos) {                                    \
      (RegistryTest)(name, __VA_ARGS__);                                       \
    }                                                                          \
  } while (false)
#endif

inline bool AssertTure(bool cond, const char *expr, const char *file,
                       int line) {
  if (!cond) {
    std::cerr << "Assertion failed: " << expr << " at " << file << ":" << line
              << "\n";
    return false;
  }
  return true;
}
inline bool AssertEqFloat(float a, float b, float torlerance,
                          const char *expr_a, const char *expr_b,
                          const char *file, int line) {
  if (std::fabs(a - b) > torlerance) {
    std::cerr << "assert equal failed: " << expr_a << " - " << expr_b
              << " at: " << file << " : " << line << "\n";
    return false;
  }
  return true;
}

#define MINI_LLAMA_ASSERT_TRUE(cond)                                           \
  do {                                                                         \
    if (!AssertTure(cond, #cond, __FILE__, __LINE__)) {                        \
      return false;                                                            \
    }                                                                          \
  } while (0)

#define MINI_LLAMA_ASSERT_EQ(a, b)                                             \
  do {                                                                         \
    if (!AssertTure((a) == (b), #a "==" #b, __FILE__, __LINE__)) {             \
      return false;                                                            \
    }                                                                          \
  } while (0)
#define MINI_LLAMA_ASSERT_NEAR(a, b, tol)                                      \
  do {                                                                         \
    if (!AssertEqFloat(a, b, tol, #a, #b, __FILE__, __LINE__)) {               \
      return false;                                                            \
    }                                                                          \
  } while (0)
#define MINI_LLAMA_ASSERT_FAIL(msg)                                            \
  do {                                                                         \
    std::cerr << "  ASSERTION FAILED: " << msg << " at " << __FILE__ << ":"    \
              << __LINE__ << "\n";                                             \
    return false;                                                              \
  } while (0)

#define MINI_LLAMA_ASSERT_THROWS_WITH(expression, exception_type, message)     \
  do {                                                                         \
    try {                                                                      \
      (void)(expression);                                                      \
    } catch (const exception_type &error) {                                    \
      MINI_LLAMA_ASSERT_TRUE(std::string(error.what()).find(message) !=        \
                             std::string::npos);                               \
      break;                                                                   \
    } catch (const std::exception &error) {                                    \
      MINI_LLAMA_ASSERT_FAIL("unexpected exception: " << error.what());        \
    }                                                                          \
    MINI_LLAMA_ASSERT_FAIL("expected exception containing " << message);       \
  } while (0)
#endif