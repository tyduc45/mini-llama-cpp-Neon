#ifndef TESTS_TEST_MAIN_H_
#define TESTS_TEST_MAIN_H_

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
#endif