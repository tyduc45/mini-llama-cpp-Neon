#include "test_main.h"

#include <algorithm>
#include <functional>

std::vector<TestCase> &TestRegistry() {
  static std::vector<TestCase> tests;
  return tests;
}

void RegistryTest(const std::string &name, std::function<bool()> fn) {
  TestRegistry().push_back({name, fn});
}

int main(int argc, char **argv) {
  const auto &registered = TestRegistry();
  std::vector<TestCase> selected;
  if (argc == 3 && std::string(argv[1]) == "--case") {
    for (const auto &test : registered) {
      if (test.name == argv[2]) {
        selected.push_back(test);
      }
    }
    if (selected.size() != 1) {
      std::cerr << "Expected exactly one test named " << argv[2] << std::endl;
      return 2;
    }
  } else if (argc > 2 && std::string(argv[1]) == "--exclude") {
    for (const auto &test : registered) {
      if (std::find(argv + 2, argv + argc, test.name) == argv + argc) {
        selected.push_back(test);
      }
    }
    if (selected.empty()) {
      return 2;
    }
  }
  const auto &tests = selected.empty() ? registered : selected;
  int passed = 0;
  int failed = 0;

  std::cout << "Running " << tests.size() << " tests..." << std::endl;
  std::cout << "========================================" << std::endl;

  for (const auto &t : tests) {
    std::cout << "[RUN] " << t.name << std::endl;
    bool ok = false;
    try {
      ok = t.fn();
    } catch (const std::exception &error) {
      std::cerr << error.what() << std::endl;
    } catch (...) {
      std::cerr << "Unknown exception" << std::endl;
    }
    if (ok) {
      std::cout << "[PASS] " << t.name << std::endl;
      ++passed;
    } else {
      std::cout << "[FAIL] " << t.name << std::endl;
      ++failed;
    }
  }

  std::cout << "========================================" << std::endl;
  std::cout << "Results: " << passed << " passed, " << failed << " failed"
            << std::endl;
  return tests.empty() || failed > 0 ? 1 : 0;
}
