cmake_minimum_required(VERSION 3.10)
project(mini_llama_cpp)

set(CMAKE_VERBOSE_MAKEFILE)

set(CMAKE_C_COMPILE_FEATURES "-std=c11")
set(CMAKE_CXX_COMPILE_FEATURES "-std=c++17")

include_directories("include/mini_llama")

file(GLOB SOURCES CMAKE_CONFIGURE_DEPENDS
 "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc")
set(PROJECT_SOURCES ${SOURCES})

add_executable(${PROJECT_NAME} ${PROJECT_SOURCES})

option(BUILD_TESTING "Build the tests" OFF)
include(CTest)

file(GLOB TEST_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/test/test_*.cc"
)

add_executable(mini_llama_tests ${TEST_SOURCES} src/tensor.cc)
add_test(NAME tensor_tests COMMAND mini_llama_tests)