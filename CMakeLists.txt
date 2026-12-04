cmake_minimum_required(VERSION 3.12)
project(mini_llama_cpp LANGUAGES CXX)

file(GLOB SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc")
add_library(${PROJECT_NAME} STATIC ${SOURCES}
    src/ops_dispatch.cc)
target_include_directories(${PROJECT_NAME} PUBLIC include)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)

option(BUILD_TESTING "Build the tests" OFF)
include(CTest)

if(BUILD_TESTING)
    add_subdirectory(test)
endif()
