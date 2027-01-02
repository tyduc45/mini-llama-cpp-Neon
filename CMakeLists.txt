cmake_minimum_required(VERSION 3.18)
project(mini_llama_cpp LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MINI_LLAMA_CUDA "Build the CUDA inference backend" OFF)
if(MINI_LLAMA_CUDA)
    enable_language(CUDA)
    # Keep include paths visible to clangd instead of hiding them in an nvcc .rsp file.
    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
endif()

if(NOT MSVC)
    add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O2>)
    if(NOT CMAKE_CROSSCOMPILING)
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("-march=native" MINI_LLAMA_HAS_MARCH_NATIVE)
        if(MINI_LLAMA_HAS_MARCH_NATIVE)
            add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-march=native>)
        endif()
    endif()
endif()

file(GLOB SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu/*.cc")
list(REMOVE_ITEM SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cc")
add_library(${PROJECT_NAME} STATIC ${SOURCES})
target_include_directories(${PROJECT_NAME} PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(${PROJECT_NAME} PUBLIC Threads::Threads)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)

if(MINI_LLAMA_CUDA)
    add_subdirectory(src/cuda)
endif()

add_executable(mini-llama src/main.cc)
target_link_libraries(mini-llama PRIVATE ${PROJECT_NAME})

add_executable(gguf_inspector src/tools/gguf_inspector.cc)
target_link_libraries(gguf_inspector PRIVATE ${PROJECT_NAME})

option(BUILD_TESTING "Build the tests" OFF)
include(CTest)

if(BUILD_TESTING)
    add_subdirectory(test)
endif()
