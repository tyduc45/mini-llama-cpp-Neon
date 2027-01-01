# A work-in-progress source file should not block tests for unrelated modules.
add_library(test_config INTERFACE)
target_compile_features(test_config INTERFACE cxx_std_17)
target_include_directories(test_config INTERFACE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(test_config INTERFACE Threads::Threads)
if(MINI_LLAMA_CUDA)
    target_compile_definitions(test_config INTERFACE MINI_LLAMA_USE_CUDA=1)
endif()

add_library(test_runner OBJECT test_main.cc)
target_link_libraries(test_runner PUBLIC test_config)
add_executable(mini_llama_tests)
target_link_libraries(mini_llama_tests PRIVATE test_runner ${PROJECT_NAME})

file(GLOB test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cc")
list(REMOVE_ITEM test_sources "${CMAKE_CURRENT_SOURCE_DIR}/test_main.cc")
if(NOT MINI_LLAMA_CUDA)
    list(REMOVE_ITEM test_sources "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda.cc")
endif()

# One test source per module. The plugin appends cases to test_<module>.cc.
set(extra_sources_ops ops_dispatch.cc ops.optimized.cc tensor.cc thread_pool.cc)
set(extra_sources_kv_cache tensor.cc)
set(extra_sources_quantization ggml_layout.cc)
set(extra_sources_quantized_tensor quantization.cc ggml_layout.cc tensor.cc)
set(extra_sources_forward kv_cache.cc quantized_tensor.cc quantization.cc ggml_layout.cc ops.cc ${extra_sources_ops})
set(extra_sources_sampler ops.cc ${extra_sources_ops})
set(extra_sources_generate chat.cc radix_tree.cc forward.cc sampler.cc tokenizer.cc ${extra_sources_forward})
set(extra_sources_chat radix_tree.cc prompt_builder.cc tokenizer.cc)
set(extra_sources_gguf binary_read.cc gguf_mmap.cc gguf_read.cc ggml_layout.cc)
set(extra_sources_gguf_tokenizer bpe_tokenizer.cc gguf.cc ${extra_sources_gguf})
set(extra_sources_gguf_loader cpu_model.cc gguf.cc quantized_tensor.cc quantization.cc tensor.cc ${extra_sources_gguf})
set(extra_sources_prompt_builder chat_template_gguf.cc gguf.cc ${extra_sources_gguf})
set(pool_isolated capacity destructor stop reject drain wakeup exception producers)

foreach(source IN LISTS test_sources)
    get_filename_component(filename "${source}" NAME)
    string(REGEX REPLACE "[.]cc$" "" stem "${filename}")
    string(REGEX REPLACE "^test_" "" module "${stem}")
    add_library(${stem}_cases OBJECT "${source}")
    target_include_directories(${stem}_cases PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${stem}_cases PRIVATE test_config)
    add_executable(${module}_tests $<TARGET_OBJECTS:${stem}_cases>)
    target_link_libraries(${module}_tests PRIVATE test_runner)
    set(implementation "${PROJECT_SOURCE_DIR}/src/${module}.cc")
    if(EXISTS "${implementation}")
        target_sources(${module}_tests PRIVATE "${implementation}")
        foreach(extra IN LISTS extra_sources_${module})
            if(EXISTS "${PROJECT_SOURCE_DIR}/src/${extra}")
                target_sources(${module}_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/${extra}")
            endif()
        endforeach()
    else()
        target_link_libraries(${module}_tests PRIVATE ${PROJECT_NAME})
    endif()

    if(MINI_LLAMA_CUDA AND module MATCHES "^(generate|gguf_loader|chat|prompt_builder)$")
        target_link_libraries(${module}_tests PRIVATE ${PROJECT_NAME})
    endif()

    set(labels "module:${module};target:${module}_tests")
    if(module STREQUAL REVIEW_MODULE AND REVIEW_CASES)
        # Drop unselected registrations before linking, including unused dependencies.
        string(REPLACE ";" "|" selected "${REVIEW_CASES}")
        target_compile_definitions(${stem}_cases PRIVATE MINI_LLAMA_CASES="|${selected}|")
        target_compile_options(${stem}_cases PRIVATE -ffunction-sections -fdata-sections)
        target_compile_options(${module}_tests PRIVATE -ffunction-sections -fdata-sections)
        target_link_libraries(${module}_tests PRIVATE "-Wl,--gc-sections")
        set(isolated ${REVIEW_CASES})
    else()
        set(isolated "")
        set(args "")
        if(module STREQUAL "thread_pool")
            set(isolated ${pool_isolated})
            set(args --exclude ${pool_isolated})
        endif()
        add_test(NAME ${module}_tests COMMAND ${module}_tests ${args})
        set_tests_properties(${module}_tests PROPERTIES LABELS "${labels}" TIMEOUT 20)
    endif()
    foreach(case IN LISTS isolated)
        set(limit 20)
        if(module STREQUAL "thread_pool" AND case IN_LIST pool_isolated)
            set(limit 4)
        endif()
        add_test(NAME ${module}_tests.${case} COMMAND ${module}_tests --case ${case})
        set_tests_properties(${module}_tests.${case} PROPERTIES LABELS "${labels}" TIMEOUT ${limit})
    endforeach()

    target_sources(mini_llama_tests PRIVATE $<TARGET_OBJECTS:${stem}_cases>)
    add_dependencies(mini_llama_tests ${module}_tests)
endforeach()

if(TEST gguf_tests)
    set_property(TEST gguf_tests APPEND PROPERTY LABELS
        "source:gguf_mmap" "source:gguf_read" "source:binary_read"
        "source:ggml_layout" "source:quantized_block")
endif()

# Multiple translation units implement the same public operators.
if(TEST ops_tests)
    set_property(TEST ops_tests APPEND PROPERTY LABELS
        "source:ops_dispatch" "source:ops.optimized" "source:ops_optimized")
endif()

# Only this target records the worker that completed each output element.
add_executable(ops_workers ops_workers.cc
    ../src/ops.optimized.cc ../src/tensor.cc ../src/thread_pool.cc)
target_link_libraries(ops_workers PRIVATE test_runner)
target_compile_definitions(ops_workers PRIVATE MINI_LLAMA_TEST_WORKERS)
add_dependencies(ops_tests ops_workers)
add_test(NAME ops_workers COMMAND ops_workers)
set_tests_properties(ops_workers PROPERTIES LABELS "module:ops;target:ops_workers" TIMEOUT 30)

# Measure the normal library without worker instrumentation or a timing assertion.
add_executable(ops_bench EXCLUDE_FROM_ALL ops_bench.cc)
target_link_libraries(ops_bench PRIVATE test_config ${PROJECT_NAME})

# Full byte comparison on a local model supplied at runtime.
add_executable(verify_gguf_weights EXCLUDE_FROM_ALL verify_gguf_weights.cc)
target_link_libraries(verify_gguf_weights PRIVATE test_config ${PROJECT_NAME})

add_executable(verify_qwen2_forward EXCLUDE_FROM_ALL verify_qwen2_forward.cc)
target_link_libraries(verify_qwen2_forward PRIVATE test_config ${PROJECT_NAME})


if(MINI_LLAMA_CUDA)
    add_executable(verify_cuda_forward EXCLUDE_FROM_ALL verify_cuda_forward.cc)
    target_link_libraries(verify_cuda_forward PRIVATE ${PROJECT_NAME})
endif()
