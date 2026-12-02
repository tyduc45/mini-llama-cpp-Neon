cmake_minimum_required(VERSION 3.12)
project(mini_llama_cpp LANGUAGES CXX)

file(GLOB SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc")
add_library(${PROJECT_NAME} STATIC ${SOURCES})
target_include_directories(${PROJECT_NAME} PUBLIC include)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)

option(BUILD_TESTING "Build the tests" OFF)
include(CTest)

if(BUILD_TESTING)
    add_library(test_runner OBJECT test/test_main.cc)
    target_link_libraries(test_runner PUBLIC ${PROJECT_NAME})
    add_executable(mini_llama_tests)
    target_link_libraries(mini_llama_tests PRIVATE test_runner)

    file(GLOB test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_*.cc")
    list(REMOVE_ITEM test_sources "${CMAKE_CURRENT_SOURCE_DIR}/test/test_main.cc")

    foreach(source IN LISTS test_sources)
        get_filename_component(stem "${source}" NAME_WE)
        string(REGEX REPLACE "^test_" "" module "${stem}")

        # Compile each module once and reuse it in the combined test runner.
        add_library(${stem}_cases OBJECT "${source}")
        target_link_libraries(${stem}_cases PRIVATE ${PROJECT_NAME})
        add_executable(${module}_tests $<TARGET_OBJECTS:${stem}_cases>)
        target_link_libraries(${module}_tests PRIVATE test_runner)
        add_test(NAME ${module}_tests COMMAND ${module}_tests)

        target_sources(mini_llama_tests PRIVATE $<TARGET_OBJECTS:${stem}_cases>)
        add_dependencies(mini_llama_tests ${module}_tests)
    endforeach()
endif()
