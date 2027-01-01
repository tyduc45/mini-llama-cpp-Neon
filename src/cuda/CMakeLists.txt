find_package(CUDAToolkit 11.2 REQUIRED)

# 在构建目录生成对每个工厂的显式引用，新增编码只需添加 quant/<name>.cu。
file(GLOB formats CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/quant/*.cu")
set(declarations "")
set(calls "")
foreach(file IN LISTS formats)
    get_filename_component(name "${file}" NAME_WE)
    string(APPEND declarations "QuantOps MakeOps_${name}();\n")
    string(APPEND calls "    MakeOps_${name}(),\n")
endforeach()
file(CONFIGURE OUTPUT quant_factories.inc CONTENT
"@declarations@
static const auto& RegisteredFormats() {
  static const QuantOps formats[] = {
@calls@  };
  return formats;
}
" @ONLY)

file(GLOB kernels CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu")
file(GLOB host_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cc")
target_sources(${PROJECT_NAME} PRIVATE ${host_sources} ${kernels} ${formats})
target_compile_definitions(${PROJECT_NAME} PUBLIC MINI_LLAMA_USE_CUDA=1)
target_include_directories(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(${PROJECT_NAME} PRIVATE CUDA::cudart)
set_target_properties(${PROJECT_NAME} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
                      CUDA_RUNTIME_LIBRARY Shared)
