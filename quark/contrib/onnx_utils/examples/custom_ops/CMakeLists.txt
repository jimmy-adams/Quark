# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

set(target example_custom_ops)
set(example_sources example.cc)
if(ONNX_UTILS_ENABLE_PROJECT_SHARED_MEMORY)
  list(
    APPEND
    example_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src/onnx_custom_ops/custom_allocator.cpp
  )
endif()
list(
  APPEND
  example_sources
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/onnx_custom_ops/string.cpp
)
add_executable(${target} ${example_sources})
set_target_properties(${target} PROPERTIES OUTPUT_NAME "custom_ops")
target_compile_options(
  ${target}
  PRIVATE
    ${ONNX_UTILS_DEFAULT_COMPILE_OPTIONS}
    ${ONNX_UTILS_USER_COMPILE_OPTIONS}
)
target_include_directories(${target} PRIVATE ${ONNX_UTILS_INCLUDE_DIRS})
target_link_libraries(
  ${target}
  PRIVATE onnxruntime::onnxruntime ryzen_mm::ryzen_mm
)

add_custom_command(
  TARGET ${target}
  POST_BUILD
  COMMAND
    ${CMAKE_COMMAND} -E copy -t $<TARGET_FILE_DIR:${target}>
    $<TARGET_RUNTIME_DLLS:${target}>
  COMMAND_EXPAND_LISTS
)
install(TARGETS ${target} DESTINATION bin/examples)
