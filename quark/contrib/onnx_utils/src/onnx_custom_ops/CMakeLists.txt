# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

include(protobuf_utils)
ryzenai_onnx_utils_resolve_protobuf()

set(ep_target onnxruntime_providers_ryzenai)
configure_file(
  custom_ops_options.in.hpp
  ryzenai/onnx_utils/custom_ops_options.hpp
)
install(
  FILES ${CMAKE_CURRENT_BINARY_DIR}/ryzenai/onnx_utils/custom_ops_options.hpp
  DESTINATION include/ryzenai/onnx_utils
)
set(CUSTOM_OPS_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR})

set(LINK_LIBS "")

find_package(XRT REQUIRED)

if(ONNX_UTILS_ENABLE_PROJECT_DD)
  add_subdirectory(dynamic_dispatch)
  list(APPEND LINK_LIBS onnx_custom_ops_dynamic_dispatch)
endif()

if(ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM)
  add_subdirectory(hybrid_llm)
  list(APPEND LINK_LIBS onnx_custom_ops_hybrid_llm)
endif()

set(OBJ_LIBS "")
foreach(LIB ${LINK_LIBS})
  list(APPEND OBJ_LIBS $<TARGET_OBJECTS:${LIB}>)
endforeach()

# Used to suppress error C1189 (The C++ Standard Library forbids macroizing the
# keyword "bool".)
# TODO(chiz): This seems to be related to DD main branch only. We need to fix it
# in the DD
add_compile_definitions(_XKEYCHECK_H)

ryzenai_onnx_utils_add_protobuf_target(external_data external_data.proto)

add_library(
  ${ep_target}
  SHARED
  custom_ops.cpp
  lora.cpp
  external_data.cpp
  execution_provider.cpp
  execution_provider_cpugate.cpp
  "string.cpp"
  ${OBJ_LIBS}
)

target_compile_definitions(${ep_target} PRIVATE ORT_API_MANUAL_INIT)

# ORT includes a header from Boost::mp11 when we built the EP. It's not a
# dependency of ORT since it's internal. Find boost_mp11 directly so we accept
# any installed version (e.g. 1.90) and avoid Boost umbrella's exact-version
# check when BoostConfig is 1.85 but only boost_mp11 1.90 is present.
find_package(boost_mp11 CONFIG REQUIRED)

target_link_libraries(
  ${ep_target}
  PRIVATE
    ${LINK_LIBS}
    Boost::mp11
    onnxruntime::onnxruntime
    onnxruntime::onnxruntime_providers_shared
    ryzen_mm::ryzen_mm
    external_data
    DynamicDispatch::dyn_dispatch_core
)

target_include_directories(
  ${ep_target}
  PRIVATE
    ${ONNX_UTILS_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
    $<TARGET_PROPERTY:SafeInt::SafeInt,INTERFACE_INCLUDE_DIRECTORIES>
    $<TARGET_PROPERTY:Microsoft::GSL,INTERFACE_INCLUDE_DIRECTORIES>
)

target_compile_options(
  ${ep_target}
  PRIVATE
    ${ONNX_UTILS_DEFAULT_COMPILE_OPTIONS}
    ${ONNX_UTILS_USER_COMPILE_OPTIONS}
)

if(ONNX_UTILS_ENABLE_PROJECT_SHARED_MEMORY)
  target_sources(${ep_target} PRIVATE "custom_allocator.cpp")
endif()

include(FetchContent)
set(_saved_bsl ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
if(WIN32)
  set(CPPTRACE_UNWIND_WITH_WINAPI ON CACHE BOOL "" FORCE)
  set(CPPTRACE_UNWIND_WITH_DBGHELP OFF CACHE BOOL "" FORCE)
endif()
FetchContent_Declare(
  cpptrace
  GIT_REPOSITORY https://github.com/jeremy-rifkin/cpptrace.git
  GIT_TAG v1.0.4
)
FetchContent_MakeAvailable(cpptrace)
set(BUILD_SHARED_LIBS ${_saved_bsl})
target_link_libraries(${ep_target} PRIVATE cpptrace::cpptrace)

install(TARGETS ${ep_target})
