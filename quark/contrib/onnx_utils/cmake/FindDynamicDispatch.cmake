# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

include(FetchContent)

find_package(XRT REQUIRED)
# disabling the use of using a pre-installed version of DD so that bumping up
# the git hash for DD results in the correct files, and not use stale installed
# ones find_package(DynamicDispatch CONFIG QUIET) if(NOT DynamicDispatch_FOUND)
if(NOT DEFINED DYNAMIC_DISPATCH_SRC)
  message(STATUS "Using DynamicDispatch from FetchContent")
  FetchContent_Declare(
    DynamicDispatch
    # Do not commit forks of DD to main
    GIT_REPOSITORY
      "https://gitenterprise.xilinx.com/VitisAI/DynamicDispatch.git"
    # current latest tag of main
    GIT_TAG "6a9510713bd61f7738fbc3a8f1882c421d497677"
    SYSTEM
  )
  set(
    DYNAMIC_DISPATCH_SRC
    ${CMAKE_CURRENT_BINARY_DIR}/_deps/dynamicdispatch-src
  )
else()
  cmake_path(SET DYNAMIC_DISPATCH_SRC ${DYNAMIC_DISPATCH_SRC})
  message(STATUS "Using DynamicDispatch from local: " ${DYNAMIC_DISPATCH_SRC})
  FetchContent_Declare(
    DynamicDispatch
    SOURCE_DIR
    ${DYNAMIC_DISPATCH_SRC}
    SYSTEM
  )
endif()

set(DD_USE_AVX512 ON)
set(BUILD_SHARED_LIBS OFF)

include(protobuf_utils)
ryzenai_onnx_utils_resolve_protobuf()

FetchContent_MakeAvailable(DynamicDispatch)
set(DynamicDispatch_FOUND TRUE)

get_target_property(
  DYNAMIC_DISPATCH_INCLUDE_DIRS
  dyn_dispatch_core
  INTERFACE_INCLUDE_DIRECTORIES
)
list(
  APPEND
  DYNAMIC_DISPATCH_INCLUDE_DIRS
  ${DYNAMIC_DISPATCH_SRC}/src
  ${DYNAMIC_DISPATCH_SRC}/include
  ${XRT_INCLUDE_DIRS}
)
# the target's interface include directories link to internal build directories
# which doesn't work so save the include_dir above and clear it here
set_target_properties(
  dyn_dispatch_core
  PROPERTIES INTERFACE_INCLUDE_DIRECTORIES ""
)
# DD uses VS props for static code analysis but this propagates these rules
# to Protobuf/Abseil if they're being compiled statically with the build.
# This option clears the DD static checks so they don't apply here
set_target_properties(dyn_dispatch_core PROPERTIES VS_USER_PROPS "")
set(DYNAMIC_DISPATCH_LIBS dyn_dispatch_core)
# else() set(DYNAMIC_DISPATCH_LIBS DynamicDispatch::dyn_dispatch_core)
# list(APPEND DYNAMIC_DISPATCH_INCLUDE_DIRS ${DynamicDispatch_SOURCE_DIR}/src
# ${DynamicDispatch_SOURCE_DIR}/include ${XRT_INCLUDE_DIRS}) endif()
