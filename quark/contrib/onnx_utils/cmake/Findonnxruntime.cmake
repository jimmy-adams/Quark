# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

# if this project is included in ORT with FetchContent, it fails to build due to
# incomplete CMake files existing in the build tree
if(CMAKE_PROJECT_NAME STREQUAL "onnxruntime")
  add_library(ryzenai_onnx_utils_onnxruntime INTERFACE)
  target_link_libraries(ryzenai_onnx_utils_onnxruntime INTERFACE onnxruntime)
  add_library(onnxruntime::onnxruntime ALIAS ryzenai_onnx_utils_onnxruntime)
  # since no DLL is being set, if this project is included in ORT, you cannot
  # build any executables that depend on the DLL
  set(ORT_SHARED_LIB "")
else()
  find_package(onnxruntime CONFIG QUIET)

  if(TARGET onnxruntime::onnxruntime)
    get_target_property(
      ORT_SHARED_LIB
      onnxruntime::onnxruntime
      IMPORTED_LOCATION_RELEASE
    )
  else()
    message(STATUS "Manually configuring OnnxRuntime")
    # in this case, no CMake config files were found so have to it manually
    if(NOT DEFINED ORT_INSTALL_DIRS)
      set(ORT_INSTALL_DIRS ${PROJECT_SOURCE_DIR}/external/onnxruntime)
    endif()

    if(NOT DEFINED ORT_INCLUDE_DIRS)
      set(ORT_INCLUDE_DIRS ${ORT_INSTALL_DIRS}/include)
    else()
      cmake_path(SET ORT_INCLUDE_DIRS ${ORT_INCLUDE_DIRS})
    endif()

    if(NOT DEFINED ORT_LIB_DIRS)
      set(ORT_LIB_DIRS ${ORT_INSTALL_DIRS}/lib)
    else()
      cmake_path(SET ORT_LIB_DIRS ${ORT_LIB_DIRS})
    endif()

    if(NOT DEFINED ORT_BIN_DIRS)
      set(ORT_BIN_DIRS ${ORT_INSTALL_DIRS}/bin)
    else()
      cmake_path(SET ORT_BIN_DIRS ${ORT_BIN_DIRS})
    endif()

    if(WIN32)
      find_path(
        ORT_DLL_DIRS
        NAMES "onnxruntime.dll"
        HINTS ${ORT_BIN_DIRS} ${ORT_LIB_DIRS}
        NO_DEFAULT_PATH
      )
      set(ORT_SHARED_LIB ${ORT_DLL_DIRS}/onnxruntime.dll)
      set(ORT_LIB ${ORT_LIB_DIRS}/onnxruntime.lib)
    else()
      find_library(
        ORT_SHARED_LIB
        NAMES "onnxruntime"
        PATHS ${ORT_BIN_DIRS} ${ORT_LIB_DIRS}
      )
      set(ORT_LIB ${ORT_SHARED_LIB})
      set(ORT_SHARED_LIB ${ORT_SHARED_LIB})
    endif()

    add_library(onnxruntime::onnxruntime SHARED IMPORTED)

    set_target_properties(
      onnxruntime::onnxruntime
      PROPERTIES IMPORTED_IMPLIB ${ORT_LIB} IMPORTED_LOCATION ${ORT_SHARED_LIB}
    )
  endif(TARGET onnxruntime::onnxruntime)

  set_target_properties(
    onnxruntime::onnxruntime
    PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${ORT_INCLUDE_DIRS}"
  )
endif(CMAKE_PROJECT_NAME STREQUAL "onnxruntime")
