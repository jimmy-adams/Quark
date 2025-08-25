# Copyright (c) 2024 Advanced Micro Devices, Inc.

find_package(GTest CONFIG QUIET REQUIRED)

add_subdirectory(hybrid_llm)
# uncomment to build a DD test
# add_subdirectory(dynamic_dispatch)
