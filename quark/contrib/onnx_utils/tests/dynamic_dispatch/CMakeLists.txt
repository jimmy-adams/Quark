# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

# assuming a new file named main.cpp will be added
add_executable(test_dd main.cpp)
target_include_directories(test_dd PRIVATE ${DYNAMIC_DISPATCH_INCLUDE_DIRS})
target_link_libraries(test_dd PRIVATE ${DYNAMIC_DISPATCH_LIBS})
