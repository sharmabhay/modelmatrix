cmake_minimum_required(VERSION 3.24)

project(ModelMatrixNative LANGUAGES CXX)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(
    MODELMATRIX_ENABLE_CUDA
    "Enable native CUDA components"
    OFF
)

include(CTest)


# ==========================================
# 2. CPU COMPUTE LIBRARY
# ==========================================

add_library(
    modelmatrix_cpu STATIC
    src/vector_ops.cpp
)

target_include_directories(
    modelmatrix_cpu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)


# ==========================================
# 3. CPU CORRECTNESS TESTS
# ==========================================

if(BUILD_TESTING)
    add_executable(
        test_cpu_vector
        tests/test_cpu_vector.cpp
    )

    target_link_libraries(
        test_cpu_vector PRIVATE
        modelmatrix_cpu
    )

    add_test(
        NAME cpu_vector_correctness
        COMMAND test_cpu_vector
    )
endif()
