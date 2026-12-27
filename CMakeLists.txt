cmake_minimum_required(VERSION 3.22)

project(TinyLLM LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_SANITIZERS "Enable sanitizers" OFF)

add_library(tinyllm_core STATIC
    src/Tensor.cpp
    src/TensorView.cpp
)

target_include_directories(tinyllm_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(tinyllm_core PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

if(ENABLE_SANITIZERS)
    target_compile_options(tinyllm_core PUBLIC
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
    )

    target_link_options(tinyllm_core PUBLIC
        -fsanitize=address,undefined
    )
endif()

add_executable(tinyllm
    src/main.cpp
)

target_link_libraries(tinyllm PRIVATE
    tinyllm_core
)

enable_testing()

add_executable(tensor_test
    tests/TensorTest.cpp
)

target_link_libraries(tensor_test PRIVATE
    tinyllm_core
)

add_test(
    NAME TensorTest
    COMMAND tensor_test
)