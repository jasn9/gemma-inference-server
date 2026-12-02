cmake_minimum_required(VERSION 3.16)
project(gemma_inference_server_cpp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)
find_package(OpenMP)

add_library(gemma_core INTERFACE)
target_include_directories(gemma_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(gemma_core INTERFACE Threads::Threads)
if(OpenMP_CXX_FOUND)
  target_link_libraries(gemma_core INTERFACE OpenMP::OpenMP_CXX)
endif()

add_executable(gemma-server-cpp src/main.cpp)
target_link_libraries(gemma-server-cpp PRIVATE gemma_core)
target_compile_options(gemma-server-cpp PRIVATE -O3 -Wall -Wextra)

enable_testing()
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE gemma_core)
target_compile_options(test_engine PRIVATE -O2 -Wall -Wextra)
add_test(NAME gemma_cpp_engine_tests COMMAND test_engine)
