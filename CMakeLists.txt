cmake_minimum_required(VERSION 3.16)
project(gpt2_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(gpt2 src/main.cpp src/weights.cpp src/layers.cpp src/attention.cpp)
target_include_directories(gpt2 PRIVATE include)
target_compile_options(gpt2 PRIVATE -Wall -Wextra)

add_executable(bench_matmul benchmarks/bench_matmul.cpp)
target_include_directories(bench_matmul PRIVATE include)
target_compile_options(bench_matmul PRIVATE -Wall -Wextra)

enable_testing()
add_executable(test_tensor tests/test_tensor.cpp)
target_include_directories(test_tensor PRIVATE include)
target_compile_options(test_tensor PRIVATE -Wall -Wextra)
add_test(NAME tensor COMMAND test_tensor)

add_executable(test_weights tests/test_weights.cpp src/weights.cpp)
target_include_directories(test_weights PRIVATE include)
target_compile_options(test_weights PRIVATE -Wall -Wextra)
add_test(NAME weights COMMAND test_weights)

add_executable(test_layers tests/test_layers.cpp src/layers.cpp)
target_include_directories(test_layers PRIVATE include)
target_compile_options(test_layers PRIVATE -Wall -Wextra)
add_test(NAME layers COMMAND test_layers)

add_executable(test_attention tests/test_attention.cpp src/attention.cpp src/layers.cpp)
target_include_directories(test_attention PRIVATE include)
target_compile_options(test_attention PRIVATE -Wall -Wextra)
add_test(NAME attention COMMAND test_attention)
