# gpt2-inference-cpp

GPT-2 (124M) inference written from scratch in C++17, built step by step.

## Status
- [x] Phase 1: project setup, Tensor, matmul, tests

## Build and test (Fedora)
```bash
sudo dnf install gcc-c++ cmake make
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/gpt2
```
