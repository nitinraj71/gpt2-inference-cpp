#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "tensor.h"

struct LoadedTensor {
    std::vector<std::uint32_t> shape;
    std::vector<float> data;
};

struct TensorSpec {
    std::string name;
    std::vector<std::uint32_t> shape;
};

struct WeightFileStats {
    std::uint32_t tensor_count = 0;
    std::uint64_t param_count = 0;
    std::uint64_t file_size_bytes = 0;
    double load_time_ms = 0.0;
};

using WeightMap = std::unordered_map<std::string, LoadedTensor>;

// Load tensors from a GP2W binary file, rejecting invalid headers or truncated data.
WeightMap load_weights_file(const std::string& path, WeightFileStats* stats = nullptr);

// Verify that every expected tensor is present with the exact expected shape.
void validate_weights(const WeightMap& weights, const std::vector<TensorSpec>& expected);

// Return the 148 tensor specs (names and shapes) for GPT-2 124M.
std::vector<TensorSpec> gpt2_124m_specs();

// Load and validate a GPT-2 124M weights file.
WeightMap load_gpt2_weights(const std::string& path, WeightFileStats* stats = nullptr);

// Convert a 1D (N) or 2D (R, C) LoadedTensor into a 2D Tensor ((1, N) or (R, C)).
Tensor as_tensor(const LoadedTensor& lt);
