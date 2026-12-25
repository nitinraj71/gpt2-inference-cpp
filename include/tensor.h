#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

// A 2D table of floats stored row by row in one contiguous block.
struct Tensor {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<float> data;

    Tensor() = default;
    Tensor(std::size_t r, std::size_t c) : rows(r), cols(c), data(r * c, 0.0f) {}

    float& at(std::size_t r, std::size_t c) { return data[r * cols + c]; }
    float at(std::size_t r, std::size_t c) const { return data[r * cols + c]; }
};

// C = A x B, with shapes (n x k) x (k x m) = (n x m).
inline Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.cols != b.rows) {
        throw std::invalid_argument("matmul: a.cols must equal b.rows");
    }

    Tensor c(a.rows, b.cols);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t k = 0; k < a.cols; ++k) {
            const float aik = a.at(i, k);
            for (std::size_t j = 0; j < b.cols; ++j) {
                c.at(i, j) += aik * b.at(k, j);
            }
        }
    }
    return c;
}
