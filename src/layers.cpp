#include "layers.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

Tensor linear(const Tensor& x, const Tensor& w, const Tensor& b) {
    if (x.cols != w.rows) {
        throw std::invalid_argument("linear: x.cols must equal w.rows");
    }
    if (b.rows != 1 || b.cols != w.cols) {
        throw std::invalid_argument("linear: b must have shape (1, w.cols)");
    }

    Tensor out = matmul(x, w);
    for (std::size_t i = 0; i < out.rows; ++i) {
        for (std::size_t j = 0; j < out.cols; ++j) {
            out.at(i, j) += b.at(0, j);
        }
    }
    return out;
}

Tensor layer_norm(const Tensor& x,
                  const Tensor& gamma,
                  const Tensor& beta,
                  float eps) {
    if (x.cols == 0) {
        throw std::invalid_argument("layer_norm: x.cols must be > 0");
    }
    if (gamma.rows != 1 || gamma.cols != x.cols) {
        throw std::invalid_argument("layer_norm: gamma must have shape (1, x.cols)");
    }
    if (beta.rows != 1 || beta.cols != x.cols) {
        throw std::invalid_argument("layer_norm: beta must have shape (1, x.cols)");
    }

    Tensor out(x.rows, x.cols);
    const float inv_n = 1.0f / static_cast<float>(x.cols);

    for (std::size_t i = 0; i < x.rows; ++i) {
        float mean = 0.0f;
        for (std::size_t j = 0; j < x.cols; ++j) {
            mean += x.at(i, j);
        }
        mean *= inv_n;

        float var = 0.0f;
        for (std::size_t j = 0; j < x.cols; ++j) {
            const float diff = x.at(i, j) - mean;
            var += diff * diff;
        }
        var *= inv_n;

        const float inv_std = 1.0f / std::sqrt(var + eps);
        for (std::size_t j = 0; j < x.cols; ++j) {
            const float norm = (x.at(i, j) - mean) * inv_std;
            out.at(i, j) = norm * gamma.at(0, j) + beta.at(0, j);
        }
    }

    return out;
}

Tensor gelu(const Tensor& x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;

    Tensor out(x.rows, x.cols);
    for (std::size_t i = 0; i < x.data.size(); ++i) {
        const float v = x.data[i];
        const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
        out.data[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
    return out;
}

Tensor softmax(const Tensor& x) {
    if (x.cols == 0) {
        throw std::invalid_argument("softmax: x.cols must be > 0");
    }

    Tensor out(x.rows, x.cols);
    for (std::size_t i = 0; i < x.rows; ++i) {
        float max_val = x.at(i, 0);
        for (std::size_t j = 1; j < x.cols; ++j) {
            max_val = std::max(max_val, x.at(i, j));
        }

        float sum = 0.0f;
        for (std::size_t j = 0; j < x.cols; ++j) {
            const float e = std::exp(x.at(i, j) - max_val);
            out.at(i, j) = e;
            sum += e;
        }

        const float inv_sum = 1.0f / sum;
        for (std::size_t j = 0; j < x.cols; ++j) {
            out.at(i, j) *= inv_sum;
        }
    }
    return out;
}
