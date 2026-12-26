#pragma once

#include "tensor.h"

// Linear projection: out = x @ w + b.
// x: (N, in_features), w: (in_features, out_features), b: (1, out_features).
Tensor linear(const Tensor& x, const Tensor& w, const Tensor& b);

// Layer normalization over the last dimension (each row independently).
// gamma: (1, cols), beta: (1, cols).
Tensor layer_norm(const Tensor& x,
                  const Tensor& gamma,
                  const Tensor& beta,
                  float eps = 1e-5f);

// GPT-2's tanh-approximated GELU (gelu_new), applied elementwise.
Tensor gelu(const Tensor& x);

// Numerically stable softmax over the last dimension (each row independently).
Tensor softmax(const Tensor& x);
