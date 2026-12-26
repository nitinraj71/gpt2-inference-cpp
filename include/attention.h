#pragma once

#include <cstddef>

#include "tensor.h"

// Single-head scaled dot-product attention with a causal mask.
// q: (T, d_k), k: (T, d_k), v: (T, d_v) -> returns (T, d_v).
// If out_weights is non-null, stores the (T, T) attention probability matrix.
Tensor scaled_dot_product_attention(const Tensor& q,
                                    const Tensor& k,
                                    const Tensor& v,
                                    Tensor* out_weights = nullptr);

// GPT-2 multi-head causal self-attention.
// x: (T, C), c_attn_w: (C, 3*C), c_attn_b: (1, 3*C),
// c_proj_w: (C, C), c_proj_b: (1, C) -> returns (T, C).
Tensor multi_head_attention(const Tensor& x,
                            const Tensor& c_attn_w,
                            const Tensor& c_attn_b,
                            const Tensor& c_proj_w,
                            const Tensor& c_proj_b,
                            std::size_t n_head = 12);
