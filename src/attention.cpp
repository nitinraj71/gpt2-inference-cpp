#include "attention.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "layers.h"

Tensor scaled_dot_product_attention(const Tensor& q,
                                    const Tensor& k,
                                    const Tensor& v,
                                    Tensor* out_weights) {
    if (q.rows == 0 || q.cols == 0 || v.cols == 0) {
        throw std::invalid_argument("scaled_dot_product_attention: dimensions must be > 0");
    }
    if (q.rows != k.rows || q.rows != v.rows) {
        throw std::invalid_argument("scaled_dot_product_attention: q, k, v must have the same sequence length");
    }
    if (q.cols != k.cols) {
        throw std::invalid_argument("scaled_dot_product_attention: q.cols must equal k.cols");
    }

    const std::size_t T = q.rows;
    const std::size_t d_k = q.cols;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_k));
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // scores = (Q @ K^T) / sqrt(d_k) with causal mask: shape (T, T)
    Tensor scores(T, T);
    for (std::size_t i = 0; i < T; ++i) {
        for (std::size_t j = 0; j < T; ++j) {
            if (j > i) {
                scores.at(i, j) = neg_inf;
            } else {
                float dot = 0.0f;
                for (std::size_t d = 0; d < d_k; ++d) {
                    dot += q.at(i, d) * k.at(j, d);
                }
                scores.at(i, j) = dot * scale;
            }
        }
    }

    // weights = softmax(scores) over last dimension: shape (T, T)
    Tensor weights = softmax(scores);
    if (out_weights != nullptr) {
        *out_weights = weights;
    }

    // out = weights @ V: shape (T, d_v)
    Tensor out = matmul(weights, v);
    return out;
}

Tensor multi_head_attention(const Tensor& x,
                            const Tensor& c_attn_w,
                            const Tensor& c_attn_b,
                            const Tensor& c_proj_w,
                            const Tensor& c_proj_b,
                            std::size_t n_head) {
    if (x.rows == 0 || x.cols == 0 || n_head == 0) {
        throw std::invalid_argument("multi_head_attention: x dimensions and n_head must be > 0");
    }
    if (x.cols % n_head != 0) {
        throw std::invalid_argument("multi_head_attention: x.cols must be divisible by n_head");
    }

    const std::size_t T = x.rows;
    const std::size_t C = x.cols;
    const std::size_t head_dim = C / n_head;

    if (c_attn_w.rows != C || c_attn_w.cols != 3 * C) {
        throw std::invalid_argument("multi_head_attention: c_attn_w must have shape (C, 3*C)");
    }
    if (c_attn_b.rows != 1 || c_attn_b.cols != 3 * C) {
        throw std::invalid_argument("multi_head_attention: c_attn_b must have shape (1, 3*C)");
    }
    if (c_proj_w.rows != C || c_proj_w.cols != C) {
        throw std::invalid_argument("multi_head_attention: c_proj_w must have shape (C, C)");
    }
    if (c_proj_b.rows != 1 || c_proj_b.cols != C) {
        throw std::invalid_argument("multi_head_attention: c_proj_b must have shape (1, C)");
    }

    // 1. Project input x: (T, C) -> qkv: (T, 3 * C)
    const Tensor qkv = linear(x, c_attn_w, c_attn_b);

    // 2. Split qkv into n_head slices of Q_h, K_h, V_h: each (T, head_dim)
    //    and concatenate head outputs into concat: (T, C).
    Tensor concat(T, C);
    for (std::size_t h = 0; h < n_head; ++h) {
        const std::size_t col_offset = h * head_dim;
        Tensor q_h(T, head_dim);  // (T, head_dim)
        Tensor k_h(T, head_dim);  // (T, head_dim)
        Tensor v_h(T, head_dim);  // (T, head_dim)

        for (std::size_t t = 0; t < T; ++t) {
            for (std::size_t d = 0; d < head_dim; ++d) {
                q_h.at(t, d) = qkv.at(t, col_offset + d);
                k_h.at(t, d) = qkv.at(t, C + col_offset + d);
                v_h.at(t, d) = qkv.at(t, 2 * C + col_offset + d);
            }
        }

        // 3. Causal self-attention per head -> head_out: (T, head_dim)
        const Tensor head_out = scaled_dot_product_attention(q_h, k_h, v_h);

        // 4. Join heads into concat: (T, C)
        for (std::size_t t = 0; t < T; ++t) {
            for (std::size_t d = 0; d < head_dim; ++d) {
                concat.at(t, col_offset + d) = head_out.at(t, d);
            }
        }
    }

    // 5. Output projection: concat (T, C) -> out (T, C)
    return linear(concat, c_proj_w, c_proj_b);
}
