#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "attention.h"
#include "tensor.h"

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "PASS " : "FAIL ") << name << '\n';
    if (!ok) ++failures;
}

bool approx_equal(const std::vector<float>& actual,
                  const std::vector<float>& expected,
                  float tol = 1e-5f) {
    if (actual.size() != expected.size()) return false;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (std::isnan(actual[i]) || std::fabs(actual[i] - expected[i]) > tol) {
            return false;
        }
    }
    return true;
}

template <typename Fn>
bool throws_invalid_arg(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    }
}

}  // namespace

int main() {
    // 1. Tiny hand-checkable single-head causal attention
    {
        Tensor q(2, 2);
        q.data = {1.0f, 0.0f,
                  0.0f, 1.0f};
        Tensor k(2, 2);
        k.data = {1.0f, 0.0f,
                  0.0f, 1.0f};
        Tensor v(2, 2);
        v.data = {10.0f, 20.0f,
                  30.0f, 40.0f};

        Tensor weights;
        const Tensor out = scaled_dot_product_attention(q, k, v, &weights);

        const float s = 1.0f / std::sqrt(2.0f);
        const float w10 = 1.0f / (1.0f + std::exp(s));
        const float w11 = std::exp(s) / (1.0f + std::exp(s));
        const std::vector<float> expected_weights = {
            1.0f, 0.0f,
            w10, w11
        };
        const std::vector<float> expected_out = {
            10.0f, 20.0f,
            w10 * 10.0f + w11 * 30.0f, w10 * 20.0f + w11 * 40.0f
        };

        check(out.rows == 2 && out.cols == 2, "hand-checked output shape");
        check(approx_equal(weights.data, expected_weights), "hand-checked attention weights");
        check(approx_equal(out.data, expected_out, 1e-4f), "hand-checked attention output");
    }

    // 2. Weight rows sum to 1 and upper triangle is 0
    {
        Tensor q(4, 3);
        q.data = {0.2f, -0.4f, 0.1f,
                  0.5f, 0.3f, -0.2f,
                  -0.1f, 0.8f, 0.4f,
                  0.9f, -0.5f, 0.2f};
        Tensor k = q;
        Tensor v(4, 2);
        v.data = {1.0f, 2.0f,
                  3.0f, 4.0f,
                  5.0f, 6.0f,
                  7.0f, 8.0f};

        Tensor weights;
        scaled_dot_product_attention(q, k, v, &weights);

        bool rows_sum_to_one = true;
        bool upper_is_zero = true;
        for (std::size_t i = 0; i < weights.rows; ++i) {
            float row_sum = 0.0f;
            for (std::size_t j = 0; j < weights.cols; ++j) {
                row_sum += weights.at(i, j);
                if (j > i && weights.at(i, j) != 0.0f) {
                    upper_is_zero = false;
                }
            }
            if (std::fabs(row_sum - 1.0f) > 1e-5f) {
                rows_sum_to_one = false;
            }
        }
        check(rows_sum_to_one, "attention weight rows sum to 1");
        check(upper_is_zero, "causal mask zeroes future weights");

        // 3. Causal mask property: changing future token must not change earlier outputs
        const Tensor out_before = scaled_dot_product_attention(q, k, v);
        Tensor q_mod = q, k_mod = k, v_mod = v;
        for (std::size_t d = 0; d < 3; ++d) {
            q_mod.at(3, d) += 100.0f;
            k_mod.at(3, d) -= 50.0f;
        }
        for (std::size_t d = 0; d < 2; ++d) {
            v_mod.at(3, d) *= -99.0f;
        }
        const Tensor out_after = scaled_dot_product_attention(q_mod, k_mod, v_mod);

        bool earlier_unchanged = true;
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t d = 0; d < 2; ++d) {
                if (out_before.at(i, d) != out_after.at(i, d)) {
                    earlier_unchanged = false;
                }
            }
        }
        check(earlier_unchanged, "mutating future token leaves earlier single-head outputs unchanged");
    }

    // 4. Multi-head attention causal mask property
    {
        constexpr std::size_t T = 4;
        constexpr std::size_t C = 8;
        constexpr std::size_t n_head = 2;

        Tensor x(T, C);
        for (std::size_t i = 0; i < x.data.size(); ++i) {
            x.data[i] = 0.1f * static_cast<float>(static_cast<int>(i % 11) - 5);
        }
        Tensor c_attn_w(C, 3 * C);
        for (std::size_t i = 0; i < c_attn_w.data.size(); ++i) {
            c_attn_w.data[i] = 0.05f * static_cast<float>(static_cast<int>(i % 7) - 3);
        }
        Tensor c_attn_b(1, 3 * C);
        Tensor c_proj_w(C, C);
        for (std::size_t i = 0; i < c_proj_w.data.size(); ++i) {
            c_proj_w.data[i] = 0.05f * static_cast<float>(static_cast<int>(i % 5) - 2);
        }
        Tensor c_proj_b(1, C);

        const Tensor out_before = multi_head_attention(x, c_attn_w, c_attn_b, c_proj_w, c_proj_b, n_head);
        Tensor x_mod = x;
        for (std::size_t c = 0; c < C; ++c) {
            x_mod.at(T - 1, c) += 25.0f;
        }
        const Tensor out_after = multi_head_attention(x_mod, c_attn_w, c_attn_b, c_proj_w, c_proj_b, n_head);

        bool earlier_unchanged = true;
        for (std::size_t t = 0; t < T - 1; ++t) {
            for (std::size_t c = 0; c < C; ++c) {
                if (out_before.at(t, c) != out_after.at(t, c)) {
                    std::cerr << "MHA diff at (" << t << ", " << c << "): "
                              << out_before.at(t, c) << " vs " << out_after.at(t, c) << '\n';
                    earlier_unchanged = false;
                }
            }
        }
        check(earlier_unchanged, "mutating future token leaves earlier multi-head outputs unchanged");

        // 5. Shape errors
        Tensor bad_k(T + 1, C);
        Tensor good_q(T, C);
        Tensor good_v(T, C);
        check(throws_invalid_arg([&]() { scaled_dot_product_attention(good_q, bad_k, good_v); }),
              "single-head rejects seq len mismatch");

        Tensor bad_k_dim(T, C + 1);
        check(throws_invalid_arg([&]() { scaled_dot_product_attention(good_q, bad_k_dim, good_v); }),
              "single-head rejects d_k mismatch");

        check(throws_invalid_arg([&]() {
            multi_head_attention(x, c_attn_w, c_attn_b, c_proj_w, c_proj_b, 3);
        }), "multi-head rejects C not divisible by n_head");

        Tensor bad_proj(C, C + 1);
        check(throws_invalid_arg([&]() {
            multi_head_attention(x, c_attn_w, c_attn_b, bad_proj, c_proj_b, n_head);
        }), "multi-head rejects bad c_proj_w shape");
    }

    return failures == 0 ? 0 : 1;
}
