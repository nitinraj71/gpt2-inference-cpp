#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "layers.h"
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
    // 1. Linear: x @ W + b
    {
        Tensor x(2, 3);
        x.data = {1.0f, -2.0f, 3.5f, 0.5f, 4.0f, -1.5f};

        Tensor w(3, 4);
        w.data = {0.1f, 0.2f, -0.3f, 0.4f,
                  -0.5f, 0.6f, 0.7f, -0.8f,
                  0.9f, -1.0f, 1.1f, 1.2f};

        Tensor b(1, 4);
        b.data = {0.25f, -0.5f, 1.0f, -1.25f};

        const Tensor y = linear(x, w, b);
        const std::vector<float> expected = {
            4.5f, -5.0f, 3.1500001f, 4.9500003f,
            -3.05f, 3.5f, 1.9999998f, -6.0500002f
        };
        check(y.rows == 2 && y.cols == 4, "linear output shape");
        check(approx_equal(y.data, expected), "linear matches PyTorch");

        Tensor bad_b(1, 3);
        check(throws_invalid_arg([&]() { linear(x, w, bad_b); }), "linear rejects bias shape mismatch");
    }

    // 2. LayerNorm: over last dim, eps=1e-5
    {
        Tensor x(2, 4);
        x.data = {1.0f, 2.0f, 3.0f, 4.0f, -1.5f, 0.5f, 2.5f, -0.5f};

        Tensor gamma(1, 4);
        gamma.data = {1.0f, 0.5f, 2.0f, -1.0f};

        Tensor beta(1, 4);
        beta.data = {0.1f, -0.2f, 0.3f, 0.4f};

        const Tensor y = layer_norm(x, gamma, beta, 1e-5f);
        const std::vector<float> expected = {
            -1.2416354f, -0.4236059f, 1.1944237f, -0.9416355f,
            -1.0832132f, -0.1154848f, 3.3425481f, 0.9070914f
        };
        check(y.rows == 2 && y.cols == 4, "layer_norm output shape");
        check(approx_equal(y.data, expected), "layer_norm matches PyTorch");

        Tensor bad_gamma(1, 3);
        check(throws_invalid_arg([&]() { layer_norm(x, bad_gamma, beta); }),
              "layer_norm rejects gamma shape mismatch");
    }

    // 3. GELU (gelu_new)
    {
        Tensor x(2, 4);
        x.data = {-3.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f};

        const Tensor y = gelu(x);
        const std::vector<float> expected = {
            -0.0036374f, -0.158808f, -0.154286f, 0.0f,
            0.345714f, 0.841192f, 1.9545977f, 2.9963627f
        };
        check(y.rows == 2 && y.cols == 4, "gelu output shape");
        check(approx_equal(y.data, expected), "gelu matches PyTorch gelu_new");
    }

    // 4. Softmax (numerically stable)
    {
        Tensor x(2, 4);
        x.data = {1.0f, 2.0f, 3.0f, 4.0f, 1000.0f, 1001.0f, 999.0f, 1000.0f};

        const Tensor y = softmax(x);
        const std::vector<float> expected = {
            0.0320586f, 0.0871443f, 0.2368828f, 0.6439143f,
            0.1966119f, 0.5344467f, 0.0723295f, 0.1966119f
        };
        check(y.rows == 2 && y.cols == 4, "softmax output shape");
        check(approx_equal(y.data, expected), "softmax matches PyTorch and is stable");

        Tensor empty_cols(2, 0);
        check(throws_invalid_arg([&]() { softmax(empty_cols); }), "softmax rejects zero cols");
    }

    return failures == 0 ? 0 : 1;
}
