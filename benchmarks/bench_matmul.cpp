#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

#include "tensor.h"

namespace {

Tensor matmul_ijk(const Tensor& a, const Tensor& b) {
    Tensor c(a.rows, b.cols);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t j = 0; j < b.cols; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < a.cols; ++k) {
                sum += a.at(i, k) * b.at(k, j);
            }
            c.at(i, j) = sum;
        }
    }
    return c;
}

Tensor matmul_ikj(const Tensor& a, const Tensor& b) {
    return matmul(a, b);
}

Tensor make_filled(std::size_t rows, std::size_t cols, float scale) {
    Tensor t(rows, cols);
    for (std::size_t i = 0; i < t.data.size(); ++i) {
        t.data[i] = scale * static_cast<float>((i % 97) - 48);
    }
    return t;
}

template <typename Fn>
double median_ms(Fn&& fn, int runs = 5) {
    fn();  // warmup
    std::vector<double> times;
    times.reserve(runs);
    for (int r = 0; r < runs; ++r) {
        const auto start = std::chrono::steady_clock::now();
        Tensor out = fn();
        const auto end = std::chrono::steady_clock::now();
        volatile float sink = out.data.empty() ? 0.0f : out.data[0];
        (void)sink;
        times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    std::sort(times.begin(), times.end());
    return times[runs / 2];
}

struct Case {
    std::size_t m;
    std::size_t k;
    std::size_t n;
};

}  // namespace

int main() {
    const std::vector<Case> cases = {
        {128, 128, 128},
        {256, 256, 256},
        {512, 512, 512},
        {1024, 1024, 1024},
        {64, 768, 2304},
        {128, 768, 3072},
    };

    std::cout << std::left << std::setw(22) << "Shape (M x K x N)"
              << std::right << std::setw(12) << "i-j-k (ms)"
              << std::setw(12) << "i-k-j (ms)"
              << std::setw(14) << "i-j-k GFLOP/s"
              << std::setw(14) << "i-k-j GFLOP/s"
              << std::setw(10) << "Speedup" << '\n';
    std::cout << std::string(84, '-') << '\n';

    for (const auto& c : cases) {
        const Tensor a = make_filled(c.m, c.k, 0.01f);
        const Tensor b = make_filled(c.k, c.n, 0.01f);

        const Tensor ref = matmul_ijk(a, b);
        const Tensor opt = matmul_ikj(a, b);
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < ref.data.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ref.data[i] - opt.data[i]));
        }
        if (max_diff > 1e-2f) {
            std::cerr << "Mismatch for " << c.m << "x" << c.k << "x" << c.n
                      << ": max_diff=" << max_diff << '\n';
            return 1;
        }

        const double t_ijk = median_ms([&]() { return matmul_ijk(a, b); });
        const double t_ikj = median_ms([&]() { return matmul_ikj(a, b); });

        const double flops = 2.0 * static_cast<double>(c.m) * c.k * c.n;
        const double gflops_ijk = flops / (t_ijk * 1e6);
        const double gflops_ikj = flops / (t_ikj * 1e6);
        const double speedup = t_ijk / t_ikj;

        const std::string label =
            std::to_string(c.m) + "x" + std::to_string(c.k) + "x" + std::to_string(c.n);

        std::cout << std::left << std::setw(22) << label
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(12) << t_ijk
                  << std::setw(12) << t_ikj
                  << std::setprecision(2)
                  << std::setw(14) << gflops_ijk
                  << std::setw(14) << gflops_ikj
                  << std::setw(9) << speedup << "x\n";
    }

    return 0;
}
