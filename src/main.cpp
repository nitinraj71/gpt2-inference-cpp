#include <iostream>

#include "tensor.h"

int main() {
    Tensor a(2, 3);
    a.data = {1, 2, 3,
              4, 5, 6};

    Tensor b(3, 2);
    b.data = {7, 8,
              9, 10,
              11, 12};

    const Tensor c = matmul(a, b);

    for (std::size_t i = 0; i < c.rows; ++i) {
        for (std::size_t j = 0; j < c.cols; ++j) {
            std::cout << c.at(i, j) << ' ';
        }
        std::cout << '\n';
    }
    return 0;
}
