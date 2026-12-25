#include <iostream>
#include <stdexcept>
#include <vector>

#include "tensor.h"

static int failures = 0;

static void check(bool ok, const char* name) {
    std::cout << (ok ? "PASS " : "FAIL ") << name << '\n';
    if (!ok) ++failures;
}

int main() {
    Tensor a(2, 3);
    a.data = {1, 2, 3, 4, 5, 6};
    Tensor b(3, 2);
    b.data = {7, 8, 9, 10, 11, 12};

    const Tensor c = matmul(a, b);
    check(c.rows == 2 && c.cols == 2, "output shape");
    check(c.data == std::vector<float>{58, 64, 139, 154}, "output values");

    Tensor identity(3, 3);
    identity.data = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    check(matmul(a, identity).data == a.data, "identity");

    bool threw = false;
    try {
        matmul(a, a);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "shape mismatch is rejected");

    return failures == 0 ? 0 : 1;
}
