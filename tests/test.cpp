#include "Tensor.h"

#include <iostream>
#include <cassert>

int main() {
    Tensor A({2, 3});

    for (size_t i = 0; i < A.numel(); ++i) {
        A.data()[i] = static_cast<float>(i + 1);
    }

    auto B = A.view();

    auto C = B.transpose(0, 1);

    assert(B.data() == C.data());

    assert(B.isContiguous());
    assert(!C.isContiguous());

    assert(C.shape()[0] == 3);
    assert(C.shape()[1] == 2);

    assert(C.strides()[0] == 1);
    assert(C.strides()[1] == 3);

    assert(C.at({0, 0}) == 1);
    assert(C.at({0, 1}) == 4);

    assert(C.at({1, 0}) == 2);
    assert(C.at({1, 1}) == 5);

    assert(C.at({2, 0}) == 3);
    assert(C.at({2, 1}) == 6);

    C.at({1, 0}) = 100;

    assert(A.at({0, 1}) == 100);

    auto D = C.transpose(0, 1);

    assert(D.isContiguous());
    assert(D.shape() == A.shape());
    assert(D.strides() == A.strides());

    std::cout << "All tests passed!\n";
}