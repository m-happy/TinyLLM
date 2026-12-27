#include "Tensor.h"

#include <cassert>
#include <iostream>
#include <stdexcept>

void testTensor() {
    Tensor A({2, 3, 4});

    assert(A.rank() == 3);
    assert(A.numel() == 24);

    assert(A.strides()[0] == 12);
    assert(A.strides()[1] == 4);
    assert(A.strides()[2] == 1);

    std::cout << "[PASS] Tensor creation\n";
}

void testTranspose() {
    Tensor A({2, 3});

    for (size_t i = 0; i < A.numel(); ++i) {
        A.data()[i] = static_cast<float>(i + 1);
    }

    auto B = A.view().transpose(0, 1);

    assert(B.data() == A.data());

    assert(B.shape()[0] == 3);
    assert(B.shape()[1] == 2);

    assert(B.strides()[0] == 1);
    assert(B.strides()[1] == 3);

    assert(B.at({0, 1}) == 4);
    assert(B.at({2, 1}) == 6);

    assert(!B.isContiguous());

    std::cout << "[PASS] Transpose\n";
}

void testReshape() {
    Tensor A({4, 4});

    for (size_t i = 0; i < A.numel(); ++i) {
        A.data()[i] = static_cast<float>(i + 1);
    }

    auto B = A.view().reshape({2, 8});

    assert(B.numel() == 16);
    assert(B.isContiguous());

    assert(B.data() == A.data());

    assert(B.at({0, 7}) == 8);
    assert(B.at({1, 0}) == 9);

    auto C = B.reshape({16});

    assert(C.at({15}) == 16);

    std::cout << "[PASS] Reshape\n";
}

void testSlice() {
    Tensor A({4, 4});

    for (size_t i = 0; i < A.numel(); ++i) {
        A.data()[i] = static_cast<float>(i + 1);
    }

    auto V = A.view();

    auto B = V.slice(0, 1, 3);

    assert(B.at({0, 0}) == 5);
    assert(B.at({1, 3}) == 12);
    assert(B.isContiguous());

    auto C = V.slice(1, 1, 3);

    assert(C.at({0, 0}) == 2);
    assert(C.at({1, 1}) == 7);
    assert(!C.isContiguous());

    auto D = V.slice(1, 0, 4, 2);

    assert(D.at({0, 0}) == 1);
    assert(D.at({0, 1}) == 3);
    assert(D.at({3, 1}) == 15);

    B.at({0, 0}) = 100;

    assert(A.at({1, 0}) == 100);

    std::cout << "[PASS] Slice\n";
}

void testChainedOperations() {
    Tensor A({4, 4});

    for (size_t i = 0; i < A.numel(); ++i) {
        A.data()[i] = static_cast<float>(i + 1);
    }

    auto B = A.view()
                 .transpose(0, 1)
                 .slice(0, 1, 3);

    assert(B.at({0, 0}) == 2);
    assert(B.at({1, 3}) == 15);

    std::cout << "[PASS] Chained operations\n";
}

void testInvalidOperations() {
    Tensor A({2, 3});

    auto V = A.view();

    bool caught = false;

    try {
        V.reshape({5});
    } catch (const std::invalid_argument&) {
        caught = true;
    }

    assert(caught);

    caught = false;

    try {
        V.slice(0, 0, 5);
    } catch (const std::out_of_range&) {
        caught = true;
    }

    assert(caught);

    caught = false;

    try {
        V.at({0, 3});
    } catch (const std::out_of_range&) {
        caught = true;
    }

    assert(caught);

    std::cout << "[PASS] Invalid operations\n";
}

int main() {
    testTensor();
    testTranspose();
    testReshape();
    testSlice();
    testChainedOperations();
    testInvalidOperations();

    std::cout << "\nAll tests passed!\n";
}