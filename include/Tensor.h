#pragma once

#include <cstddef>
#include <vector>
#include "TensorView.h"

class Tensor {
private:
    std::vector<float> data_;
    std::vector<size_t> shape_;
    std::vector<size_t> strides_;

    size_t computeStrides();

    size_t computeOffset(
        const std::vector<size_t>& indices
    ) const;

public:
    explicit Tensor(
        const std::vector<size_t>& shape
    );

    size_t numel() const;
    size_t rank() const;

    const std::vector<size_t>& shape() const;
    const std::vector<size_t>& strides() const;

    float* data();
    const float* data() const;

    float& at(const std::vector<size_t>& indices);

    const float& at(
        const std::vector<size_t>& indices
    ) const;

    TensorView view() &;

    TensorView view() && = delete;
};