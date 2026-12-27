#pragma once

#include <cstddef>
#include <vector>

class TensorView {
private:
    float* data_;

    std::vector<size_t> shape_;
    std::vector<size_t> strides_;

    size_t computeOffset(
        const std::vector<size_t>& indices
    ) const;

public:
    TensorView(
        float* data,
        const std::vector<size_t>& shape,
        const std::vector<size_t>& strides
    );

    size_t rank() const;
    size_t numel() const;

    const std::vector<size_t>& shape() const;
    const std::vector<size_t>& strides() const;

    float* data();
    const float* data() const;

    float& at(
        const std::vector<size_t>& indices
    );

    const float& at(
        const std::vector<size_t>& indices
    ) const;

    TensorView transpose(
        size_t dim0,
        size_t dim1
    ) const;

    bool isContiguous() const;

    TensorView reshape(
        const std::vector<size_t>& newShape
    ) const;

    TensorView slice(
        size_t dim,
        size_t start,
        size_t end,
        size_t step = 1
    ) const;
};