#include "TensorView.h"
#include <iostream>
#include <stdexcept>
#include <limits>
#include <utility>

TensorView::TensorView(
    float* data,
    const std::vector<size_t>& shape,
    const std::vector<size_t>& strides
) : data_(data), shape_(shape), strides_(strides) {

    if (shape_.size() != strides_.size()) {
        throw std::invalid_argument(
            "Shape and strides rank mismatch"
        );
    }

    if (data_ == nullptr && numel() != 0) {
        throw std::invalid_argument(
            "Null storage for non-empty tensor"
        );
    }
}

size_t TensorView::rank() const {
    return shape_.size();
}

size_t TensorView::numel() const {
    size_t total = 1;
    for (size_t dim : shape_) {
        total *= dim;
    }
    return total;
}

const std::vector<size_t>& TensorView::shape() const {
    return shape_;
}

const std::vector<size_t>& TensorView::strides() const {
    return strides_;
}

float* TensorView::data() {
    return data_;
}

const float* TensorView::data() const {
    return data_;
}

float& TensorView::at(
    const std::vector<size_t>& indices
) {
    size_t offset = computeOffset(indices);
    return data_[offset];
}

const float& TensorView::at(
    const std::vector<size_t>& indices
) const {
    size_t offset = computeOffset(indices);
    return data_[offset];
}

size_t TensorView::computeOffset(
    const std::vector<size_t>& indices
) const {
    if (indices.size() != rank()) {
        throw std::invalid_argument(
            "Incorrect number of indices"
        );
    }

    size_t offset = 0;

    for (size_t i = 0; i < rank(); ++i) {
        if (indices[i] >= shape_[i]) {
            throw std::out_of_range(
                "Tensor index out of bounds"
            );
        }

        offset += indices[i] * strides_[i];
    }

    return offset;
}

TensorView TensorView::transpose(
    size_t dim0,
    size_t dim1
) const {
    if (dim0 >= rank() || dim1 >= rank()) {
        throw std::out_of_range(
            "Invalid transpose dimension"
        );
    }

    TensorView result = *this;

    std::swap(result.shape_[dim0],
              result.shape_[dim1]);

    std::swap(result.strides_[dim0],
              result.strides_[dim1]);

    return result;
}

bool TensorView::isContiguous() const {
    if (numel() == 0) {
        return true;
    }

    size_t expected = 1;

    for (size_t i = rank(); i-- > 0;) {
        if (shape_[i] == 1) {
            continue;
        }

        if (strides_[i] != expected) {
            return false;
        }

        expected *= shape_[i];
    }

    return true;
}

TensorView TensorView::reshape(
    const std::vector<size_t>& newShape
) const {
    if (!isContiguous()) {
        throw std::runtime_error(
            "Cannot reshape a non-contiguous tensor"
        );
    }

    std::vector<size_t> newStrides(newShape.size());

    size_t stride = 1;

    for (size_t i = newShape.size(); i-- > 0;) {
        newStrides[i] = stride;

        if (newShape[i] != 0 &&
            stride > std::numeric_limits<size_t>::max()
                         / newShape[i]) {
            throw std::overflow_error(
                "Reshape size overflow"
            );
        }

        stride *= newShape[i];
    }

    if (stride != numel()) {
        throw std::invalid_argument(
            "Reshape element count mismatch"
        );
    }

    return TensorView(
        data_,
        newShape,
        newStrides
    );
}

TensorView TensorView::slice(
    size_t dim,
    size_t start,
    size_t end,
    size_t step
) const {
    if (dim >= rank()) {
        throw std::out_of_range(
            "Invalid slice dimension"
        );
    }

    if (step == 0) {
        throw std::invalid_argument(
            "Slice step cannot be zero"
        );
    }

    if (start > end || end > shape_[dim]) {
        throw std::out_of_range(
            "Invalid slice range"
        );
    }

    TensorView result = *this;

    const size_t length = end - start;

    const size_t count =
        length / step + (length % step != 0);

    result.shape_[dim] = count;

    if (result.numel() != 0) {
        result.data_ += start * strides_[dim];
    }

    if (strides_[dim] >
        std::numeric_limits<size_t>::max() / step) {
        throw std::overflow_error(
            "Slice stride overflow"
        );
    }

    result.strides_[dim] *= step;

    return result;
}