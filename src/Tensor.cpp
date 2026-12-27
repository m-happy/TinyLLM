#include "Tensor.h"
#include <iostream>


// Implement the Tensor class methods here
const std::vector<size_t>& Tensor::shape() const {
    return shape_;
}

// Implement the Tensor class constructors and methods here
Tensor::Tensor(
    const std::vector<size_t>& shape
) : shape_(shape) {
    const size_t total = computeStrides();
    data_.resize(total, 0.0f);
}

size_t Tensor::computeStrides() {
    strides_.resize(shape_.size());

    size_t stride = 1;

    for (size_t i = shape_.size(); i-- > 0;) {
        strides_[i] = stride;
        stride *= shape_[i];
    }

    return stride;
}

size_t Tensor::numel() const {
    return data_.size();
}

size_t Tensor::computeOffset(const std::vector<size_t>& indices) const {
    size_t offset = 0;
    for (size_t i = 0; i < indices.size(); ++i) {
        offset += indices[i] * strides_[i];
    }
    return offset;
}


size_t Tensor::rank() const {
    return shape_.size();
}

const std::vector<size_t>& Tensor::strides() const {
    return strides_;
}

float* Tensor::data() {
    return data_.data();
}

const float* Tensor::data() const {
    return data_.data();
}

const float& Tensor::at(const std::vector<size_t>& indices) const {
    size_t offset = computeOffset(indices);
    return data_[offset];
}

float& Tensor::at(const std::vector<size_t>& indices) {
    size_t offset = computeOffset(indices);
    return data_[offset];
}

TensorView Tensor::view() & {
    return TensorView(
        data_.data(),
        shape_,
        strides_
    );
}
