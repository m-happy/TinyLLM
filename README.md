# TinyLLM

A CPU-based Large Language Model inference engine built from scratch
in modern C++20.

TinyLLM explores the implementation of language model inference from
fundamental tensor operations to complete transformer architectures,
with an emphasis on computer architecture, compiler optimizations,
memory efficiency and numerical computing.

## Objectives

- Implement an LLM inference engine from first principles.
- Build a lightweight tensor computation library.
- Understand transformer architectures at the implementation level.
- Optimize CPU inference using SIMD and multithreading.
- Explore LLVM-based compiler optimizations and kernel generation.
- Minimize external computational dependencies.

## Features

### Tensor Engine

- [x] Contiguous tensor storage
- [x] Arbitrary-rank tensors
- [x] Shape and stride computation
- [x] Multidimensional indexing
- [x] Non-owning tensor views
- [x] Zero-copy transpose
- [x] Reshape
- [x] Slicing
- [ ] Broadcasting

### Mathematical Operations

- [x] Dot product
- [x] Matrix-vector multiplication
- [ ] Element-wise arithmetic
- [ ] Matrix-matrix multiplication
- [ ] Softmax
- [ ] Activation functions

### Neural Network Components

- [ ] Linear layers
- [ ] Token embeddings
- [ ] RMSNorm
- [ ] Rotary positional embeddings (RoPE)
- [ ] Multi-head attention
- [ ] SwiGLU
- [ ] Transformer decoder

### Inference

- [ ] Tokenization
- [ ] Pretrained weight loading
- [ ] Autoregressive generation
- [ ] KV cache
- [ ] Temperature sampling
- [ ] Top-k and Top-p sampling

### Performance Optimization

- [ ] Performance benchmarking
- [ ] Cache-aware kernels
- [ ] SIMD vectorization
- [ ] Multithreading
- [ ] Operator fusion
- [ ] INT8 and INT4 quantization
- [ ] LLVM IR analysis
- [ ] LLVM-based kernel generation

## Project Structure

```text
tinyllm/
├── include/
│   ├── Tensor.h
│   └── TensorView.h
├── src/
│   ├── Tensor.cpp
│   ├── TensorView.cpp
│   └── main.cpp
├── tests/
│   └── TensorTest.cpp
├── models/
└── README.md
```

## Requirements

- C++20-compatible compiler
- Clang or GCC
- Linux / WSL

No GPU is required.

## Building

```bash
clang++ -std=c++20 -O2 \
    -Iinclude \
    src/main.cpp \
    src/Tensor.cpp \
    src/TensorView.cpp \
    -o tinyllm
```

## Running Tests

```bash
clang++ -std=c++20 -O0 -g \
    -Wall -Wextra -Wpedantic \
    -fsanitize=address,undefined \
    -fno-omit-frame-pointer \
    -Iinclude \
    tests/TensorTest.cpp \
    src/Tensor.cpp \
    src/TensorView.cpp \
    -o tensor_test

./tensor_test
```

## Usage

```cpp
#include "Tensor.h"

int main() {
    Tensor A({2, 3});

    for (size_t i = 0; i < A.numel(); ++i) {
        A.data()[i] = static_cast<float>(i + 1);
    }

    auto B = A.view().transpose(0, 1);

    auto C = A.view().reshape({3, 2});

    auto D = A.view().slice(1, 0, 2);
}
```

## Design Principles

- Explicit memory ownership through RAII.
- Separation of tensor storage and tensor computation.
- Zero-copy transformations wherever possible.
- Correctness-first reference implementations.
- Performance improvements guided by measurement.
- Independent validation of optimized kernels.

## Development Roadmap

| Version | Milestone |
|---------|-----------|
| v0.1.0 | Tensor engine |
| v0.2.0 | Broadcasting and element-wise operators |
| v0.3.0 | Matrix multiplication |
| v0.4.0 | Neural network layers |
| v0.5.0 | Tokenization and embeddings |
| v0.6.0 | Self-attention |
| v0.7.0 | Transformer decoder |
| v0.8.0 | Pretrained model loading |
| v0.9.0 | Text generation and KV cache |
| v1.0.0 | End-to-end CPU inference |

## Performance Engineering

Future optimization work will investigate:

- Arithmetic intensity and Roofline analysis
- Memory bandwidth utilization
- Cache locality and blocking
- Loop transformations
- Instruction-level parallelism
- LLVM auto-vectorization
- Register pressure
- Quantization

## Project Status

Under active development.