# RUST: OpenCL vs CUDA

## Background

The intention of this is to hold a few simplistic test cases, starting with single kernel operations, and moving into more complex task-graphs where possible. Runtimes are provided at the end of each run. May consider C++ vs RUST in this repo, as well.

## Build/Run Instructions

```
cargo build --release; ./target/release/oclcudarc
```