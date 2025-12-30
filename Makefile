.PHONY: both_rust ocl_rust cpp

all: both_rust ocl_rust cpp

ocl_rust:
	cd ocl_rust && cargo build --release --no-default-features --features opencl

both_rust:
	cd both_rust && cargo build --release --features cuda

cpp:
	nvcc -DCL_TARGET_OPENCL_VERSION=300 cpp_src/main.cu -o cuda_cpp -lOpenCL

clean:
	cd both_rust && cargo clean && cd ../ocl_rust && cargo clean && cd .. &&  rm cuda_cpp

test: test_both_rust test_cpp

test_both_rust: both_rust
	cd both_rust && ./target/release/oclcudarc

test_ocl_rust: ocl_rust
	cd ocl_rust && ./target/release/rust_opencl

test_cpp: cpp
	./cuda_cpp