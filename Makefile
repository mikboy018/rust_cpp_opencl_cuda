all: rust cpp

rust:
	cargo build --release

cpp:
	nvcc -DCL_TARGET_OPENCL_VERSION=300 cpp_src/main.cu -o cuda_cpp -lOpenCL

clean:
	cargo clean; rm cuda_cpp

test: test_rust test_cpp

test_rust: rust
	./target/release/oclcudarc

test_cpp: cpp
	./cuda_cpp