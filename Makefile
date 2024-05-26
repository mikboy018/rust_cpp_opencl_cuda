all: rust cpp

rust:
	cargo build --release

cpp:
	nvcc cuda_src/main.cu -o cuda_cpp

clean:
	cargo clean; rm cuda_cpp

test: test_rust test_cpp

test_rust: rust
	./target/release/oclcudarc

test_cpp: cpp
	./cuda_cpp