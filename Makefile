all: rust cpp

rust:
	cargo build --release

cpp:
	nvcc cuda_src/main.cu -o cuda_cpp

clean:
	cargo clean; rm cuda_cpp