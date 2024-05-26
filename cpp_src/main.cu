#include <stdio.h>
#include <chrono>

extern "C" __global__ void addVal(float * array, float val, size_t N){
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = gridDim.x * blockDim.x;

    for(int i = x; i < N; i+=stride){
        array[i] += val;
    }
}

void launchOpenCLKernel(uint loopCount, size_t dim){
    printf("***************************************\n");
    printf("CUDA Kernel [from C++] %u iterations, %lu array size.\n",loopCount,dim);
    printf("TODO\n");
    printf("***************************************\n");
}

void launchCUDAKernel(uint loopCount, size_t dim){
    printf("***************************************\n");
    printf("CUDA Kernel [from C++] %u iterations, %lu array size.\n",loopCount,dim);
    float * h_array, * d_array;
    h_array = (float*)malloc(sizeof(float)*dim);
    cudaMalloc(&d_array,sizeof(float)*dim);
    cudaDeviceSynchronize();
    printf("\tBegin\n");
    auto start = std::chrono::system_clock::now();

    for(uint i = 0; i < loopCount; ++i){
        addVal<<<int(dim/512),512>>>(d_array,12345.0f,dim);
    }
    cudaDeviceSynchronize();

    printf("\tEnd\n");
    
    cudaMemcpy(h_array,d_array,sizeof(float)*dim,cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    auto stop = std::chrono::system_clock::now();
    auto tm_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
    cudaFree(d_array);
    printf("The value at index [%lu] is now %f !\n",dim-1,h_array[dim-1]);
    printf("Total Runtime %lu, Average Runtime %lu\n",tm_duration,tm_duration/loopCount);
    free(h_array);
    printf("***************************************\n");
}

int main(int argc, char * argv[]){

    size_t dim = 1<<30;
    launchOpenCLKernel(1,dim);
    launchCUDAKernel(1,dim);
    launchOpenCLKernel(100,dim);
    launchCUDAKernel(100,dim);
    launchOpenCLKernel(1000,dim);
    launchCUDAKernel(1000,dim);    
}