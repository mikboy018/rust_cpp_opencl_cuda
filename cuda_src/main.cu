#include <stdio.h>
#include <chrono>

__global__ void addVal(float * array, float val, size_t N){
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = gridDim.x * blockDim.x;

    for(int i = x; i < N; i+=stride){
        array[i] += val;
    }
}

void launchKernel(uint loopCount, size_t dim){
    float * h_array, * d_array;
    h_array = (float*)malloc(sizeof(float)*dim);
    cudaMalloc(&d_array,sizeof(float)*dim);
    cudaDeviceSynchronize();

    auto start = std::chrono::high_resolution_clock::now();

    for(uint i = 0; i < loopCount; ++i){
        addVal<<<int(dim/512),512>>>(d_array,12345.0f,dim);
        cudaDeviceSynchronize();
    }

    auto stop = std::chrono::high_resolution_clock::now();
    auto tm_duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
    cudaMemcpy(h_array,d_array,sizeof(float)*dim,cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    cudaFree(d_array);
    printf("\tEnd\nThe value at index [%lu] is now %f !\n",dim-1,h_array[dim-1]);
    printf("Total Runtime %lu, Average Runtime %lu\n",tm_duration,tm_duration/loopCount);
    free(h_array);
}

int main(int argc, char * argv[]){

    size_t dim = 1<<30;
    printf("Testing dim %lu\n",dim);
    launchKernel(1,dim);
    launchKernel(100,dim);
    launchKernel(1000,dim);    
}