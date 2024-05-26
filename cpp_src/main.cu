#include <stdio.h>
#include <iostream>
#include <chrono>
#include <CL/cl.hpp>

// opencl example https://github.com/Dakkers/OpenCL-examples/blob/master/example00/main.cpp

extern "C" __global__ void addVal(float * array, float val, size_t N){
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = gridDim.x * blockDim.x;

    for(int i = x; i < N; i+=stride){
        array[i] += val;
    }
}

std::string OCL_KERNEL = ""
"__kernel void add(__global float* buffer, float scalar) {"
"    buffer[get_global_id(0)] += scalar;"
"}";

void launchOpenCLKernel(uint loopCount, size_t dim){
    printf("******************************************************************************\n");
    printf("OpenCL Kernel [from C++] %u iterations, %lu array size.\n",loopCount,dim);
    // get all platforms (drivers), e.g. NVIDIA
    std::vector<cl::Platform> all_platforms;
    cl::Platform::get(&all_platforms);

    if (all_platforms.size()==0) {
        printf(" No platforms found. Check OpenCL installation!\n");
        exit(1);
    }
    cl::Platform default_platform=all_platforms[0];
    //std::cout << "Using platform: "<<default_platform.getInfo<CL_PLATFORM_NAME>()<<"\n";

    // get default device (CPUs, GPUs) of the default platform
    std::vector<cl::Device> all_devices;
    default_platform.getDevices(CL_DEVICE_TYPE_ALL, &all_devices);
    if(all_devices.size()==0){
        std::cout<<" No devices found. Check OpenCL installation!\n";
        exit(1);
    }

    // use device[1] because that's a GPU; device[0] is the CPU
    cl::Device default_device=all_devices[0];
    //std::cout<< "Using device: "<<default_device.getInfo<CL_DEVICE_NAME>()<<"\n";

    // a context is like a "runtime link" to the device and platform;
    // i.e. communication is possible
    cl::Context context({default_device});

    // create the program that we want to execute on the device
    cl::Program::Sources sources;

    sources.push_back({OCL_KERNEL.c_str(), OCL_KERNEL.length()});

    cl::Program program(context, sources);
    if (program.build({default_device}) != CL_SUCCESS) {
        std::cout << "Error building: " << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(default_device) << std::endl;
        exit(1);
    }
    
    // create buffers on device (allocate space on GPU)
    cl::Buffer buffer_A(context, CL_MEM_READ_WRITE, sizeof(float) * dim);
    
    // create things on here (CPU)
    float * A = (float*)malloc(sizeof(float)*dim);
    for (size_t i=0; i<dim; i++) {
        A[i] = 0.0f;
    }
    
    // create a queue (a queue of commands that the GPU will execute)
    cl::CommandQueue queue(context, default_device);

    // push write commands to queue
    queue.enqueueWriteBuffer(buffer_A, CL_TRUE, 0, sizeof(int)*dim, A);
    //printf("launch kernel\n");
    // RUN ZE KERNEL
    // https://stackoverflow.com/questions/23992369/what-should-i-use-instead-of-clkernelfunctor
    //cl::KernelFunctor simple_add(cl::Kernel(program, "add"), queue, cl::NullRange);
    cl::Kernel simple_add(program, "add");
    simple_add.setArg(0, buffer_A);
    simple_add.setArg(1, 12345.0f);
    printf("\tBegin\n");
    auto start = std::chrono::system_clock::now();
    for(uint i = 0; i < loopCount; ++i){
        queue.enqueueNDRangeKernel(simple_add,0,dim,512);
        queue.flush();
    }
  
    float * h_A = (float*)malloc(sizeof(float)*dim);
    // read result from GPU to here
    queue.enqueueReadBuffer(buffer_A, CL_TRUE, 0, sizeof(int)*dim, h_A);
    auto stop = std::chrono::system_clock::now();
    auto tm_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
    printf("\tEnd\n");
    printf("The value at index [%lu] is now %f !\n",dim-1,h_A[dim-1]);
    printf("Total Runtime %lu, Average Runtime %lu\n",tm_duration,tm_duration/loopCount);
    printf("******************************************************************************\n");
}

void launchCUDAKernel(uint loopCount, size_t dim){
    printf("******************************************************************************\n");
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

    
    
    cudaMemcpy(h_array,d_array,sizeof(float)*dim,cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    auto stop = std::chrono::system_clock::now();
    auto tm_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
    cudaFree(d_array);
    printf("\tEnd\n");
    printf("The value at index [%lu] is now %f !\n",dim-1,h_array[dim-1]);
    printf("Total Runtime %lu, Average Runtime %lu\n",tm_duration,tm_duration/loopCount);
    free(h_array);
    printf("******************************************************************************\n");
}

int main(int argc, char * argv[]){

    size_t dim = 1<<24;
    launchOpenCLKernel(1,dim);
    launchCUDAKernel(1,dim);
    launchOpenCLKernel(100,dim);
    launchCUDAKernel(100,dim);
    launchOpenCLKernel(1000,dim);
    launchCUDAKernel(1000,dim);    
}