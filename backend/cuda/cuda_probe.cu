#include <cuda_runtime.h>
#include <cstdio>
#include <iostream>

int main() {
    int count=0;
    cudaError_t err=cudaGetDeviceCount(&count);
    std::cout << "cuda_runtime_status=" << cudaGetErrorString(err) << "\n";
    if(err!=cudaSuccess || count==0) {std::cout<<"cuda_devices=0\n";return 0;}
    std::cout << "cuda_devices=" << count << "\n";
    for(int i=0;i<count;++i) {
        cudaDeviceProp p{};
        err=cudaGetDeviceProperties(&p,i);
        if(err!=cudaSuccess){std::cerr<<"device "<<i<<": "<<cudaGetErrorString(err)<<"\n";continue;}
        std::size_t free_b=0,total_b=0;
        cudaSetDevice(i); cudaMemGetInfo(&free_b,&total_b);
        std::cout << "device="<<i<<" name="<<p.name
                  <<" compute_capability="<<p.major<<"."<<p.minor
                  <<" sm_count="<<p.multiProcessorCount
                  <<" global_mem_bytes="<<p.totalGlobalMem
                  <<" free_mem_bytes="<<free_b
                  <<" warp_size="<<p.warpSize
                  <<" max_threads_per_block="<<p.maxThreadsPerBlock
                  <<" shared_mem_per_block="<<p.sharedMemPerBlock
                  <<" async_engine_count="<<p.asyncEngineCount
                  <<" concurrent_kernels="<<(p.concurrentKernels?"yes":"no")
                  <<" tensor_core_arch_hint="<<(p.major>=7?"architecture_supports_tensor_cores":"not_indicated_by_compute_capability")
                  <<"\n";
    }
    return 0;
}
