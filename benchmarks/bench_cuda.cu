#include "../backend/cuda/cuda_kernels.hpp"
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace osmium::cuda_backend;
static void check(cudaError_t e,const char* m){if(e!=cudaSuccess)throw std::runtime_error(std::string(m)+": "+cudaGetErrorString(e));}
static float time_matmul(std::size_t n,int warmup,int iters,std::size_t& allocation_delta){
    std::size_t free_before=0,total_bytes=0;device_memory_info(free_before,total_bytes);
    std::vector<float>a(n*n,0.001f),b(n*n,0.002f);void *da=allocate(a.size()*4),*db=allocate(b.size()*4),*dc=allocate(a.size()*4);
    std::size_t free_alloc=0;device_memory_info(free_alloc,total_bytes);allocation_delta=free_before-free_alloc;
    copy_host_to_device(da,a.data(),a.size()*4);copy_host_to_device(db,b.data(),b.size()*4);synchronize();
    for(int i=0;i<warmup;++i)matmul(static_cast<float*>(da),static_cast<float*>(db),static_cast<float*>(dc),n,n,n);
    synchronize();cudaEvent_t start,stop;check(cudaEventCreate(&start),"event create");check(cudaEventCreate(&stop),"event create");
    check(cudaEventRecord(start),"event record");for(int i=0;i<iters;++i)matmul(static_cast<float*>(da),static_cast<float*>(db),static_cast<float*>(dc),n,n,n);check(cudaEventRecord(stop),"event record");check(cudaEventSynchronize(stop),"event sync");float total=0;check(cudaEventElapsedTime(&total,start,stop),"event elapsed");
    check(cudaEventDestroy(start),"event destroy");check(cudaEventDestroy(stop),"event destroy");deallocate(da);deallocate(db);deallocate(dc);return total/iters;
}
static float time_attention(std::size_t seq,std::size_t dim,int warmup,int iters){
    std::size_t n=seq*dim;std::vector<float> hq(n,.01f),hk(n,.02f),hv(n,.03f);void *q=allocate(n*4),*k=allocate(n*4),*v=allocate(n*4),*o=allocate(n*4);
    copy_host_to_device(q,hq.data(),n*4);copy_host_to_device(k,hk.data(),n*4);copy_host_to_device(v,hv.data(),n*4);synchronize();
    for(int i=0;i<warmup;++i)attention_forward(static_cast<float*>(q),static_cast<float*>(k),static_cast<float*>(v),static_cast<float*>(o),1,1,seq,dim);synchronize();
    cudaEvent_t start,stop;check(cudaEventCreate(&start),"event create");check(cudaEventCreate(&stop),"event create");check(cudaEventRecord(start),"event record");
    for(int i=0;i<iters;++i)attention_forward(static_cast<float*>(q),static_cast<float*>(k),static_cast<float*>(v),static_cast<float*>(o),1,1,seq,dim);
    check(cudaEventRecord(stop),"event record");check(cudaEventSynchronize(stop),"event sync");float total=0;check(cudaEventElapsedTime(&total,start,stop),"event elapsed");
    check(cudaEventDestroy(start),"event destroy");check(cudaEventDestroy(stop),"event destroy");deallocate(q);deallocate(k);deallocate(v);deallocate(o);return total/iters;
}
int main(){
    if(!available()){std::cout<<"SKIP: CUDA device unavailable; no benchmark measured.\n";return 0;}
    try{std::size_t free0,total0;device_memory_info(free0,total0);std::cout<<"cuda_runtime="<<runtime_version()<<" free_vram_bytes="<<free0<<" total_vram_bytes="<<total0<<"\n";
        const int warm=2,iters=10;std::cout<<"warmup="<<warm<<" iterations="<<iters<<" dtype=fp32 tensor_core_kernel_used=no (naive reference CUDA kernel)\n";
        for(std::size_t n:{128u,256u,512u}){std::size_t allocated=0;float ms=time_matmul(n,warm,iters,allocated);double flops=2.0*n*n*n;std::cout<<"matmul="<<n<<"x"<<n<<"x"<<n<<" avg_ms="<<ms<<" GFLOP/s="<<flops/(ms*1e6)<<" measured_free_vram_delta_during_alloc_bytes="<<allocated<<"\n";}
        for(std::size_t seq:{16u,32u,64u}){float ms=time_attention(seq,32,warm,iters);std::cout<<"attention_reference=B1,H1,S"<<seq<<",D32 avg_ms="<<ms<<" tensor_core_kernel_used=no\n";}
        std::cout<<"NOTE: wall clock is CUDA-event time for this low-performance correctness/reference kernel. Query nvidia-smi separately for whole-device utilization.\n";
    }catch(const std::exception&e){std::cerr<<"CUDA benchmark error: "<<e.what()<<"\n";return 1;}return 0;
}
