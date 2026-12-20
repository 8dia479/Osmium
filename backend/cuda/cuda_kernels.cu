#include "cuda_kernels.hpp"
#include "cuda_backend.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace osmium::cuda_backend {
namespace {

inline cudaStream_t as_stream(void* stream) { return reinterpret_cast<cudaStream_t>(stream); }
void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
}
void check_launch(const char* what) { check(cudaGetLastError(), what); }
constexpr unsigned kThreads = 256;
std::size_t checked_product(std::size_t a,std::size_t b,const char* what) {
    if(b && a>std::numeric_limits<std::size_t>::max()/b) throw std::overflow_error(std::string("CUDA ")+what+": size overflow");
    return a*b;
}
unsigned blocks_for(std::size_t n) {
    std::size_t blocks=n/kThreads+(n%kThreads?1:0);
    return static_cast<unsigned>(std::max<std::size_t>(1,std::min<std::size_t>(blocks,65535)));
}

__global__ void binary_kernel(const float* a,const float* b,float* out,std::size_t n,char op) {
    std::size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    std::size_t stride=blockDim.x*gridDim.x;
    for(;i<n;i+=stride) out[i]=op=='+'?a[i]+b[i]:(op=='-'?a[i]-b[i]:a[i]*b[i]);
}
__global__ void scalar_kernel(const float* a,float value,float* out,std::size_t n,char op) {
    std::size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    std::size_t stride=blockDim.x*gridDim.x;
    for(;i<n;i+=stride) out[i]=op=='+'?a[i]+value:a[i]*value;
}
__global__ void unary_kernel(const float* a,float* out,std::size_t n,int op) {
    std::size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    std::size_t stride=blockDim.x*gridDim.x;
    for(;i<n;i+=stride) {
        float x=a[i];
        switch(op) {
            case 0: out[i]=x>0.0f?x:0.0f; break;
            case 1: out[i]=1.0f/(1.0f+expf(-x)); break;
            case 2: out[i]=tanhf(x); break;
            case 3: out[i]=expf(x); break;
            default: out[i]=logf(x); break;
        }
    }
}
__global__ void sum_kernel(const float* a,float* out,std::size_t n) {
    __shared__ float partial[kThreads];
    unsigned t=threadIdx.x; float v=0.0f;
    for(std::size_t i=t;i<n;i+=blockDim.x) v+=a[i];
    partial[t]=v; __syncthreads();
    for(unsigned s=blockDim.x/2;s>0;s>>=1) { if(t<s) partial[t]+=partial[t+s]; __syncthreads(); }
    if(t==0) out[0]=partial[0];
}
__global__ void matmul_kernel(const float* a,const float* b,float* out,std::size_t m,std::size_t k,std::size_t n) {
    std::size_t idx=blockIdx.x*blockDim.x+threadIdx.x;
    std::size_t total=m*n, stride=blockDim.x*gridDim.x;
    for(;idx<total;idx+=stride) {
        std::size_t row=idx/n,col=idx%n; float sum=0.0f;
        for(std::size_t p=0;p<k;++p) sum+=a[row*k+p]*b[p*n+col];
        out[idx]=sum;
    }
}
__global__ void rms_norm_kernel(const float* x,const float* w,float* out,std::size_t rows,std::size_t cols,float eps) {
    __shared__ float partial[kThreads];
    std::size_t row=blockIdx.x; unsigned t=threadIdx.x;
    if(row>=rows) return;
    float sum=0.0f; for(std::size_t c=t;c<cols;c+=blockDim.x) {float v=x[row*cols+c];sum+=v*v;}
    partial[t]=sum; __syncthreads();
    for(unsigned s=blockDim.x/2;s>0;s>>=1) {if(t<s) partial[t]+=partial[t+s];__syncthreads();}
    float inv=rsqrtf(partial[0]/static_cast<float>(cols)+eps);
    for(std::size_t c=t;c<cols;c+=blockDim.x) out[row*cols+c]=x[row*cols+c]*inv*w[c];
}
__global__ void embedding_kernel(const float* w,const int* ids,float* out,std::size_t count,std::size_t vocab,std::size_t dim) {
    std::size_t idx=blockIdx.x*blockDim.x+threadIdx.x;
    std::size_t total=count*dim, stride=blockDim.x*gridDim.x;
    for(;idx<total;idx+=stride) {
        std::size_t row=idx/dim,col=idx%dim; int id=ids[row];
        out[idx]=(id>=0 && static_cast<std::size_t>(id)<vocab)?w[static_cast<std::size_t>(id)*dim+col]:CUDART_NAN_F;
    }
}
__global__ void softmax_rows_kernel(const float* x,float* y,std::size_t rows,std::size_t cols) {
    __shared__ float shared[kThreads];
    std::size_t row=blockIdx.x; unsigned t=threadIdx.x; if(row>=rows) return;
    float mx=-CUDART_INF_F;
    for(std::size_t c=t;c<cols;c+=blockDim.x) mx=fmaxf(mx,x[row*cols+c]);
    shared[t]=mx; __syncthreads();
    for(unsigned s=blockDim.x/2;s>0;s>>=1){if(t<s)shared[t]=fmaxf(shared[t],shared[t+s]);__syncthreads();}
    mx=shared[0]; float sum=0.0f;
    for(std::size_t c=t;c<cols;c+=blockDim.x) sum+=expf(x[row*cols+c]-mx);
    shared[t]=sum; __syncthreads();
    for(unsigned s=blockDim.x/2;s>0;s>>=1){if(t<s)shared[t]+=shared[t+s];__syncthreads();}
    float inv=1.0f/shared[0];
    for(std::size_t c=t;c<cols;c+=blockDim.x) y[row*cols+c]=expf(x[row*cols+c]-mx)*inv;
}
__global__ void ce_rows_kernel(const float* x,const int* target,float* rowloss,std::size_t rows,std::size_t cols) {
    __shared__ float shared[kThreads];
    std::size_t row=blockIdx.x; unsigned t=threadIdx.x; if(row>=rows) return;
    int target_id=target[row]; if(target_id<0 || static_cast<std::size_t>(target_id)>=cols) {if(t==0)rowloss[row]=CUDART_NAN_F;return;}
    float mx=-CUDART_INF_F; for(std::size_t c=t;c<cols;c+=blockDim.x) mx=fmaxf(mx,x[row*cols+c]);
    shared[t]=mx;__syncthreads(); for(unsigned s=blockDim.x/2;s>0;s>>=1){if(t<s)shared[t]=fmaxf(shared[t],shared[t+s]);__syncthreads();}
    mx=shared[0];float sum=0.0f;for(std::size_t c=t;c<cols;c+=blockDim.x)sum+=expf(x[row*cols+c]-mx);
    shared[t]=sum;__syncthreads();for(unsigned s=blockDim.x/2;s>0;s>>=1){if(t<s)shared[t]+=shared[t+s];__syncthreads();}
    if(t==0)rowloss[row]=logf(shared[0])+mx-x[row*cols+static_cast<std::size_t>(target_id)];
}
__global__ void attention_ref_kernel(const float* q,const float* k,const float* v,float* out,
                                     std::size_t batch,std::size_t heads,std::size_t seq,std::size_t dim) {
    std::size_t idx=blockIdx.x*blockDim.x+threadIdx.x;
    std::size_t total=batch*heads*seq*dim, stride=blockDim.x*gridDim.x;
    float scale=rsqrtf(static_cast<float>(dim));
    for(;idx<total;idx+=stride) {
        std::size_t d=idx%dim, qi=(idx/dim)%seq, h=(idx/(dim*seq))%heads, b=idx/(dim*seq*heads);
        std::size_t base=((b*heads+h)*seq);
        float max_logit=-CUDART_INF_F;
        for(std::size_t j=0;j<seq;++j) {
            float score=0.0f; for(std::size_t z=0;z<dim;++z) score+=q[(base+qi)*dim+z]*k[(base+j)*dim+z];
            max_logit=fmaxf(max_logit,score*scale);
        }
        float denom=0.0f;
        for(std::size_t j=0;j<seq;++j) {
            float score=0.0f; for(std::size_t z=0;z<dim;++z) score+=q[(base+qi)*dim+z]*k[(base+j)*dim+z];
            denom+=expf(score*scale-max_logit);
        }
        float sum=0.0f;
        for(std::size_t j=0;j<seq;++j) {
            float score=0.0f; for(std::size_t z=0;z<dim;++z) score+=q[(base+qi)*dim+z]*k[(base+j)*dim+z];
            sum+=(expf(score*scale-max_logit)/denom)*v[(base+j)*dim+d];
        }
        out[idx]=sum;
    }
}
__global__ void ce_reduce_kernel(const float* losses,float* out,std::size_t n) {
    __shared__ float partial[kThreads]; unsigned t=threadIdx.x;float v=0;
    for(std::size_t i=t;i<n;i+=blockDim.x)v+=losses[i];partial[t]=v;__syncthreads();
    for(unsigned s=blockDim.x/2;s>0;s>>=1){if(t<s)partial[t]+=partial[t+s];__syncthreads();}
    if(t==0)out[0]=partial[0]/static_cast<float>(n);
}

} // namespace

bool available() noexcept { int n=0; return cudaGetDeviceCount(&n)==cudaSuccess && n>0; }
void device_memory_info(std::size_t& free_bytes,std::size_t& total_bytes){size_t f=0,t=0;check(cudaMemGetInfo(&f,&t),"cudaMemGetInfo");free_bytes=f;total_bytes=t;}
void* allocate(std::size_t bytes){void* p=nullptr;if(bytes)check(cudaMalloc(&p,bytes),"cudaMalloc");return p;}
void deallocate(void* p) noexcept {if(p) (void)cudaFree(p);}
void copy_host_to_device(void* d,const void* s,std::size_t n,void* stream){if(!n)return;check(cudaMemcpyAsync(d,s,n,cudaMemcpyHostToDevice,as_stream(stream)),"H2D copy");}
void copy_device_to_host(void* d,const void* s,std::size_t n,void* stream){if(!n)return;check(cudaMemcpyAsync(d,s,n,cudaMemcpyDeviceToHost,as_stream(stream)),"D2H copy");}
void synchronize(void* stream){check(cudaStreamSynchronize(as_stream(stream)),"stream synchronize");}
const char* runtime_version() noexcept {static int v=0;if(cudaRuntimeGetVersion(&v)!=cudaSuccess)return "unavailable";static char s[32];snprintf(s,sizeof(s),"%d",v);return s;}
void binary(const float*a,const float*b,float*out,std::size_t n,char op,void*stream){if(op!='+'&&op!='-'&&op!='*')throw std::invalid_argument("CUDA binary: unsupported operation");if(n)binary_kernel<<<blocks_for(n),kThreads,0,as_stream(stream)>>>(a,b,out,n,op);check_launch("binary kernel");}
void scalar(const float*a,float v,float*out,std::size_t n,char op,void*stream){if(op!='+'&&op!='*')throw std::invalid_argument("CUDA scalar: unsupported operation");if(n)scalar_kernel<<<blocks_for(n),kThreads,0,as_stream(stream)>>>(a,v,out,n,op);check_launch("scalar kernel");}
void unary(const float*a,float*out,std::size_t n,UnaryOp op,void*stream){if(n)unary_kernel<<<blocks_for(n),kThreads,0,as_stream(stream)>>>(a,out,n,static_cast<int>(op));check_launch("unary kernel");}
void reduce_sum(const float*a,float*out,std::size_t n,void*stream){if(!n){check(cudaMemsetAsync(out,0,sizeof(float),as_stream(stream)),"sum zero");return;}sum_kernel<<<1,kThreads,0,as_stream(stream)>>>(a,out,n);check_launch("sum kernel");}
void reduce_mean(const float*a,float*out,std::size_t n,void*stream){if(!n)throw std::invalid_argument("CUDA mean: empty reduction");reduce_sum(a,out,n,stream);scalar(out,1.0f/static_cast<float>(n),out,1,'*',stream);}
void matmul(const float*a,const float*b,float*out,std::size_t m,std::size_t k,std::size_t n,void*stream){if(!m||!k||!n)return;std::size_t total=checked_product(m,n,"matmul output");(void)checked_product(m,k,"matmul input A");(void)checked_product(k,n,"matmul input B");matmul_kernel<<<blocks_for(total),kThreads,0,as_stream(stream)>>>(a,b,out,m,k,n);check_launch("matmul kernel");}
void rms_norm(const float*x,const float*w,float*out,std::size_t rows,std::size_t cols,float eps,void*stream){if(!rows||!cols)return;(void)checked_product(rows,cols,"rms_norm size");if(rows>65535)throw std::invalid_argument("CUDA rms_norm: rows exceeds supported grid");if(!(eps>0))throw std::invalid_argument("CUDA rms_norm: eps must be positive");rms_norm_kernel<<<static_cast<unsigned>(rows),kThreads,0,as_stream(stream)>>>(x,w,out,rows,cols,eps);check_launch("rms_norm kernel");}
void embedding(const float*w,const int*ids,float*out,std::size_t count,std::size_t vocab,std::size_t dim,void*stream){if(!count||!dim)return;std::size_t total=checked_product(count,dim,"embedding output");embedding_kernel<<<blocks_for(total),kThreads,0,as_stream(stream)>>>(w,ids,out,count,vocab,dim);check_launch("embedding kernel");}
void softmax_rows(const float*x,float*y,std::size_t rows,std::size_t cols,void*stream){if(!rows||!cols)return;(void)checked_product(rows,cols,"softmax size");if(rows>65535)throw std::invalid_argument("CUDA softmax: rows exceeds supported grid");softmax_rows_kernel<<<static_cast<unsigned>(rows),kThreads,0,as_stream(stream)>>>(x,y,rows,cols);check_launch("softmax kernel");}
void cross_entropy_indices(const float*x,const int*t,float*out,float*scratch,std::size_t rows,std::size_t cols,void*stream){if(!rows||!cols)throw std::invalid_argument("CUDA cross entropy: dimensions must be positive");(void)checked_product(rows,cols,"cross entropy size");if(rows>65535)throw std::invalid_argument("CUDA cross entropy: rows exceeds supported grid");ce_rows_kernel<<<static_cast<unsigned>(rows),kThreads,0,as_stream(stream)>>>(x,t,scratch,rows,cols);check_launch("cross entropy row kernel");ce_reduce_kernel<<<1,kThreads,0,as_stream(stream)>>>(scratch,out,rows);check_launch("cross entropy reduction kernel");}
void attention_forward(const float*q,const float*k,const float*v,float*out,std::size_t batch,std::size_t heads,std::size_t seq,std::size_t dim,void*stream){if(!batch||!heads||!seq||!dim)return;std::size_t total=checked_product(checked_product(checked_product(batch,heads,"attention size"),seq,"attention size"),dim,"attention size");attention_ref_kernel<<<blocks_for(total),kThreads,0,as_stream(stream)>>>(q,k,v,out,batch,heads,seq,dim);check_launch("reference attention kernel");}

} // namespace osmium::cuda_backend

namespace osmium {
BackendCapabilities CUDABackend::capabilities() const {
    BackendCapabilities c; c.f32=true; c.cuda=true; c.unified_memory=false; c.name="cuda";
    c.notes="Optional low-level CUDA F32 allocation/copy/kernels; not wired to Tensor autograd or training."; return c;
}
bool CUDABackend::available() const { return cuda_backend::available(); }
void register_cuda_backend(){BackendRegistry::instance().register_backend(std::make_shared<CUDABackend>());}
} // namespace osmium
