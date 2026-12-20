#include "../core/low_precision.hpp"
#include "../core/quant.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace osmium;
using Clock=std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point a,Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
static double median(std::vector<double> v) {
    std::sort(v.begin(),v.end()); return v[v.size()/2];
}

static void run(const Tensor& source,LowPrecisionFormat fmt,const char* name) {
    std::vector<double> encode,decode;
    PackedLowPrecisionTensor packed;
    Tensor restored;
    for(int i=0;i<7;++i) {
        auto t0=Clock::now();
        packed=PackedLowPrecisionTensor::from_tensor(source,fmt);
        auto t1=Clock::now();
        restored=packed.to_tensor();
        auto t2=Clock::now();
        if(i>=2) {encode.push_back(elapsed_ms(t0,t1));decode.push_back(elapsed_ms(t1,t2));}
    }
    std::cout<<name<<'\t'<<packed.bytes()<<'\t'<<std::fixed<<std::setprecision(3)
             <<median(encode)<<'\t'<<median(decode)<<'\t'<<std::scientific
             <<quantization_mse(source,restored)<<'\t'<<quantization_max_abs_error(source,restored)<<'\n';
}

int main() {
    Tensor source=Tensor::randn({1024,1024},0.0f,0.4f,782);
    std::cout<<"=== software low-precision storage conversion (CPU, no low-precision math) ===\n"
             <<"shape=1024x1024 values="<<source.numel()<<" fp32_bytes="<<source.numel()*sizeof(float)<<"\n"
             <<"format\tpacked_bytes\tencode_median_ms\tdecode_median_ms\tMSE\tmax_abs\n";
    run(source,LowPrecisionFormat::BINARY16,"binary16");
    run(source,LowPrecisionFormat::BFLOAT16,"bfloat16");
    std::cout<<"NOTE: Timing only converts host-side storage; computation remains ordinary F32 and Tensor storage is not changed. Not a training-throughput result.\n";
    return 0;
}
