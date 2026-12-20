#include "low_precision.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>

namespace osmium {
namespace {
std::uint32_t bits_of(float value) noexcept {
    std::uint32_t bits=0;
    std::memcpy(&bits,&value,sizeof(bits));
    return bits;
}
float float_of(std::uint32_t bits) noexcept {
    float value=0.0f;
    std::memcpy(&value,&bits,sizeof(value));
    return value;
}
std::uint32_t round_shift_even(std::uint32_t value,unsigned shift) noexcept {
    if(shift==0)return value;
    const std::uint32_t truncated=value>>shift;
    const std::uint32_t mask=(std::uint32_t{1}<<shift)-1u;
    const std::uint32_t remainder=value&mask;
    const std::uint32_t halfway=std::uint32_t{1}<<(shift-1);
    return truncated+((remainder>halfway || (remainder==halfway && (truncated&1u)))?1u:0u);
}
}

std::uint16_t float_to_binary16(float value) noexcept {
    const std::uint32_t bits=bits_of(value);
    const std::uint16_t sign=static_cast<std::uint16_t>((bits>>16)&0x8000u);
    const std::uint32_t exp=(bits>>23)&0xffu;
    const std::uint32_t mant=bits&0x7fffffu;
    if(exp==0xffu) {
        if(mant==0)return static_cast<std::uint16_t>(sign|0x7c00u);
        std::uint16_t payload=static_cast<std::uint16_t>(mant>>13);
        payload=static_cast<std::uint16_t>(payload|0x0200u); // quiet NaN, preserve high payload bits
        return static_cast<std::uint16_t>(sign|0x7c00u|payload);
    }
    if(exp==0)return sign; // every binary32 subnormal is below half's rounding threshold
    int half_exp=static_cast<int>(exp)-127+15;
    if(half_exp>=31)return static_cast<std::uint16_t>(sign|0x7c00u);
    const std::uint32_t significand=mant|0x800000u;
    if(half_exp<=0) {
        if(half_exp < -10)return sign;
        const unsigned shift=static_cast<unsigned>(14-half_exp);
        const std::uint32_t rounded=round_shift_even(significand,shift);
        return static_cast<std::uint16_t>(sign|rounded); // rounded 0x400 naturally becomes min normal
    }
    std::uint32_t rounded=round_shift_even(mant,13);
    if(rounded==0x400u) {
        rounded=0;
        ++half_exp;
        if(half_exp>=31)return static_cast<std::uint16_t>(sign|0x7c00u);
    }
    return static_cast<std::uint16_t>(sign|(static_cast<std::uint16_t>(half_exp)<<10)|static_cast<std::uint16_t>(rounded));
}

float binary16_to_float(std::uint16_t value) noexcept {
    const std::uint32_t sign=static_cast<std::uint32_t>(value&0x8000u)<<16;
    const std::uint32_t exp=(value>>10)&0x1fu;
    std::uint32_t mant=value&0x03ffu;
    if(exp==0x1fu)return float_of(sign|0x7f800000u|(mant<<13));
    if(exp==0) {
        if(mant==0)return float_of(sign);
        int unbiased=-14;
        while((mant&0x0400u)==0) {mant<<=1;--unbiased;}
        mant&=0x03ffu;
        const std::uint32_t exp32=static_cast<std::uint32_t>(unbiased+127);
        return float_of(sign|(exp32<<23)|(mant<<13));
    }
    const std::uint32_t exp32=exp-15u+127u;
    return float_of(sign|(exp32<<23)|(mant<<13));
}

std::uint16_t float_to_bfloat16(float value) noexcept {
    std::uint32_t bits=bits_of(value);
    const std::uint32_t exp=bits&0x7f800000u;
    const std::uint32_t mant=bits&0x007fffffu;
    if(exp==0x7f800000u && mant!=0) {
        std::uint16_t top=static_cast<std::uint16_t>(bits>>16);
        top=static_cast<std::uint16_t>(top|0x0040u); // preserve NaN and quiet it
        return top;
    }
    bits+=0x7fffu+((bits>>16)&1u); // round-to-nearest-even
    return static_cast<std::uint16_t>(bits>>16);
}
float bfloat16_to_float(std::uint16_t value) noexcept {
    return float_of(static_cast<std::uint32_t>(value)<<16);
}

PackedLowPrecisionTensor PackedLowPrecisionTensor::from_tensor(const Tensor& source,LowPrecisionFormat format) {
    if(!source.defined())throw std::runtime_error("PackedLowPrecisionTensor: undefined source");
    PackedLowPrecisionTensor out;
    out.format=format;
    out.shape=source.shape();
    out.values.resize(source.numel());
    for(std::size_t i=0;i<source.numel();++i)
        out.values[i]=format==LowPrecisionFormat::BINARY16?float_to_binary16(source.data()[i]):float_to_bfloat16(source.data()[i]);
    return out;
}

Tensor PackedLowPrecisionTensor::to_tensor() const {
    if(numel(shape)!=values.size())throw std::runtime_error("PackedLowPrecisionTensor: shape/data size mismatch");
    if(format!=LowPrecisionFormat::BINARY16 && format!=LowPrecisionFormat::BFLOAT16)
        throw std::runtime_error("PackedLowPrecisionTensor: unsupported format");
    Tensor out=Tensor::zeros(shape,DType::F32,Device::cpu(),false);
    for(std::size_t i=0;i<values.size();++i)
        out.data()[i]=format==LowPrecisionFormat::BINARY16?binary16_to_float(values[i]):bfloat16_to_float(values[i]);
    return out;
}

} // namespace osmium
