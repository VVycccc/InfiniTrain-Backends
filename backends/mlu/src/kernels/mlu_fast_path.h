#pragma once

// MLU 后端向量化路径的总开关：环境变量 MLU_EW_FAST=0 时关闭，回到逐元素标量 kernel（排障用）。
// 纯 C++11，可被 cncc 编译的 .mlu 包含。

#include <stdlib.h>

#include "kernels/mlu_kernel_api.h"

namespace infini_train::kernels::mlu {

inline bool FastPathEnabled() {
    static const bool disabled = [] {
        const char *raw = std::getenv("MLU_EW_FAST");
        return raw != nullptr && raw[0] == '0' && raw[1] == '\0';
    }();
    return !disabled;
}

// 各 MluScalarType 的字节宽度
inline int MluTypeSize(MluScalarType type) {
    switch (type) {
    case MluScalarType::kBool:
        return 1;
    case MluScalarType::kU8:
        return 1;
    case MluScalarType::kI8:
        return 1;
    case MluScalarType::kU16:
        return 2;
    case MluScalarType::kI16:
        return 2;
    case MluScalarType::kU32:
        return 4;
    case MluScalarType::kI32:
        return 4;
    case MluScalarType::kU64:
        return 8;
    case MluScalarType::kI64:
        return 8;
    case MluScalarType::kF16:
        return 2;
    case MluScalarType::kBF16:
        return 2;
    case MluScalarType::kF32:
        return 4;
    case MluScalarType::kF64:
        return 8;
    }
    return 0;
}

} // namespace infini_train::kernels::mlu
