#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/record_function.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#include "fusionrt/cost_model.h"
#include "fusionrt/dit_ops.h"
#include "fusionrt/nvfp4_ops.h"
#if __has_include("fusionrt/ops.h")
#include "fusionrt/ops.h"
#endif
#include "fusionrt/repack.h"
#include "fusionrt/tensor.h"
#include "fusionrt/weight_codec.h"
#include "fusionrt_build_fingerprint.h"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>

namespace {

namespace py = pybind11;
using fusionrt::DType;

constexpr bool cubin_is_compatible(int target, int device) {
    return target / 10 == device / 10 && target <= device;
}
static_assert(cubin_is_compatible(86, 89));
static_assert(!cubin_is_compatible(89, 86));
static_assert(!cubin_is_compatible(86, 90));

std::string cuda_device_unsupported_reason(int device) {
    if (device < 0) return "Invalid CUDA device index";
    int count = 0;
    const auto count_status = cudaGetDeviceCount(&count);
    if (count_status != cudaSuccess) return std::string("Cannot enumerate CUDA devices: ") + cudaGetErrorString(count_status);
    if (device >= count) return "Invalid CUDA device index";
    cudaDeviceProp props{};
    const auto status = cudaGetDeviceProperties(&props, device);
    if (status != cudaSuccess) return std::string("Cannot query CUDA device: ") + cudaGetErrorString(status);
    const int sm = props.major * 10 + props.minor;
    if (sm < 80) return "FusionRT MMQ kernels require sm_80+ (got sm_" + std::to_string(sm) + ")";

    const std::initializer_list<int> cubins = FUSIONRT_CUDA_REAL_SMS;
    const std::initializer_list<int> ptx = FUSIONRT_CUDA_PTX_SMS;
    if (std::none_of(cubins.begin(), cubins.end(), [sm](int target) { return cubin_is_compatible(target, sm); }) &&
        std::none_of(ptx.begin(), ptx.end(), [sm](int target) { return target <= sm; })) {
        return "FusionRT extension contains no CUDA image for sm_" + std::to_string(sm) +
               ". Rebuild with FUSIONRT_CUDA_ARCHITECTURES covering this device.";
    }
    return {};
}

bool is_cuda_device_supported(int device) {
    return cuda_device_unsupported_reason(device).empty();
}

void require_nvfp4_build() {
#if defined(FUSIONRT_HAS_NVFP4) && !FUSIONRT_HAS_NVFP4
    TORCH_CHECK(false, "FusionRT was built without NVFP4 support. Rebuild with CUDA Toolkit 12.8 or newer.");
#endif
}

bool nvfp4_device_supported(int device) {
#if defined(FUSIONRT_HAS_NVFP4) && !FUSIONRT_HAS_NVFP4
    return false;
#else
    return is_cuda_device_supported(device) && fusionrt::cuda_ops::nvfp4_device_supported(device);
#endif
}

void require_nvfp4_device(int device) {
    require_nvfp4_build();
    const auto reason = cuda_device_unsupported_reason(device);
    TORCH_CHECK(reason.empty(), reason);
    TORCH_CHECK(fusionrt::cuda_ops::nvfp4_device_supported(device),
                "NVFP4 requires sm_120+ and a FusionRT build and CUDA runtime with FP4-capable cuBLASLt");
}

struct FormatInfo {
    DType dtype;
    int ggml_id;
};

constexpr FormatInfo formats[] = {
#define GGML_FORMAT(name, ggml_id, block, bytes) {DType::name, ggml_id},
    FUSIONRT_GGML_FORMATS(GGML_FORMAT)
    FUSIONRT_EXTRA_WEIGHT_CODECS(GGML_FORMAT)
#undef GGML_FORMAT
    {DType::Q4_A, -1},
    {DType::Q4_KA, -1},
    {DType::Q5_KA, -1},
    {DType::Q8_A, -1},
    {DType::Q6_A, -1},
};

DType checked_format(int64_t format_id) {
    for (const auto& format : formats) {
        if (format_id == static_cast<int>(format.dtype) && fusionrt::cuda_ops::dit_supports_weight_dtype(format.dtype))
            return format.dtype;
    }
    TORCH_CHECK(false, "Unsupported FusionRT weight format ID: ", format_id);
}

int checked_features(int64_t features, const char* name) {
    TORCH_CHECK(features > 0 && features <= std::numeric_limits<int>::max(),
                name, " must be positive and fit in an int");
    return static_cast<int>(features);
}

int64_t checked_row_bytes(DType dtype, int in_features) {
    const auto block_size = static_cast<int64_t>(fusionrt::dtype_block_size(dtype));
    TORCH_CHECK(in_features % block_size == 0, "in_features must be a multiple of ",
                block_size, " for ", fusionrt::dtype_name(dtype));
    return (in_features / block_size) * fusionrt::dtype_type_size(dtype);
}

void check_packed(const at::Tensor& packed, int rows, int64_t row_bytes) {
    TORCH_CHECK(packed.layout() == at::kStrided && packed.scalar_type() == at::kByte &&
                packed.is_contiguous(), "packed_weight must be a contiguous uint8 tensor");
    TORCH_CHECK(packed.dim() == 2 && packed.size(0) == rows && packed.size(1) == row_bytes,
                "packed_weight must have shape [", rows, ", ", row_bytes, "]");
}

bool aligned16(const at::Tensor& tensor) {
    return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0;
}

DType activation_dtype(at::ScalarType dtype, const char* name) {
    switch (dtype) {
        case at::kHalf: return DType::F16;
        case at::kBFloat16: return DType::BF16;
        case at::kFloat: return DType::F32;
        default: TORCH_CHECK(false, name, " must have dtype float16, bfloat16, or float32");
    }
}

at::Tensor quantized_linear(const at::Tensor& x, const at::Tensor& packed_weight,
                            const std::optional<at::Tensor>& bias, int64_t out_features,
                            int64_t format_id) {
    TORCH_CHECK(x.layout() == at::kStrided && x.is_cuda() && x.dim() >= 1,
                "x must be a strided CUDA tensor with shape [..., in_features]");
    const auto x_dtype = activation_dtype(x.scalar_type(), "x");
    const auto w_dtype = checked_format(format_id);
    const int k = checked_features(x.size(-1), "in_features");
    const int n = checked_features(out_features, "out_features");
    // FusionRT uses int arithmetic when rounding N up to a 128-column CUDA tile.
    TORCH_CHECK(n <= std::numeric_limits<int32_t>::max() - 128, "out_features exceeds the CUDA tile limit");
    const int64_t rows = x.numel() / k;
    TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "Flattened x row count must fit in an int");

    TORCH_CHECK(packed_weight.device() == x.device(), "packed_weight must be on x.device");
    check_packed(packed_weight, n, checked_row_bytes(w_dtype, k));
    TORCH_CHECK(aligned16(packed_weight), "packed_weight data pointer must be 16-byte aligned");

    auto bias_dtype = x_dtype;
    if (bias) {
        TORCH_CHECK(bias->layout() == at::kStrided && bias->device() == x.device() &&
                    bias->dim() == 1 && bias->size(0) == n,
                    "bias must be a strided tensor with shape [out_features] on x.device");
        bias_dtype = activation_dtype(bias->scalar_type(), "bias");
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    const auto reason = cuda_device_unsupported_reason(x.device().index());
    TORCH_CHECK(reason.empty(), reason);
    RECORD_USER_SCOPE("fusionrt::linear");
    auto shape = x.sizes().vec();
    shape.back() = n;
    auto y = at::empty(shape, x.options());
    if (rows == 0) return y;

    const auto stream = at::cuda::getCurrentCUDAStream(x.device().index());
    // Raw CUDA launches do not register tensor reads with the PyTorch allocator.
    c10::cuda::CUDACachingAllocator::recordStream(x.storage().data_ptr(), stream);
    c10::cuda::CUDACachingAllocator::recordStream(packed_weight.storage().data_ptr(), stream);
    if (bias) c10::cuda::CUDACachingAllocator::recordStream(bias->storage().data_ptr(), stream);

    // Raw FP32 kernels can vector-load x. A contiguous view may have an unaligned storage offset.
    auto input = x.resolve_neg().contiguous();
    if (x_dtype == DType::F32 && !aligned16(input)) input = input.clone();
    const auto bias_input = bias ? bias->resolve_neg().contiguous() : at::Tensor();

    const int m = static_cast<int>(rows);
    const auto ws_bytes = fusionrt::cuda_ops::dit_linear_workspace_bytes(m, n, k, w_dtype, x_dtype, x_dtype);
    TORCH_CHECK(ws_bytes <= std::numeric_limits<int64_t>::max(), "FusionRT workspace size overflow");
    auto workspace = at::empty({static_cast<int64_t>(ws_bytes)}, x.options().dtype(at::kByte));

    fusionrt::cuda_ops::dit_linear_quantized(
        input.data_ptr(), x_dtype, packed_weight.data_ptr(), w_dtype,
        bias ? bias_input.data_ptr() : nullptr, bias_dtype, y.data_ptr(), x_dtype,
        m, n, k, workspace.data_ptr(), ws_bytes, stream.stream());
    C10_CUDA_CHECK(cudaGetLastError());
    return y;
}

int nvfp4_dim(int64_t size, const char* name) {
    TORCH_CHECK(size >= 0 && size <= std::numeric_limits<int>::max(),
                name, " must be nonnegative and fit in an int");
    return static_cast<int>(size);
}

int64_t nvfp4_swizzled_scale_bytes(int64_t rows, int64_t cols) {
    require_nvfp4_build();
    return fusionrt::cuda_ops::nvfp4_swizzled_scale_bytes(nvfp4_dim(rows, "rows"), nvfp4_dim(cols, "cols"));
}

void check_nvfp4_scales(const at::Tensor& scales, const at::Device& device) {
    TORCH_CHECK(scales.device() == device && scales.layout() == at::kStrided && scales.is_contiguous() &&
                (scales.scalar_type() == at::kByte || scales.scalar_type() == at::kFloat8_e4m3fn),
                "NVFP4 scales must be contiguous uint8 or float8_e4m3fn on the same CUDA device");
}

void check_swizzled_scales(const at::Tensor& scales, const at::Device& device, int rows, int cols) {
    check_nvfp4_scales(scales, device);
    TORCH_CHECK(scales.numel() == nvfp4_swizzled_scale_bytes(rows, cols), "Incorrect NVFP4 swizzled scale size");
}

void record_cuda_read(const at::Tensor& tensor, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
}

std::pair<at::Tensor, at::Tensor> nvfp4_quantize_2d(const at::Tensor& x, float global_scale) {
    TORCH_CHECK(x.is_cuda() && x.layout() == at::kStrided && x.dim() == 2,
                "NVFP4 quantization requires a strided CUDA matrix");
    const auto dtype = activation_dtype(x.scalar_type(), "x");
    const int rows = nvfp4_dim(x.size(0), "rows");
    const int cols = nvfp4_dim(x.size(1), "cols");
    require_nvfp4_device(x.device().index());
    const auto scale_bytes = nvfp4_swizzled_scale_bytes(rows, cols);
    const c10::cuda::CUDAGuard guard(x.device());
    const auto options = x.options().dtype(at::kByte);
    auto qdata = at::empty({rows, cols / 2}, options);
    auto scales = at::empty({scale_bytes}, options);
    if (x.numel()) {
        const auto stream = at::cuda::getCurrentCUDAStream(x.device().index());
        record_cuda_read(x, stream);
        const auto input = x.resolve_neg().contiguous();
        fusionrt::cuda_ops::nvfp4_quantize_2d(input.const_data_ptr(), dtype, global_scale,
                                             qdata.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(),
                                             rows, cols, stream.stream());
    }
    return {qdata, scales};
}

at::Tensor nvfp4_swizzle_scales(const at::Tensor& linear_scales) {
    TORCH_CHECK(linear_scales.is_cuda() && linear_scales.dim() == 2,
                "NVFP4 linear scales must be a CUDA matrix [rows, cols / 16]");
    check_nvfp4_scales(linear_scales, linear_scales.device());
    const int rows = nvfp4_dim(linear_scales.size(0), "rows");
    const int cols = nvfp4_dim(16LL * nvfp4_dim(linear_scales.size(1), "scale columns"), "cols");
    require_nvfp4_device(linear_scales.device().index());
    const auto scale_bytes = nvfp4_swizzled_scale_bytes(rows, cols);
    const c10::cuda::CUDAGuard guard(linear_scales.device());
    auto swizzled = at::empty({scale_bytes}, linear_scales.options().dtype(at::kByte));
    if (scale_bytes) {
        const auto stream = at::cuda::getCurrentCUDAStream(linear_scales.device().index());
        record_cuda_read(linear_scales, stream);
        fusionrt::cuda_ops::nvfp4_swizzle_scales(static_cast<const uint8_t*>(linear_scales.const_data_ptr()),
                                               swizzled.data_ptr<uint8_t>(), rows, cols, stream.stream());
    }
    return swizzled;
}

at::Tensor nvfp4_dequantize_2d(const at::Tensor& qdata, const at::Tensor& swizzled_scales,
                              float global_scale, at::ScalarType dtype) {
    TORCH_CHECK(qdata.is_cuda() && qdata.dim() == 2, "NVFP4 qdata must be a CUDA matrix [rows, cols / 2]");
    const int rows = nvfp4_dim(qdata.size(0), "rows");
    const int cols = nvfp4_dim(2LL * nvfp4_dim(qdata.size(1), "packed columns"), "cols");
    check_packed(qdata, rows, cols / 2);
    require_nvfp4_device(qdata.device().index());
    check_swizzled_scales(swizzled_scales, qdata.device(), rows, cols);
    const auto output_dtype = activation_dtype(dtype, "output");
    const c10::cuda::CUDAGuard guard(qdata.device());
    auto out = at::empty({rows, cols}, qdata.options().dtype(dtype));
    if (out.numel()) {
        const auto stream = at::cuda::getCurrentCUDAStream(qdata.device().index());
        record_cuda_read(qdata, stream);
        record_cuda_read(swizzled_scales, stream);
        fusionrt::cuda_ops::nvfp4_dequantize_2d(qdata.const_data_ptr<uint8_t>(),
            static_cast<const uint8_t*>(swizzled_scales.const_data_ptr()), global_scale,
            out.data_ptr(), output_dtype, rows, cols, stream.stream());
    }
    return out;
}

at::Tensor nvfp4_linear(const at::Tensor& x, const at::Tensor& w_qdata, const at::Tensor& w_scales_swizzled,
                       float w_global_scale, const std::optional<at::Tensor>& bias, float x_global_scale,
                       const std::optional<at::ScalarType>& dtype, bool round_dynamic_scale) {
    TORCH_CHECK(x.is_cuda() && x.layout() == at::kStrided && x.dim() >= 1,
                "NVFP4 linear requires a strided CUDA tensor [..., in_features]");
    const auto x_dtype = activation_dtype(x.scalar_type(), "x");
    TORCH_CHECK(x_dtype != DType::F32, "NVFP4 linear requires float16 or bfloat16 input");
    const auto out_dtype = dtype.value_or(x.scalar_type());
    const auto y_dtype = activation_dtype(out_dtype, "output");
    const int k = checked_features(x.size(-1), "in_features");
    const int m = nvfp4_dim(x.numel() / k, "Flattened x row count");
    TORCH_CHECK(w_qdata.device() == x.device() && w_qdata.dim() == 2,
                "NVFP4 weights must be a matrix [out_features, in_features / 2] on x.device");
    const int n = nvfp4_dim(w_qdata.size(0), "out_features");
    check_packed(w_qdata, n, k / 2);
    require_nvfp4_device(x.device().index());
    check_swizzled_scales(w_scales_swizzled, x.device(), n, k);
    TORCH_CHECK(aligned16(w_qdata) && aligned16(w_scales_swizzled), "NVFP4 weights and scales must be 16-byte aligned");

    auto bias_dtype = y_dtype;
    if (bias) {
        TORCH_CHECK(bias->layout() == at::kStrided && bias->device() == x.device() &&
                    bias->dim() == 1 && bias->size(0) == n,
                    "bias must be a strided tensor with shape [out_features] on x.device");
        bias_dtype = activation_dtype(bias->scalar_type(), "bias");
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    RECORD_USER_SCOPE("fusionrt::linear");
    auto shape = x.sizes().vec();
    shape.back() = n;
    auto out = at::empty(shape, x.options().dtype(out_dtype));
    if (!out.numel()) return out;

    const auto bytes = fusionrt::cuda_ops::nvfp4_linear_workspace_bytes(m, n, k, y_dtype, bias.has_value());
    TORCH_CHECK(bytes <= std::numeric_limits<int64_t>::max(), "NVFP4 workspace size overflow");
    auto workspace = at::empty({static_cast<int64_t>(bytes)}, x.options().dtype(at::kByte));
    TORCH_CHECK(reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 256 == 0,
                "NVFP4 cuBLASLt workspace must be 256-byte aligned");

    const auto stream = at::cuda::getCurrentCUDAStream(x.device().index());
    record_cuda_read(x, stream);
    record_cuda_read(w_qdata, stream);
    record_cuda_read(w_scales_swizzled, stream);
    if (bias) record_cuda_read(*bias, stream);
    const auto input = x.resolve_neg().contiguous();
    const auto bias_input = bias ? bias->resolve_neg().contiguous() : at::Tensor();
    fusionrt::cuda_ops::nvfp4_linear(input.const_data_ptr(), x_dtype, w_qdata.const_data_ptr<uint8_t>(),
        static_cast<const uint8_t*>(w_scales_swizzled.const_data_ptr()), w_global_scale, x_global_scale,
        bias ? bias_input.const_data_ptr() : nullptr, bias_dtype, out.data_ptr(), y_dtype,
        m, n, k, workspace.data_ptr(), bytes, stream.stream(),
        round_dynamic_scale ? fusionrt::cuda_ops::Nvfp4ScaleRounding::InputDType
                            : fusionrt::cuda_ops::Nvfp4ScaleRounding::FullPrecision);
    C10_CUDA_CHECK(cudaGetLastError());
    return out;
}

int64_t repacked_format(int64_t src_format_id, int64_t out_features, int64_t in_features, bool allow_q6_a) {
    const auto src = checked_format(src_format_id);
    const int n = checked_features(out_features, "out_features");
    const int k = checked_features(in_features, "in_features");
    return static_cast<int>(fusionrt::repack::repacked_dtype_for(src, n, k, allow_q6_a));
}

at::Tensor repack_weight_cpu(const at::Tensor& src_u8, int64_t src_format_id,
                             int64_t out_features, int64_t in_features, int64_t dst_format_id) {
    const auto src = checked_format(src_format_id);
    const auto dst = checked_format(dst_format_id);
    const int n = checked_features(out_features, "out_features");
    const int k = checked_features(in_features, "in_features");
    TORCH_CHECK(src_u8.device().is_cpu(), "src_u8 must be on the CPU");
    check_packed(src_u8, n, checked_row_bytes(src, k));
    if (src == dst) return aligned16(src_u8) ? src_u8 : src_u8.clone();

    auto result = at::empty({n, checked_row_bytes(dst, k)}, src_u8.options());
    TORCH_CHECK(aligned16(result), "PyTorch did not provide a 16-byte-aligned repack destination");
    TORCH_CHECK(fusionrt::repack::repack_matrix_blocks(src_u8.data_ptr(), src, result.data_ptr(), dst, n, k),
                "Cannot repack ", fusionrt::dtype_name(src), " to ", fusionrt::dtype_name(dst));
    return result;
}

template<typename Block, void (*Decode)(const Block*, float*, int64_t)>
void decode_row(const uint8_t* src, float* dst, int64_t cols) {
    Decode(reinterpret_cast<const Block*>(src), dst, cols);
}

template<class Codec>
void decode_codec_row(const uint8_t* src, float* dst, int64_t cols) {
    for (int64_t col = 0; col < cols; col += Codec::kBlockSize, src += Codec::kBlockBytes) {
        Codec::dequant_block(src, dst + col);
    }
}

using DecodeRow = void (*)(const uint8_t*, float*, int64_t);

DecodeRow row_decoder(DType dtype) {
    using namespace fusionrt;
    switch (dtype) {
        case DType::Q4_0: return decode_row<BlockQ4_0, dequantize_row_q4_0>;
        case DType::Q4_1: return decode_row<BlockQ4_1, dequantize_row_q4_1>;
        case DType::Q8_0: return decode_row<BlockQ8_0, dequantize_row_q8_0>;
        case DType::Q2_K: return decode_row<BlockQ2_K, dequantize_row_q2_k>;
        case DType::Q4_K: return decode_row<BlockQ4_K, dequantize_row_q4_k>;
        case DType::Q5_K: return decode_row<BlockQ5_K, dequantize_row_q5_k>;
        case DType::Q6_K: return decode_row<BlockQ6_K, dequantize_row_q6_k>;
        case DType::Q4_A: return decode_row<BlockQ4_A, dequantize_row_q4_a>;
        case DType::Q4_KA: return decode_row<BlockQ4_KA, dequantize_row_q4_ka>;
        case DType::Q5_KA: return decode_row<BlockQ5_KA, dequantize_row_q5_ka>;
        case DType::Q8_A: return decode_row<BlockQ8_A, dequantize_row_q8_a>;
        case DType::Q6_A: return decode_row<BlockQ6_A, dequantize_row_q6_a>;
        default:
            return visit_weight_codec(dtype, []<class Codec>() -> DecodeRow { return decode_codec_row<Codec>; });
    }
}

at::Tensor dequantize_weight(const at::Tensor& packed_u8, int64_t format_id,
                             int64_t out_features, int64_t in_features, at::ScalarType out_dtype) {
    const auto format = checked_format(format_id);
    const int n = checked_features(out_features, "out_features");
    const int k = checked_features(in_features, "in_features");
    const auto row_bytes = checked_row_bytes(format, k);
    TORCH_CHECK(packed_u8.device().is_cpu() || packed_u8.is_cuda(), "packed_weight must be on CPU or CUDA");
    check_packed(packed_u8, n, row_bytes);

    // Decode the exact CPU reference values, including on CUDA fallback calls.
    auto packed_cpu = packed_u8.cpu();
    if (fusionrt::cost_detail::mmq_weight_alignment(format) == 16 && !aligned16(packed_cpu)) {
        packed_cpu = packed_cpu.clone();
    }
    auto dense = at::empty({n, k}, packed_cpu.options().dtype(at::kFloat));
    const auto* src = packed_cpu.const_data_ptr<uint8_t>();
    auto* dst = dense.data_ptr<float>();
    const auto decode = row_decoder(format);
    at::parallel_for(0, n, 1, [&](int64_t first, int64_t last) {
        for (int64_t row = first; row < last; ++row) {
            decode(src + row * row_bytes, dst + row * k, k);
        }
    });
    return dense.to(packed_u8.device(), out_dtype);
}

py::list supported_formats() {
    py::list table;
    for (const auto& format : formats) {
        if (!fusionrt::cuda_ops::dit_supports_weight_dtype(format.dtype)) continue;
        const auto target = fusionrt::repack::repacked_dtype_for(format.dtype, 32, 256, true);
        py::dict entry;
        entry["name"] = fusionrt::dtype_name(format.dtype);
        entry["format_id"] = static_cast<int>(format.dtype);
        entry["ggml_id"] = format.ggml_id < 0 ? py::object(py::none()) : py::object(py::int_(format.ggml_id));
        entry["block_size"] = fusionrt::dtype_block_size(format.dtype);
        entry["block_bytes"] = fusionrt::dtype_type_size(format.dtype);
        entry["int8_mmq"] = fusionrt::cost_detail::mmq_weight_alignment(format.dtype) != 0 ||
                           fusionrt::has_weight_codec_int8(format.dtype);
        entry["repacked_target"] = target == format.dtype ? py::object(py::none()) :
            py::object(py::str(fusionrt::dtype_name(target)));
        table.append(std::move(entry));
    }
    return table;
}

#ifdef FUSIONRT_OPS_ATTENTION_CAP_NATIVE
uint32_t attention_capabilities(int device) {
    uint32_t caps = 0;
    if (!is_cuda_device_supported(device)) return 0;
#ifdef FUSIONRT_OPS_ATTENTION_CAP_INT8_QK_FP8_PV
    if (fusionrt_ops_attention_capabilities_v2(device, &caps) != FUSIONRT_OPS_OK)
#else
    if (fusionrt_ops_attention_capabilities_v1(device, &caps) != FUSIONRT_OPS_OK)
#endif
        return 0;
    return caps;
}

std::optional<at::Tensor> attention_noncausal(const at::Tensor& q, const at::Tensor& k,
                                               const at::Tensor& v, float scale, bool lowprec, bool fp8_pv) {
    if (!q.is_cuda() || q.dim() != 4 || (q.size(3) != 64 && q.size(3) != 128) ||
        (q.scalar_type() != at::kHalf && q.scalar_type() != at::kBFloat16)) return std::nullopt;
    for (const auto* t : {&q, &k, &v}) {
        if (t->dim() != 4 || t->layout() != at::kStrided || t->device() != q.device() ||
            t->scalar_type() != q.scalar_type() || !aligned16(*t) || t->stride(3) != 1 || t->is_neg() ||
            t->size(0) != q.size(0) || t->size(1) != q.size(1) || t->size(3) != q.size(3))
            return std::nullopt;
        for (int64_t size : t->sizes()) {
            if (size <= 0 || size > std::numeric_limits<uint32_t>::max()) return std::nullopt;
        }
    }
    if (v.size(2) != k.size(2)) return std::nullopt;
    const auto b = static_cast<uint32_t>(q.size(0)), h = static_cast<uint32_t>(q.size(1));
    const auto m = static_cast<uint32_t>(q.size(2)), n = static_cast<uint32_t>(k.size(2));
    const auto d = static_cast<uint32_t>(q.size(3));
    const auto strides = [](const at::Tensor& t) -> fusionrt_ops_attention_strides_v1 {
        return {t.stride(0), t.stride(1), t.stride(2)};
    };
    auto precision = lowprec ? FUSIONRT_OPS_ATTENTION_INT8_QK : FUSIONRT_OPS_ATTENTION_NATIVE;
    auto workspace_query = fusionrt_ops_attention_workspace_bytes_v1;
    auto enqueue = fusionrt_ops_attention_noncausal_v1;
#ifdef FUSIONRT_OPS_ATTENTION_CAP_INT8_QK_FP8_PV
    if (fp8_pv) {
        if (!(attention_capabilities(q.device().index()) & FUSIONRT_OPS_ATTENTION_CAP_INT8_QK_FP8_PV))
            return std::nullopt;
        precision = FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV;
        workspace_query = fusionrt_ops_attention_workspace_bytes_v2;
        enqueue = fusionrt_ops_attention_noncausal_v2;
    }
#endif
    // Store output as BLHD so ComfyUI can flatten H,D without a device copy.
    const fusionrt_ops_attention_desc_v1 desc{
        b, h, m, n, d, q.scalar_type() == at::kHalf ? FUSIONRT_OPS_F16 : FUSIONRT_OPS_BF16,
        precision, scale,
        strides(q), strides(k), strides(v), {q.numel() / b, d, static_cast<int64_t>(h) * d},
    };
    size_t bytes = 0;
    if (workspace_query(&desc, &bytes) != FUSIONRT_OPS_OK) return std::nullopt;
    TORCH_CHECK(bytes <= std::numeric_limits<int64_t>::max(), "FusionRT attention workspace size overflow");

    const c10::cuda::CUDAGuard device_guard(q.device());
    RECORD_USER_SCOPE(fp8_pv ? "fusionrt::attention_int8_qk_fp8_pv" : "fusionrt::attention");
    const auto stream = at::cuda::getCurrentCUDAStream(q.device().index());
    auto out = at::empty({b, m, h, d}, q.options()).transpose(1, 2);
    auto workspace = bytes ? at::empty({static_cast<int64_t>(bytes)}, q.options().dtype(at::kByte)) : at::Tensor();
    for (const auto* t : {&q, &k, &v}) record_cuda_read(*t, stream);
    const auto status = enqueue(
        &desc, q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
        bytes ? workspace.data_ptr() : nullptr, bytes, stream.stream());
    if (status == FUSIONRT_OPS_UNSUPPORTED) return std::nullopt;
    TORCH_CHECK(status == FUSIONRT_OPS_OK, "FusionRT non-causal attention failed (status ", status, ")");
    return out;
}
#endif

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace pybind11::literals;
    m.attr("fusionrt_bridge_abi_version") = 1;
    m.def("quantized_linear", &quantized_linear, "x"_a, "packed_weight"_a, "bias"_a,
          "out_features"_a, "format_id"_a, py::call_guard<py::gil_scoped_release>());
    m.def("repacked_format", &repacked_format, "src_format_id"_a, "out_features"_a, "in_features"_a,
          "allow_q6_a"_a = false);
    m.def("repack_weight_cpu", &repack_weight_cpu, "src_u8"_a, "src_format_id"_a, "out_features"_a,
          "in_features"_a, "dst_format_id"_a, py::call_guard<py::gil_scoped_release>());
    m.def("dequantize_weight", &dequantize_weight, "packed_u8"_a, "format_id"_a, "out_features"_a,
          "in_features"_a, "out_dtype"_a, py::call_guard<py::gil_scoped_release>());
#ifdef FUSIONRT_OPS_ATTENTION_CAP_NATIVE
    m.def("attention_capabilities", &attention_capabilities, "device"_a);
    m.def("attention_noncausal", [](const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                   float scale, bool lowprec) {
        return attention_noncausal(q, k, v, scale, lowprec, false);
    }, "q"_a, "k"_a, "v"_a, "scale"_a = 0.0f, "lowprec"_a = false,
       py::call_guard<py::gil_scoped_release>());
#ifdef FUSIONRT_OPS_ATTENTION_CAP_INT8_QK_FP8_PV
    m.def("attention_noncausal_fp8_pv", [](const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                          float scale) {
        return attention_noncausal(q, k, v, scale, true, true);
    }, "q"_a, "k"_a, "v"_a, "scale"_a = 0.0f, py::call_guard<py::gil_scoped_release>());
#endif
#endif
    m.def("supported_formats", &supported_formats);
    m.def("supported_format_table", &supported_formats);
    m.def("fusionrt_build_fingerprint", [] { return FUSIONRT_BUILD_FINGERPRINT; });
#ifdef FUSIONRT_BUILD_MANIFEST
    m.def("fusionrt_build_manifest", [] { return FUSIONRT_BUILD_MANIFEST; });
#endif
    m.def("is_cuda_device_supported", &is_cuda_device_supported, "device_index"_a);
    m.def("cuda_device_unsupported_reason", &cuda_device_unsupported_reason, "device_index"_a);
    m.def("nvfp4_device_supported", &nvfp4_device_supported, "device"_a = 0);
    m.def("nvfp4_swizzled_scale_bytes", &nvfp4_swizzled_scale_bytes, "rows"_a, "cols"_a);
    m.def("nvfp4_quantize_2d", &nvfp4_quantize_2d, "x"_a, "global_scale"_a,
          py::call_guard<py::gil_scoped_release>());
    m.def("nvfp4_swizzle_scales", &nvfp4_swizzle_scales, "linear_scales"_a,
          py::call_guard<py::gil_scoped_release>());
    m.def("nvfp4_dequantize_2d", &nvfp4_dequantize_2d, "qdata"_a, "swizzled_scales"_a,
          "global_scale"_a, "dtype"_a = at::kFloat, py::call_guard<py::gil_scoped_release>());
    m.def("nvfp4_linear", &nvfp4_linear, "x"_a, "w_qdata"_a, "w_scales_swizzled"_a,
          "w_global_scale"_a, "bias"_a = py::none(), "x_global_scale"_a = 0.0f, "dtype"_a = py::none(),
          "round_dynamic_scale"_a = false,
          py::call_guard<py::gil_scoped_release>());
}
