#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#include "fusionrt/dit_ops.h"
#include "fusionrt/repack.h"
#include "fusionrt/tensor.h"
#include "fusionrt/weight_codec.h"

#include <limits>
#include <optional>

namespace {

namespace py = pybind11;
using fusionrt::DType;

struct FormatInfo {
    DType dtype;
    int ggml_id;
    bool int8_mmq;
};

constexpr FormatInfo formats[] = {
    {DType::Q4_0, 2, false},
    {DType::Q4_1, 3, false},
    {DType::Q8_0, 8, false},
    {DType::Q2_K, 10, false},
    {DType::Q4_K, 12, true},
    {DType::Q5_K, 13, true},
    {DType::Q6_K, 14, true},
    {DType::Q4_A, -1, true},
    {DType::Q4_KA, -1, true},
    {DType::Q8_A, -1, true},
    {DType::Q6_A, -1, true},
#define CODEC_FORMAT(name, ggml_id, block, bytes) \
    {DType::name, ggml_id, fusionrt::has_weight_codec_int8(DType::name)},
    FUSIONRT_WEIGHT_CODEC_FORMATS(CODEC_FORMAT)
#undef CODEC_FORMAT
};

DType checked_format(int64_t format_id) {
    for (const auto& format : formats) {
        if (format_id == static_cast<int>(format.dtype)) return format.dtype;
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
    TORCH_CHECK(n <= std::numeric_limits<int>::max() - 127, "out_features exceeds the CUDA tile limit");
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

    const c10::cuda::CUDAGuard guard(x.device());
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
    if ((format == DType::Q4_KA || format == DType::Q6_A) && !aligned16(packed_cpu)) {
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

py::list supported_format_table() {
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
        entry["int8_mmq"] = format.int8_mmq;
        entry["repacked_target"] = target == format.dtype ? py::object(py::none()) :
            py::object(py::str(fusionrt::dtype_name(target)));
        table.append(std::move(entry));
    }
    return table;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace pybind11::literals;
    m.def("quantized_linear", &quantized_linear, "x"_a, "packed_weight"_a, "bias"_a,
          "out_features"_a, "format_id"_a, py::call_guard<py::gil_scoped_release>());
    m.def("repacked_format", &repacked_format, "src_format_id"_a, "out_features"_a, "in_features"_a,
          "allow_q6_a"_a = false);
    m.def("repack_weight_cpu", &repack_weight_cpu, "src_u8"_a, "src_format_id"_a, "out_features"_a,
          "in_features"_a, "dst_format_id"_a, py::call_guard<py::gil_scoped_release>());
    m.def("dequantize_weight", &dequantize_weight, "packed_u8"_a, "format_id"_a, "out_features"_a,
          "in_features"_a, "out_dtype"_a, py::call_guard<py::gil_scoped_release>());
    m.def("supported_format_table", &supported_format_table);
}
