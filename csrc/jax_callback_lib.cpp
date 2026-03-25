#include "xla/ffi/api/api.h"
#include <cstdint>
#include <stddef.h>
#include <nanobind/nanobind.h>
#include <xla/ffi/api/c_api.h>
#include <xla/ffi/api/ffi.h>
#include <cuda_runtime_api.h>
#include <nanobind/ndarray.h>
#include <vector>
#include <stdexcept>

namespace ffi = xla::ffi;
namespace nb = nanobind;

namespace {

#define XLA_FFI_RETURN_IF_ERROR(expr)        \
  do {                                       \
    ffi::Error _status = (expr);             \
    if (!_status.success()) \
      return _status;                        \
  } while (0)

inline ffi::Error CudaErrorToStatus(cudaError_t err) {
    if (err == cudaSuccess) {
        return ffi::Error(); // Success
    } else {
        return ffi::Error(ffi::ErrorCode::kInternal,
                            std::string("CUDA Error: ") + cudaGetErrorString(err));
    }
}

#define XLA_FFI_CUDA_RETURN_IF_ERROR(expr) \
  do {                                       \
    cudaError_t _status = (expr);           \
    if (_status != cudaSuccess)              \
      return CudaErrorToStatus(_status);     \
  } while (0)

nb::object callback = nb::none();

template <typename T>
nb::capsule EncapsulateFfiCall(T *fn) {
  static_assert(std::is_invocable_r_v<XLA_FFI_Error *, T, XLA_FFI_CallFrame *>,
                "Encapsulated function must be an XLA FFI handler");
  return nb::capsule(reinterpret_cast<void *>(fn));
}

nb::ndarray<nb::jax> to_jax(const ffi::AnyBuffer &buffer) {
    // Convert XLA DataType to DLPack dtype
    auto xla_dtype = buffer.element_type();

    // Create DLPack dtype struct
    uint8_t code, bits;
    uint16_t lanes = 1;

    switch (xla_dtype) {
        case ffi::DataType::PRED:
            code = uint8_t(nb::dlpack::dtype_code::Bool); bits = 8; break;
        case ffi::DataType::S8:
            code = uint8_t(nb::dlpack::dtype_code::Int); bits = 8; break;
        case ffi::DataType::S16:
            code = uint8_t(nb::dlpack::dtype_code::Int); bits = 16; break;
        case ffi::DataType::S32:
            code = uint8_t(nb::dlpack::dtype_code::Int); bits = 32; break;
        case ffi::DataType::S64:
            code = uint8_t(nb::dlpack::dtype_code::Int); bits = 64; break;
        case ffi::DataType::U8:
            code = uint8_t(nb::dlpack::dtype_code::UInt); bits = 8; break;
        case ffi::DataType::U16:
            code = uint8_t(nb::dlpack::dtype_code::UInt); bits = 16; break;
        case ffi::DataType::U32:
            code = uint8_t(nb::dlpack::dtype_code::UInt); bits = 32; break;
        case ffi::DataType::U64:
            code = uint8_t(nb::dlpack::dtype_code::UInt); bits = 64; break;
        case ffi::DataType::F16:
            code = uint8_t(nb::dlpack::dtype_code::Float); bits = 16; break;
        case ffi::DataType::F32:
            code = uint8_t(nb::dlpack::dtype_code::Float); bits = 32; break;
        case ffi::DataType::F64:
            code = uint8_t(nb::dlpack::dtype_code::Float); bits = 64; break;
        case ffi::DataType::BF16:
            code = uint8_t(nb::dlpack::dtype_code::Bfloat); bits = 16; break;
        case ffi::DataType::C64:
            code = uint8_t(nb::dlpack::dtype_code::Complex); bits = 64; break;
        case ffi::DataType::C128:
            code = uint8_t(nb::dlpack::dtype_code::Complex); bits = 128; break;
        default:
            throw std::runtime_error("Unsupported data type");
    }

    // Get shape and dimensions
    auto dims = buffer.dimensions();
    size_t ndim = dims.size();
    std::vector<size_t> shape(dims.begin(), dims.end());

    // Get data pointer
    void* data = buffer.untyped_data();

    // Create DLPack dtype
    nb::dlpack::dtype dtype = {code, bits, lanes};

    // Device is CUDA GPU (device_type = 2 for CUDA in DLPack)
    // Device ID can be 0 by default (would need context to get actual device)
    int32_t device_type = 2;  // CUDA
    int32_t device_id = 0;

    // Create and return the ndarray
    // Using C-order by default, no strides specified (will be computed automatically)
    return nb::ndarray<nb::jax>(
        data,
        ndim,
        shape.data(),
        nb::handle(),  // no owner
        nullptr,       // strides (nullptr = auto-compute)
        dtype,
        device_type,
        device_id
    );
}

ffi::Error CopyToBuffer(cudaStream_t stream,
    int32_t device, nb::ndarray<> arr, ffi::AnyBuffer &buffer) {
    // Copy from output array to result buffer
    void* dst = buffer.untyped_data();
    void* src = arr.data();
    size_t size_bytes = buffer.size_bytes();

    cudaError_t err = cudaMemcpyAsync(
        dst,
        src,
        size_bytes,
        cudaMemcpyDeviceToDevice,
        stream
    );

    if (err != cudaSuccess) {
        return ffi::Error(ffi::ErrorCode::kInternal,
                            std::string("cudaMemcpyAsync failed: ") + cudaGetErrorString(err));
    }
    return ffi::Error(); // Success
}

ffi::Error callback_fn_impl(
    cudaStream_t stream,
    int32_t device,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    int cb_idx) {
    // Acquire GIL before any Python API calls
    nb::gil_scoped_acquire gil;

    if (callback.is_none()) {
        return ffi::Error(ffi::ErrorCode::kUnimplemented, "Callback function is not set.");
    }
    // Call the Python callback function
    nb::list py_args;
    for (size_t i = 0; i < args.size(); ++i) {
        auto may_arg = args.get<ffi::AnyBuffer>(i);
        if (!may_arg) {
            return may_arg.error();
        }
        nb::ndarray<nb::jax> arr = to_jax(may_arg.value());
        py_args.append(arr);
    }
    XLA_FFI_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
    nb::list out = nb::cast<nb::list>(callback(cb_idx, py_args));
    for (size_t i = 0; i < out.size(); ++i) {
        nb::ndarray<> arr = nb::cast<nb::ndarray<>>(out[i]);

        // Get the destination buffer from rets
        auto may_ret = rets.get<ffi::AnyBuffer>(i);
        if (!may_ret) {
            return may_ret.error();
        }
        auto ret_buffer = may_ret.value();

        // Copy from output array to result buffer
        XLA_FFI_RETURN_IF_ERROR(CopyToBuffer(
            stream,
            device,
            arr,
            *ret_buffer
        ));
    }
    // The output arrays will be deallocated after this, so we need to synchronize.
    XLA_FFI_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
    return ffi::Error(); // Success
}

XLA_FFI_DEFINE_HANDLER(
	callback_fn, callback_fn_impl,
	ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
		.Ctx<ffi::DeviceOrdinal>()
		.RemainingArgs()
		.RemainingRets()
        .Attr<int64_t>("cb_idx")
);

nb::dict FFIRegistrations() {
  nb::dict dict;
  dict["jax_cb_callback_fn"] = EncapsulateFfiCall(callback_fn);
  return dict;
}

}  // namespace

NB_MODULE(jax_callback_lib, m) {
    m.doc() = "faster callback lib";
    m.def("set_callback", [](nb::object cb) {
        callback = cb;
    });
    // m.def("invoke_callback", []() {
    //     if (!callback.is_none()) {
    //         callback();
    //     }
    // });
	m.def("get_ffi_registrations", &FFIRegistrations);

    // m.def("varlen_fwd", &mha_varlen_fwd, "Forward pass (variable length)");
    // m.def("bwd", &mha_bwd, "Backward pass");
    // m.def("varlen_bwd", &mha_varlen_bwd, "Backward pass (variable length)");
    // m.def("fwd_kvcache", &mha_fwd_kvcache, "Forward pass, with KV-cache");
}