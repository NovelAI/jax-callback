#include "xla/ffi/api/api.h"
#include <cstdint>
#include <stddef.h>
#include <nanobind/nanobind.h>
#include <xla/ffi/api/c_api.h>
#include <xla/ffi/api/ffi.h>
#include <cuda_runtime_api.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <vector>
#include <stdexcept>
#include <unordered_map>
#include <string>
#include <mutex>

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
        return ffi::Error();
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

// Callback registry: name -> Python callable
std::unordered_map<std::string, nb::object>* callback_registry() {
    // static: we don't deallocate at end of the program as that requires the gil
    static std::unordered_map<std::string, nb::object>* registry =
        new std::unordered_map<std::string, nb::object>();
    return registry;
}
std::mutex registry_mutex;

template <typename T>
nb::capsule EncapsulateFfiCall(T *fn) {
  static_assert(std::is_invocable_r_v<XLA_FFI_Error *, T, XLA_FFI_CallFrame *>,
                "Encapsulated function must be an XLA FFI handler");
  return nb::capsule(reinterpret_cast<void *>(fn));
}

// DLPack dtype from XLA dtype
struct DlpackDtype {
    uint8_t code;
    uint8_t bits;
};

DlpackDtype xla_dtype_to_dlpack(ffi::DataType xla_dtype) {
    switch (xla_dtype) {
        case ffi::DataType::PRED:
            return {uint8_t(nb::dlpack::dtype_code::Bool), 8};
        case ffi::DataType::S8:
            return {uint8_t(nb::dlpack::dtype_code::Int), 8};
        case ffi::DataType::S16:
            return {uint8_t(nb::dlpack::dtype_code::Int), 16};
        case ffi::DataType::S32:
            return {uint8_t(nb::dlpack::dtype_code::Int), 32};
        case ffi::DataType::S64:
            return {uint8_t(nb::dlpack::dtype_code::Int), 64};
        case ffi::DataType::U8:
            return {uint8_t(nb::dlpack::dtype_code::UInt), 8};
        case ffi::DataType::U16:
            return {uint8_t(nb::dlpack::dtype_code::UInt), 16};
        case ffi::DataType::U32:
            return {uint8_t(nb::dlpack::dtype_code::UInt), 32};
        case ffi::DataType::U64:
            return {uint8_t(nb::dlpack::dtype_code::UInt), 64};
        case ffi::DataType::F16:
            return {uint8_t(nb::dlpack::dtype_code::Float), 16};
        case ffi::DataType::F32:
            return {uint8_t(nb::dlpack::dtype_code::Float), 32};
        case ffi::DataType::F64:
            return {uint8_t(nb::dlpack::dtype_code::Float), 64};
        case ffi::DataType::BF16:
            return {uint8_t(nb::dlpack::dtype_code::Bfloat), 16};
        case ffi::DataType::C64:
            return {uint8_t(nb::dlpack::dtype_code::Complex), 64};
        case ffi::DataType::C128:
            return {uint8_t(nb::dlpack::dtype_code::Complex), 128};
        default:
            throw std::runtime_error("Unsupported data type");
    }
}

nb::ndarray<nb::jax> to_jax(const ffi::AnyBuffer &buffer) {
    auto [code, bits] = xla_dtype_to_dlpack(buffer.element_type());
    auto dims = buffer.dimensions();
    std::vector<size_t> shape(dims.begin(), dims.end());
    nb::dlpack::dtype dtype = {code, bits, 1};

    return nb::ndarray<nb::jax>(
        buffer.untyped_data(),
        dims.size(),
        shape.data(),
        nb::handle(),  // no owner
        nullptr,       // strides
        dtype,
        2,   // device_type = CUDA
        0    // device_id
    );
}

nb::ndarray<nb::numpy> to_numpy(const ffi::AnyBuffer &buffer) {
    auto [code, bits] = xla_dtype_to_dlpack(buffer.element_type());
    auto dims = buffer.dimensions();
    std::vector<size_t> shape(dims.begin(), dims.end());
    nb::dlpack::dtype dtype = {code, bits, 1};

    size_t nbytes = buffer.size_bytes();
    void* host_ptr = malloc(nbytes);
    if (!host_ptr) {
        throw std::runtime_error("Failed to allocate host memory");
    }
    cudaError_t err = cudaMemcpy(host_ptr, buffer.untyped_data(), nbytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        free(host_ptr);
        throw std::runtime_error(std::string("cudaMemcpy D2H failed: ") + cudaGetErrorString(err));
    }

    nb::capsule owner(host_ptr, [](void* p) noexcept { free(p); });

    return nb::ndarray<nb::numpy>(
        host_ptr,
        dims.size(),
        shape.data(),
        owner,
        nullptr,  // strides
        dtype,
        1,   // device_type = CPU
        0    // device_id
    );
}

nb::ndarray<nb::jax> to_jax_cpu(const ffi::AnyBuffer &buffer) {
    auto [code, bits] = xla_dtype_to_dlpack(buffer.element_type());
    auto dims = buffer.dimensions();
    std::vector<size_t> shape(dims.begin(), dims.end());
    nb::dlpack::dtype dtype = {code, bits, 1};

    size_t nbytes = buffer.size_bytes();
    void* host_ptr = malloc(nbytes);
    if (!host_ptr) {
        throw std::runtime_error("Failed to allocate host memory");
    }
    cudaError_t err = cudaMemcpy(host_ptr, buffer.untyped_data(), nbytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        free(host_ptr);
        throw std::runtime_error(std::string("cudaMemcpy D2H failed: ") + cudaGetErrorString(err));
    }

    nb::capsule owner(host_ptr, [](void* p) noexcept { free(p); });

    return nb::ndarray<nb::jax>(
        host_ptr,
        dims.size(),
        shape.data(),
        owner,
        nullptr,  // strides
        dtype,
        1,   // device_type = CPU
        0    // device_id
    );
}

ffi::Error CopyToBuffer(cudaStream_t stream,
    nb::ndarray<> arr, ffi::AnyBuffer &buffer, cudaMemcpyKind kind) {
    void* dst = buffer.untyped_data();
    void* src = arr.data();
    size_t size_bytes = buffer.size_bytes();

    cudaError_t err = cudaMemcpyAsync(dst, src, size_bytes, kind, stream);
    if (err != cudaSuccess) {
        return ffi::Error(ffi::ErrorCode::kInternal,
                            std::string("cudaMemcpyAsync failed: ") + cudaGetErrorString(err));
    }
    return ffi::Error();
}

// Convert a scalar attr value to a Python object
nb::object scalar_to_python(const XLA_FFI_Scalar* scalar) {
    switch (scalar->dtype) {
        case XLA_FFI_DataType_PRED:
            return nb::cast(*static_cast<bool*>(scalar->value));
        case XLA_FFI_DataType_S8:
            return nb::cast(*static_cast<int8_t*>(scalar->value));
        case XLA_FFI_DataType_S16:
            return nb::cast(*static_cast<int16_t*>(scalar->value));
        case XLA_FFI_DataType_S32:
            return nb::cast(*static_cast<int32_t*>(scalar->value));
        case XLA_FFI_DataType_S64:
            return nb::cast(*static_cast<int64_t*>(scalar->value));
        case XLA_FFI_DataType_U8:
            return nb::cast(*static_cast<uint8_t*>(scalar->value));
        case XLA_FFI_DataType_U16:
            return nb::cast(*static_cast<uint16_t*>(scalar->value));
        case XLA_FFI_DataType_U32:
            return nb::cast(*static_cast<uint32_t*>(scalar->value));
        case XLA_FFI_DataType_U64:
            return nb::cast(*static_cast<uint64_t*>(scalar->value));
        case XLA_FFI_DataType_F32:
            return nb::cast(*static_cast<float*>(scalar->value));
        case XLA_FFI_DataType_F64:
            return nb::cast(*static_cast<double*>(scalar->value));
        default:
            throw std::runtime_error("Unsupported scalar dtype in attrs");
    }
}

// Forward declaration
nb::dict dict_from_raw_attrs(const XLA_FFI_Attrs* attrs);

// Convert raw XLA_FFI_Attrs to nb::dict
nb::dict dict_from_raw_attrs(const XLA_FFI_Attrs* attrs) {
    nb::dict result;
    for (int64_t i = 0; i < attrs->size; ++i) {
        nb::str name(attrs->names[i]->ptr, attrs->names[i]->len);
        XLA_FFI_AttrType type = attrs->types[i];
        void* attr = attrs->attrs[i];

        switch (type) {
            case XLA_FFI_AttrType_SCALAR: {
                auto* scalar = static_cast<XLA_FFI_Scalar*>(attr);
                result[name] = scalar_to_python(scalar);
                break;
            }
            case XLA_FFI_AttrType_STRING: {
                auto* span = static_cast<XLA_FFI_ByteSpan*>(attr);
                result[name] = nb::str(span->ptr, span->len);
                break;
            }
            case XLA_FFI_AttrType_DICTIONARY: {
                auto* nested = static_cast<XLA_FFI_Attrs*>(attr);
                result[name] = dict_from_raw_attrs(nested);
                break;
            }
            case XLA_FFI_AttrType_ARRAY: {
                // Skip arrays for now — stretch goal
                break;
            }
        }
    }
    return result;
}

// Convert ffi::Dictionary to nb::dict
nb::dict dict_from_ffi(const ffi::Dictionary& dict) {
    return dict_from_raw_attrs(dict.raw_attrs());
}

ffi::Error callback_fn_impl(
    cudaStream_t stream,
    int32_t device,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    std::string_view callback_name,
    std::string_view platform,
    ffi::Dictionary attrs) {
    // Acquire GIL before any Python API calls
    nb::gil_scoped_acquire gil;

    // Look up callback in registry
    std::string name_str(callback_name);
    nb::object callable;
    {
        std::lock_guard<std::mutex> lock(registry_mutex);
        auto it = callback_registry()->find(name_str);
        if (it == callback_registry()->end()) {
            return ffi::Error(ffi::ErrorCode::kNotFound,
                "No callback registered with name '" + name_str + "'");
        }
        callable = it->second;
    }

    nb::dict kwargs = dict_from_ffi(attrs);

    // Synchronize stream before calling Python
    XLA_FFI_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

    // Build argument list
    nb::list py_args;
    for (size_t i = 0; i < args.size(); ++i) {
        auto may_arg = args.get<ffi::AnyBuffer>(i);
        if (!may_arg) {
            return may_arg.error();
        }
        if (platform == "jax:cuda") {
            py_args.append(to_jax(may_arg.value()));
        } else if (platform == "numpy") {
            py_args.append(to_numpy(may_arg.value()));
        } else if (platform == "jax:cpu") {
            py_args.append(to_jax_cpu(may_arg.value()));
        } else {
            return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                "Unknown platform: " + std::string(platform));
        }
    }

    // Call the Python callback: callable(*py_args, **kwargs)
    nb::list out = nb::cast<nb::list>(callable(*py_args, **kwargs));

    // Copy results back to output buffers
    cudaMemcpyKind copy_kind = (platform == "jax:cuda") ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    for (size_t i = 0; i < out.size(); ++i) {
        nb::ndarray<> arr = nb::cast<nb::ndarray<>>(out[i]);
        auto may_ret = rets.get<ffi::AnyBuffer>(i);
        if (!may_ret) {
            return may_ret.error();
        }
        auto ret_buffer = may_ret.value();
        XLA_FFI_RETURN_IF_ERROR(CopyToBuffer(stream, arr, *ret_buffer, copy_kind));
    }

    // Synchronize to ensure copies complete before buffers are freed
    XLA_FFI_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
    return ffi::Error();
}

XLA_FFI_DEFINE_HANDLER(
	callback_fn, callback_fn_impl,
	ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
		.Ctx<ffi::DeviceOrdinal>()
		.RemainingArgs()
		.RemainingRets()
        .Attr<std::string_view>("callback_name")
        .Attr<std::string_view>("platform")
        .Attr<ffi::Dictionary>("attrs")
);

nb::dict FFIRegistrations() {
  nb::dict dict;
  dict["jax_cb_callback_fn"] = EncapsulateFfiCall(callback_fn);
  return dict;
}

}  // namespace

NB_MODULE(jax_callback_lib, m) {
    m.doc() = "JAX callback library with C++ callback registry";
    m.def("register_callback", [](std::string name, nb::object cb) {
        std::lock_guard<std::mutex> lock(registry_mutex);
        auto it = callback_registry()->find(name);
        if (it != callback_registry()->end()) {
            if (!it->second.is(cb)) {
                throw std::runtime_error(
                    "Callback '" + name + "' already registered with a different callable");
            }
            return;
        }
        (*callback_registry())[name] = cb;
    });
	m.def("get_ffi_registrations", &FFIRegistrations);
}
