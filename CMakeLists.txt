cmake_minimum_required(VERSION 3.18)

project(jax_callback LANGUAGES CXX CUDA)
# Make sure RPATH is used instead of RUNPATH
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)

if(PYTHON_VENV AND EXISTS ${PYTHON_VENV}/bin/python)
    execute_process(
        COMMAND ${PYTHON_VENV}/bin/python -c "import sysconfig; print(sysconfig.get_path('purelib'))"
        OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    message(STATUS "Python site-packages: ${PYTHON_SITE_PACKAGES}")
    set(Python_EXECUTABLE ${PYTHON_VENV}/bin/python)
    set(CMAKE_PREFIX_PATH 
        ${PYTHON_SITE_PACKAGES}
        ${PYTHON_VENV})
endif()

# == Find dependencies ==
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

message(STATUS "Python executable: ${Python_EXECUTABLE}")

execute_process(
    COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

find_package(nanobind CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

# libcudart is not bundled into the wheel; it is resolved at runtime from the
# nvidia-cuda-runtime pip package, whose install layout changed in CUDA 13:
#   cu12: site-packages/nvidia/cuda_runtime/lib/libcudart.so.12
#   cu13: site-packages/nvidia/cu13/lib/libcudart.so.13
if(CUDAToolkit_VERSION_MAJOR GREATER_EQUAL 13)
    set(CMAKE_INSTALL_RPATH "$ORIGIN/nvidia/cu${CUDAToolkit_VERSION_MAJOR}/lib")
else()
    set(CMAKE_INSTALL_RPATH "$ORIGIN/nvidia/cuda_runtime/lib")
endif()
message(STATUS "CUDA ${CUDAToolkit_VERSION}; install RPATH: ${CMAKE_INSTALL_RPATH}")

if (${NO_OPTIONS_FILE})
    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES "0")
    set(CMAKE_CXX_USE_RESPONSE_FILE_FOR_INCLUDES "0")
endif()

file(GLOB CC_SOURCES 
    "csrc/*.cpp"
)

# Create C extension
nanobind_add_module(jax_callback_lib
    FREE_THREADED
    ${CC_SOURCES}
)

# target_compile_options(jax_callback_lib PRIVATE
#     $<$<COMPILE_LANGUAGE:CXX>:${CXX_FLAGS}>
# )

target_link_libraries(jax_callback_lib PRIVATE
    CUDA::cudart
)

target_include_directories(jax_callback_lib PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

# Installation
install(TARGETS jax_callback_lib
        DESTINATION ${SKBUILD_PLATLIB_DIR}/
)
