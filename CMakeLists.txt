cmake_minimum_required(VERSION 3.20)
project(MedicalDenoiseCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(med_denoise
    src/main.cpp
    src/io.cpp
    src/noise.cpp
    src/cpu_filters.cpp
    src/metrics.cpp
    src/gpu_filters.cu
)

target_include_directories(med_denoise PRIVATE include)
target_link_libraries(med_denoise PRIVATE ${OpenCV_LIBS} CUDA::cudart)

set_target_properties(med_denoise PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "native"
)
