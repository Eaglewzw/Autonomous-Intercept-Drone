#include "gpu.hpp"

#include <stdexcept>
#include <string>

#include <nppi_arithmetic_and_logical_operations.h>
#include <nppi_data_exchange_and_initialization.h>
#include <opencv2/imgproc.hpp>

namespace mavtrack::gpu {

void check(cudaError_t code, const char* op) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(code));
    }
}

static void npp_check(NppStatus code, const char* op) {
    if (code != NPP_SUCCESS) {
        throw std::runtime_error(std::string(op) + " failed, NPP status " + std::to_string(code));
    }
}

Stream::Stream(int device) {
    if (device < 0) throw std::invalid_argument("GPU index must be non-negative");
    check(cudaSetDevice(device), "cudaSetDevice");
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    context.nCudaDeviceId = device;
    context.nMultiProcessorCount = properties.multiProcessorCount;
    context.nMaxThreadsPerMultiProcessor = properties.maxThreadsPerMultiProcessor;
    context.nMaxThreadsPerBlock = properties.maxThreadsPerBlock;
    context.nSharedMemPerBlock = properties.sharedMemPerBlock;
    context.nCudaDevAttrComputeCapabilityMajor = properties.major;
    context.nCudaDevAttrComputeCapabilityMinor = properties.minor;
    context.nStreamFlags = cudaStreamNonBlocking;
    check(cudaStreamCreateWithFlags(&context.hStream, context.nStreamFlags), "create CUDA stream");
}

Stream::~Stream() {
    cudaStreamDestroy(get());
}

void Stream::synchronize() const {
    check(cudaStreamSynchronize(get()), "synchronize CUDA stream");
}

Preprocessor::Preprocessor(const Stream& stream, int width, int height)
    : stream_(stream), size_(width, height) {
    check(cudaMalloc(&scratch_, 6ULL * width * height), "allocate frame buffers");
}

Preprocessor::~Preprocessor() {
    cudaFree(scratch_);
}

void Preprocessor::prepare(const cv::Mat& frame, float* bgr, float* previous, float* older) {
    // Keep OpenCV's resize convention. A native 1080p input needs no resize or CPU conversion.
    const bool resize = frame.size() != size_;
    if (resize) cv::resize(frame, resized_, size_, 0, 0, cv::INTER_LINEAR);
    const auto& src = resize ? resized_ : frame;
    const auto ctx = stream_.context;
    const int w = size_.width;
    const int h = size_.height;
    const int stride = w * sizeof(float);
    const size_t pixels = static_cast<size_t>(w) * h;

    check(cudaMemcpy2DAsync(scratch_, 3 * w, src.data, src.step, 3 * w, h,
                            cudaMemcpyHostToDevice, ctx.hStream), "upload BGR");
    // BGR HWC uint8 -> BGR NCHW FP32. No RGB swap or letterbox.
    auto* planar = scratch_ + 3 * pixels;
    Npp8u* channels[] = {planar, planar + pixels, planar + 2 * pixels};
    npp_check(nppiCopy_8u_C3P3R_Ctx(scratch_, 3 * w, channels, w, {w, h}, ctx), "split BGR");
    npp_check(nppiConvert_8u32f_C1R_Ctx(planar, w, bgr, stride, {w, 3 * h}, ctx), "cast BGR");
    npp_check(nppiMulC_32f_C1IR_Ctx(1.0f / 255.0f, bgr, stride, {w, 3 * h}, ctx), "scale BGR");

    // Cold start uses the arithmetic mean of the three normalized channels, not luma.
    if (previous) {
        npp_check(nppiAdd_32f_C1R_Ctx(bgr, stride, bgr + pixels, stride, previous, stride,
                                      {w, h}, ctx), "sum B and G");
        npp_check(nppiAdd_32f_C1IR_Ctx(bgr + 2 * pixels, stride, previous, stride, {w, h}, ctx),
                  "add R");
        npp_check(nppiDivC_32f_C1IR_Ctx(3.0f, previous, stride, {w, h}, ctx), "mean BGR");
        check(cudaMemcpyAsync(older, previous, pixels * sizeof(float), cudaMemcpyDeviceToDevice,
                              ctx.hStream), "initialize history");
    }
}

}  // namespace mavtrack::gpu
