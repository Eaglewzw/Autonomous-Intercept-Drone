#pragma once

#include <cuda_runtime_api.h>
#include <nppdefs.h>

#include <opencv2/core/mat.hpp>

namespace mavtrack::gpu {

void check(cudaError_t code, const char* op);

class Stream {
public:
    explicit Stream(int device);
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const { return context.hStream; }
    void synchronize() const;

    cudaDeviceProp properties{};
    NppStreamContext context{};
};

// Reusable GPU scratch space for the 8-bit interleaved and planar images.
class Preprocessor {
public:
    Preprocessor(const Stream& stream, int width, int height);
    ~Preprocessor();
    Preprocessor(const Preprocessor&) = delete;
    Preprocessor& operator=(const Preprocessor&) = delete;

    void prepare(const cv::Mat& frame, float* bgr, float* previous, float* older);

private:
    const Stream& stream_;
    cv::Size size_;
    cv::Mat resized_;
    unsigned char* scratch_ = nullptr;
};

}  // namespace mavtrack::gpu
