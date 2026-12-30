#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <string>

#include <opencv2/core/mat.hpp>

namespace mavtrack {

struct Options {
    int device = 0;
    bool cuda_graph = true;
    bool tf32 = true;
};

struct Backend {
    std::string ort_version;
    std::string gpu;
    int device = 0;
    int cuda_nodes = 0;
    int width = 0;
    int height = 0;
    bool cuda_graph = false;
    bool tf32 = false;
};

struct Prediction {
    float score = 0;
    // Candidate in original image pixels. Only draw/report it when visible is true.
    std::array<float, 4> cxcywh{};
    bool visible = false;
    bool active = false;
    double inference_ms = 0;  // Synchronized ONNX Runtime call, device I/O already bound.

    const char* status() const {
        return visible ? "track" : (active ? "lost" : "search");
    }
};

// One independent temporal stream per instance. Call step in frame order on one thread.
class Tracker {
public:
    explicit Tracker(const std::filesystem::path& model, Options options = {});
    ~Tracker();
    Tracker(const Tracker&) = delete;
    Tracker& operator=(const Tracker&) = delete;

    const Backend& backend() const;
    Prediction step(const cv::Mat& bgr);
    void reset();  // Discard temporal history without reloading the session or CUDA graphs.

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mavtrack
