#include "mavtrack/tracker.hpp"

#include "gpu.hpp"

#include <onnxruntime_cxx_api.h>

#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

#if ORT_API_VERSION < 26
#error "Use ONNX Runtime GPU 1.26 or newer for execution-provider assignment checks."
#endif

namespace mavtrack {
namespace {

using Shape = std::vector<std::int64_t>;
using Type = ONNXTensorElementDataType;
constexpr auto fp32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
constexpr auto boolean = ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
constexpr const char* keys[] = {"previous", "older", "box", "recent", "template", "age",
                                "bank", "motion", "view", "extent", "support", "active"};

struct TensorSpec {
    Type type;
    Shape shape;
};

using Specs = std::map<std::string, TensorSpec>;
using Buffers = std::map<std::string, Ort::Value>;

Specs specs(const Ort::Session& session, bool input) {
    Specs result;
    Ort::AllocatorWithDefaultOptions host;
    const auto count = input ? session.GetInputCount() : session.GetOutputCount();
    for (size_t i = 0; i < count; ++i) {
        auto name = input ? session.GetInputNameAllocated(i, host)
                          : session.GetOutputNameAllocated(i, host);
        auto info = input ? session.GetInputTypeInfo(i) : session.GetOutputTypeInfo(i);
        const auto tensor = info.GetTensorTypeAndShapeInfo();
        TensorSpec spec{tensor.GetElementType(), tensor.GetShape()};
        for (auto dim : spec.shape) {
            if (dim <= 0) throw std::runtime_error("Expected fixed model shapes");
        }
        result.emplace(name.get(), std::move(spec));
    }
    return result;
}

void expect(const Specs& specs, const std::string& name, Type type, const Shape& shape) {
    auto it = specs.find(name);
    if (it == specs.end() || it->second.type != type || it->second.shape != shape) {
        throw std::runtime_error("Incompatible MAVNet tensor: " + name);
    }
}

Ort::Value allocate(Ort::Allocator& allocator, const TensorSpec& tensor) {
    return Ort::Value::CreateTensor(allocator, tensor.shape.data(), tensor.shape.size(), tensor.type);
}

Ort::Session open_session(const Ort::Env& env, const std::filesystem::path& path,
                          const Options& cfg, const gpu::Stream& stream) {
    Ort::CUDAProviderOptions cuda;
    cuda.Update({{"device_id", std::to_string(cfg.device)},
                 {"cudnn_conv_algo_search", "HEURISTIC"},
                 {"enable_cuda_graph", cfg.cuda_graph ? "1" : "0"},
                 {"use_tf32", cfg.tf32 ? "1" : "0"}});
    cuda.UpdateWithValue("user_compute_stream", stream.get());
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    options.AddConfigEntry("session.record_ep_graph_assignment_info", "1");
    options.AppendExecutionProvider_CUDA_V2(*cuda);
    return Ort::Session(env, path.c_str(), options);
}

}  // namespace

struct Tracker::Impl {
    gpu::Stream stream;
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "MAVTrack"};
    Ort::Session session;
    Ort::MemoryInfo memory;
    Ort::Allocator allocator;
    Backend info;
    std::unique_ptr<gpu::Preprocessor> preprocess;
    Ort::Value image{nullptr};
    Buffers result;
    Buffers current;
    Buffers next;
    Ort::IoBinding binding;
    Ort::RunOptions run;
    bool cold = true;
    cv::Size source_size{};

    Impl(const std::filesystem::path& model, const Options& cfg)
        : stream(cfg.device),
          session(open_session(env, model, cfg, stream)),
          memory("Cuda", OrtDeviceAllocator, cfg.device, OrtMemTypeDefault),
          allocator(session, memory),
          binding(session) {
        info.ort_version = Ort::GetVersionString();
        info.gpu = stream.properties.name;
        info.device = cfg.device;
        info.cuda_graph = cfg.cuda_graph;
        info.tf32 = cfg.tf32;
        for (const auto& part : session.GetEpGraphAssignmentInfo()) {
            if (part.GetEpName() != "CUDAExecutionProvider") {
                throw std::runtime_error("Unexpected execution provider: " + part.GetEpName());
            }
            info.cuda_nodes += static_cast<int>(part.GetNodes().size());
        }
        if (!info.cuda_nodes) throw std::runtime_error("No CUDA nodes assigned to the model");
        init_bindings();
    }

    void init_bindings() {
        const auto inputs = specs(session, true);
        const auto outputs = specs(session, false);
        if (inputs.size() != std::size(keys) + 1 || outputs.size() != std::size(keys) + 3) {
            throw std::runtime_error("Expected the recurrent V304 model with 13 inputs and 15 outputs");
        }
        expect(inputs, "bgr", fp32, {1, 3, 1080, 1920});
        expect(inputs, "in_previous", fp32, {1, 1, 1080, 1920});
        expect(inputs, "in_older", fp32, {1, 1, 1080, 1920});
        expect(inputs, "in_active", boolean, {1});
        expect(outputs, "score", fp32, {1});
        expect(outputs, "cxcywh", fp32, {1, 4});
        expect(outputs, "visible", boolean, {1});
        info.width = 1920;
        info.height = 1080;
        preprocess = std::make_unique<gpu::Preprocessor>(stream, info.width, info.height);
        image = allocate(allocator, inputs.at("bgr"));
        binding.BindInput("bgr", image);
        for (const auto* name : {"score", "cxcywh", "visible"}) {
            result.emplace(name, allocate(allocator, outputs.at(name)));
            binding.BindOutput(name, result.at(name));
        }

        for (const std::string key : keys) {
            const auto in = "in_" + key;
            if (!inputs.count(in)) throw std::runtime_error("Missing tensor: " + in);
            const auto& spec = inputs.at(in);
            const auto type = key == "active" ? boolean : fp32;
            expect(inputs, in, type, spec.shape);
            expect(outputs, "out_" + key, type, spec.shape);
            current.emplace(key, allocate(allocator, spec));
            next.emplace(key, allocate(allocator, spec));
            binding.BindInput(in.c_str(), current.at(key));
            binding.BindOutput(("out_" + key).c_str(), next.at(key));
        }
    }

    void download(void* dst, const Ort::Value& tensor, size_t bytes) {
        gpu::check(cudaMemcpyAsync(dst, tensor.GetTensorRawData(), bytes, cudaMemcpyDeviceToHost,
                                   stream.get()), "download prediction");
    }

    Prediction step(const cv::Mat& frame) {
        if (frame.empty() || frame.type() != CV_8UC3) {
            throw std::invalid_argument("Expected a non-empty CV_8UC3 BGR frame");
        }
        gpu::check(cudaSetDevice(info.device), "select GPU");
        if (frame.size() != source_size) cold = true;
        if (cold) {
            for (auto& [key, value] : current) {
                if (key == "previous" || key == "older") continue;
                gpu::check(cudaMemsetAsync(value.GetTensorMutableRawData(), 0,
                                           value.GetTensorSizeInBytes(), stream.get()), "reset memory");
            }
        }
        preprocess->prepare(frame, image.GetTensorMutableData<float>(),
                            cold ? current.at("previous").GetTensorMutableData<float>() : nullptr,
                            cold ? current.at("older").GetTensorMutableData<float>() : nullptr);
        stream.synchronize();

        // Keep ORT's default synchronization. Measure actual latency, not launch time.
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        session.Run(run, binding);
        stream.synchronize();
        Prediction out;
        out.inference_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        // Keep a single captured graph and stable addresses. Never alias an input
        // with its output, even if the tensors have the same type and shape.
        for (auto& [key, value] : current) {
            gpu::check(cudaMemcpyAsync(value.GetTensorMutableRawData(), next.at(key).GetTensorRawData(),
                                       value.GetTensorSizeInBytes(), cudaMemcpyDeviceToDevice,
                                       stream.get()), "advance memory");
        }
        cold = false;
        source_size = frame.size();

        // All twelve memories stay on the GPU. Only the two flags and five floats go to host.
        download(&out.score, result.at("score"), sizeof(out.score));
        download(out.cxcywh.data(), result.at("cxcywh"), 4 * sizeof(float));
        download(&out.visible, result.at("visible"), sizeof(bool));
        download(&out.active, next.at("active"), sizeof(bool));
        stream.synchronize();
        if (!std::isfinite(out.score)) throw std::runtime_error("Non-finite confidence");
        for (size_t i = 0; i < out.cxcywh.size(); ++i) {
            const float scale = i % 2 ? float(frame.rows) / info.height : float(frame.cols) / info.width;
            out.cxcywh[i] *= scale;
            if (!std::isfinite(out.cxcywh[i])) throw std::runtime_error("Non-finite box");
        }
        return out;
    }
};

Tracker::Tracker(const std::filesystem::path& model, Options options)
    : impl_(std::make_unique<Impl>(model, options)) {}
Tracker::~Tracker() = default;
const Backend& Tracker::backend() const { return impl_->info; }
Prediction Tracker::step(const cv::Mat& frame) { return impl_->step(frame); }
void Tracker::reset() { impl_->cold = true; }

}  // namespace mavtrack
