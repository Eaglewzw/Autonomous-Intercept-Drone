#include "vision_tracker_node.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <opencv2/highgui.hpp>
#include <opencv2/highgui/highgui_c.h>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>

VisionTrackerNode::VisionTrackerNode() : Node("uav_vision_tracker")
{
    // ---- 参数声明与读取 ----
    this->declare_parameter<std::string>("model_path", model_path_);
    this->declare_parameter<std::string>("image_topic", image_topic_);
    this->declare_parameter<std::string>("result_topic", result_topic_);
    this->declare_parameter<int>("device", device_);
    this->declare_parameter<bool>("cuda_graph", cuda_graph_);
    this->declare_parameter<bool>("tf32", tf32_);
    this->declare_parameter<double>("min_score", min_score_);
    this->declare_parameter<bool>("show_window", show_window_);
    this->declare_parameter<int>("window_width", window_width_);
    this->declare_parameter<int>("window_height", window_height_);

    model_path_    = this->get_parameter("model_path").as_string();
    image_topic_   = this->get_parameter("image_topic").as_string();
    result_topic_  = this->get_parameter("result_topic").as_string();
    device_        = this->get_parameter("device").as_int();
    cuda_graph_    = this->get_parameter("cuda_graph").as_bool();
    tf32_          = this->get_parameter("tf32").as_bool();
    min_score_     = this->get_parameter("min_score").as_double();
    show_window_   = this->get_parameter("show_window").as_bool();
    window_width_  = this->get_parameter("window_width").as_int();
    window_height_ = this->get_parameter("window_height").as_int();

    // ---- 初始化 MAVNet 端到端跟踪器 ----
    mavtrack::Options opts;
    opts.device = device_;
    opts.cuda_graph = cuda_graph_;
    opts.tf32 = tf32_;

    RCLCPP_INFO(this->get_logger(), "Loading MAVNet model: %s (gpu=%d graph=%d tf32=%d)",
                model_path_.c_str(), opts.device, opts.cuda_graph, opts.tf32);
    tracker_ = std::make_unique<mavtrack::Tracker>(model_path_, opts);
    const auto& be = tracker_->backend();
    RCLCPP_INFO(this->get_logger(),
                "MAVNet ready | ORT=%s GPU=%s CUDA_nodes=%d input=%dx%d",
                be.ort_version.c_str(), be.gpu.c_str(), be.cuda_nodes, be.width, be.height);

    // ---- 预览窗口初始化（可选）----
    if (show_window_) {
        cv::namedWindow(window_name_, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO | cv::WINDOW_GUI_NORMAL);
        cv::resizeWindow(window_name_, window_width_, window_height_);
        window_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(16),
            std::bind(&VisionTrackerNode::window_callback, this));
    }

    // ---- ROS 2 发布者与订阅者 ----
    detect_pub_ = this->create_publisher<uav_common_msg::msg::RectMsg>(result_topic_, 10);
    image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        image_topic_,
        rclcpp::SensorDataQoS().keep_last(1),
        std::bind(&VisionTrackerNode::image_callback, this, std::placeholders::_1));

    RCLCPP_INFO(this->get_logger(),
                "uav_vision_tracker started | sub=%s pub=%s gui=%d (keys: Q/Esc=quit, R=reset)",
                image_sub_->get_topic_name(), detect_pub_->get_topic_name(), show_window_);
}

VisionTrackerNode::~VisionTrackerNode()
{
    if (show_window_) {
        cv::destroyAllWindows();
    }
}

void VisionTrackerNode::publish_result(
    const cv::Rect& rect, const builtin_interfaces::msg::Time& stamp)
{
    uav_common_msg::msg::RectMsg msg;
    msg.header = std_msgs::msg::Header();
    if (stamp.sec == 0 && stamp.nanosec == 0) {
        msg.header.stamp = this->now();
    } else {
        msg.header.stamp = stamp;
    }
    msg.x = rect.x;
    msg.y = rect.y;
    msg.width = rect.width;
    msg.height = rect.height;
    msg.depth = 0;
    detect_pub_->publish(msg);
}

void VisionTrackerNode::draw_overlay(
    cv::Mat& canvas, const mavtrack::Prediction& pred, const cv::Rect& rect, double fps)
{
    const bool hit = (rect.width > 0 && rect.height > 0);
    const cv::Scalar color = hit ? cv::Scalar(0, 230, 0)
                                 : (pred.active ? cv::Scalar(0, 180, 255) : cv::Scalar(160, 160, 160));

    if (hit) {
        cv::rectangle(canvas, rect, color, 2);
        const cv::Point center(rect.x + rect.width / 2, rect.y + rect.height / 2);
        cv::circle(canvas, center, 4, cv::Scalar(0, 0, 255), -1);
    }

    char hud[160];
    std::snprintf(hud, sizeof(hud), "MAVNet [%s] score=%.2f | %.1f ms | %.1f FPS",
                  pred.status(), pred.score, pred.inference_ms, fps);
    cv::rectangle(canvas, cv::Rect(12, 12, 540, 36), cv::Scalar(20, 20, 20), cv::FILLED);
    cv::putText(canvas, hud, cv::Point(20, 37),
                cv::FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv::LINE_AA);
}

void VisionTrackerNode::image_callback(const sensor_msgs::msg::Image::ConstSharedPtr msg)
{
    cv_bridge::CvImageConstPtr cv_ptr;
    try {
        cv_ptr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::BGR8);
    } catch (const cv_bridge::Exception& e) {
        RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                              "cv_bridge exception: %s", e.what());
        return;
    }

    const cv::Mat& frame = cv_ptr->image;
    if (frame.empty()) {
        return;
    }

    mavtrack::Prediction pred;
    try {
        pred = tracker_->step(frame);
    } catch (const std::exception& e) {
        RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                              "MAVNet step failed: %s", e.what());
        publish_result(cv::Rect(-1, -1, -1, -1), msg->header.stamp);
        return;
    }

    cv::Rect rect(-1, -1, -1, -1);
    if (pred.visible && pred.score >= static_cast<float>(min_score_)) {
        const float cx = pred.cxcywh[0];
        const float cy = pred.cxcywh[1];
        const float bw = pred.cxcywh[2];
        const float bh = pred.cxcywh[3];
        const int x1 = std::clamp(static_cast<int>(std::lround(cx - bw * 0.5f)), 0, frame.cols - 1);
        const int y1 = std::clamp(static_cast<int>(std::lround(cy - bh * 0.5f)), 0, frame.rows - 1);
        const int x2 = std::clamp(static_cast<int>(std::lround(cx + bw * 0.5f)), x1 + 1, frame.cols);
        const int y2 = std::clamp(static_cast<int>(std::lround(cy + bh * 0.5f)), y1 + 1, frame.rows);
        rect = cv::Rect(x1, y1, x2 - x1, y2 - y1);
    }

    publish_result(rect, msg->header.stamp);

    // ---- 帧率统计 ----
    const auto now_tp = std::chrono::steady_clock::now();
    if (has_last_frame_) {
        const double dt = std::chrono::duration<double>(now_tp - last_frame_tp_).count();
        if (dt > 1e-4) {
            const double inst_fps = 1.0 / dt;
            ema_fps_ = (ema_fps_ <= 0.0) ? inst_fps : (0.9 * ema_fps_ + 0.1 * inst_fps);
        }
    }
    last_frame_tp_ = now_tp;
    has_last_frame_ = true;
    ++frame_count_;

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                         "[%s] score=%.2f box=(%d,%d,%d,%d) infer=%.2fms fps=%.1f",
                         pred.status(), pred.score, rect.x, rect.y, rect.width, rect.height,
                         pred.inference_ms, ema_fps_);

    if (show_window_) {
        cv::Mat display = frame.clone();
        draw_overlay(display, pred, rect, ema_fps_);
        cv::imshow(window_name_, display);
    }
}

void VisionTrackerNode::window_callback()
{
    const int key = cv::waitKey(1) & 0xff;
    if (key == 'r' || key == 'R') {
        tracker_->reset();
        RCLCPP_INFO(this->get_logger(), "Tracker temporal state reset by user.");
    } else if (key == 'q' || key == 'Q' || key == 27 || !cvGetWindowHandle(window_name_.c_str())) {
        rclcpp::shutdown();
    }
}
