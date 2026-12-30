#pragma once

#include <chrono>
#include <memory>
#include <string>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/core/mat.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "mavtrack/tracker.hpp"
#include "uav_common_msg/msg/rect_msg.hpp"

class VisionTrackerNode : public rclcpp::Node
{
public:
    VisionTrackerNode();
    ~VisionTrackerNode() override;

private:
    void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr msg);
    void window_callback();
    void publish_result(const cv::Rect& rect, const builtin_interfaces::msg::Time& stamp);
    void draw_overlay(cv::Mat& canvas, const mavtrack::Prediction& pred,
                      const cv::Rect& rect, double fps);

    // ---- ROS 2 通信 ----
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<uav_common_msg::msg::RectMsg>::SharedPtr detect_pub_;
    rclcpp::TimerBase::SharedPtr window_timer_;

    // ---- 端到端跟踪器 ----
    std::unique_ptr<mavtrack::Tracker> tracker_;

    // ---- 可配置参数 ----
    std::string model_path_ = "/home/verser/ros2_ws/src/uav_vision_tracker/models/mavnet.onnx";
    std::string image_topic_ = "/camera/image";
    std::string result_topic_ = "/camera_detect_result";
    int device_ = 0;
    bool cuda_graph_ = true;
    bool tf32_ = true;
    double min_score_ = 0.0;
    bool show_window_ = true;
    int window_width_ = 960;
    int window_height_ = 540;
    std::string window_name_ = "UAV Vision Tracker (MAVNet)";

    // ---- 运行统计 ----
    uint64_t frame_count_ = 0;
    double ema_fps_ = 0.0;
    std::chrono::steady_clock::time_point last_frame_tp_{};
    bool has_last_frame_ = false;
};
