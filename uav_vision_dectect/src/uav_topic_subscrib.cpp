//
// Created by verse on 24-10-9.
//
#include "uav_topic_subscrib.hpp"
#include <iostream>
#include <chrono>
#include <vector>
#include <cmath>
#include <memory>
#include <algorithm>

void UavTopicSubscrib::initTensorRT()
{
    DetectorConfig config;
    config.modelPath = yolo_model_path_;
    config.confThreshold = std::min(0.35f, yolo_conf_thresh_);
    config.iouThreshold = 0.45f;
    config.inputWidth = 640;
    config.inputHeight = 640;

    try {
        RCLCPP_INFO(this->get_logger(), "Initializing YOLO Detector from: %s", config.modelPath.c_str());
        yolo_detector_ = std::make_unique<YoloDetector>(config);
        RCLCPP_INFO(this->get_logger(), "YOLO Detector Initialized Successfully.");
    } catch (const std::exception& e) {
        RCLCPP_ERROR(this->get_logger(), "Failed to initialize YOLO Detector: %s", e.what());
    }
}

UavTopicSubscrib::~UavTopicSubscrib()
{
    if (siam_tracker) {
        delete siam_tracker;
        siam_tracker = nullptr;
    }
}

UavTopicSubscrib::UavTopicSubscrib() : Node("uav_vision_dectect")
{
    // ---- 参数声明 ----
    this->declare_parameter<std::string>("yolo_model_path", yolo_model_path_);
    this->declare_parameter<bool>("enable_tracking", enable_tracking_);
    this->declare_parameter<double>("yolo_conf_thresh", static_cast<double>(yolo_conf_thresh_));
    this->declare_parameter<double>("track_score_thresh", static_cast<double>(track_score_thresh_));
    this->declare_parameter<int>("yolo_verify_interval", yolo_verify_interval_);
    this->declare_parameter<bool>("show_window", show_window_);

    yolo_model_path_      = this->get_parameter("yolo_model_path").as_string();
    enable_tracking_      = this->get_parameter("enable_tracking").as_bool();
    yolo_conf_thresh_     = static_cast<float>(this->get_parameter("yolo_conf_thresh").as_double());
    track_score_thresh_   = static_cast<float>(this->get_parameter("track_score_thresh").as_double());
    yolo_verify_interval_ = this->get_parameter("yolo_verify_interval").as_int();
    show_window_          = this->get_parameter("show_window").as_bool();

    /***********************************局部跟踪器初始化***********************************/
    std::string init_model = "/home/verser/ros2_ws/src/uav_vision_dectect/model/light_track/lighttrack_init";
    std::string update_model = "/home/verser/ros2_ws/src/uav_vision_dectect/model/light_track/lighttrack_update";
    siam_tracker = new LightTrack(init_model.c_str(), update_model.c_str());

    /***********************************初始化YOLO***********************************/
    initTensorRT();

    /***********************************话题订阅（深度1，始终处理最新帧）***********************************/
    uav_image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        "/camera/image",
        rclcpp::QoS(rclcpp::KeepLast(1)),
        std::bind(&UavTopicSubscrib::image_callback, this, std::placeholders::_1)
    );

    RCLCPP_INFO(this->get_logger(),
        "uav_vision_dectect started | track=%d yolo_conf=%.2f track_score=%.2f verify_int=%d gui=%d",
        enable_tracking_, yolo_conf_thresh_, track_score_thresh_, yolo_verify_interval_, show_window_);

    uav_result_rect = cv::Rect(-1, -1, -1, -1);
    uav_detect_result_publisher_ =
        this->create_publisher<uav_common_msg::msg::RectMsg>("/camera_detect_result", 10);
}

float UavTopicSubscrib::rect_iou(const cv::Rect& a, const cv::Rect& b)
{
    cv::Rect inter = a & b;
    if (inter.area() <= 0) return 0.0f;
    float union_area = static_cast<float>(a.area() + b.area() - inter.area());
    return union_area > 0.0f ? static_cast<float>(inter.area()) / union_area : 0.0f;
}

bool UavTopicSubscrib::detect_best_in_roi(
    const cv::Mat& frame, const cv::Rect& hint_rect,
    cv::Rect& best_rect, float& best_score)
{
    if (!yolo_detector_ || hint_rect.width <= 0 || hint_rect.height <= 0) return false;

    int roi_sz = std::max(640, std::max(hint_rect.width, hint_rect.height) * 4);
    roi_sz = std::min(roi_sz, std::min(frame.cols, frame.rows));

    int cx = hint_rect.x + hint_rect.width / 2;
    int cy = hint_rect.y + hint_rect.height / 2;
    int rx = std::clamp(cx - roi_sz / 2, 0, std::max(0, frame.cols - roi_sz));
    int ry = std::clamp(cy - roi_sz / 2, 0, std::max(0, frame.rows - roi_sz));

    cv::Rect roi_box(rx, ry, std::min(roi_sz, frame.cols - rx), std::min(roi_sz, frame.rows - ry));
    if (roi_box.width < 64 || roi_box.height < 64) return false;

    cv::Mat roi_img = frame(roi_box);
    std::vector<Detection> results = yolo_detector_->detect(roi_img);

    best_score = 0.0f;
    bool found = false;
    for (const auto& det : results) {
        if (det.conf > best_score) {
            best_score = det.conf;
            best_rect = cv::Rect(det.box.x + roi_box.x, det.box.y + roi_box.y,
                                 det.box.width, det.box.height)
                      & cv::Rect(0, 0, frame.cols, frame.rows);
            found = (best_rect.width > 0 && best_rect.height > 0 && best_rect.area() >= 10);
        }
    }
    return found && best_score >= roi_conf_thresh_;
}

bool UavTopicSubscrib::detect_best_full(
    const cv::Mat& frame, cv::Rect& best_rect, float& best_score)
{
    if (!yolo_detector_) return false;

    std::vector<Detection> results = yolo_detector_->detect(frame);
    best_score = 0.0f;
    bool found = false;
    for (const auto& det : results) {
        if (det.conf > best_score) {
            cv::Rect r = det.box & cv::Rect(0, 0, frame.cols, frame.rows);
            // 过滤紧贴画面左右边缘的小尺寸伪检（云层/天空边缘常见误检）
            bool edge_artifact = (r.width < 60) && (r.x <= 10 || (r.x + r.width) >= (frame.cols - 10));
            if (edge_artifact) continue;
            best_score = det.conf;
            best_rect = r;
            found = (best_rect.width > 0 && best_rect.height > 0 && best_rect.area() >= 10);
        }
    }
    return found && best_score >= yolo_conf_thresh_;
}

void UavTopicSubscrib::publish_result(
    const cv::Rect& rect, const builtin_interfaces::msg::Time& stamp)
{
    pub_uav_result_rect.header = std_msgs::msg::Header();
    // 保留相机原始曝光时间戳（若仿真未填则回退当前时间），供下游做姿态插值同步
    if (stamp.sec == 0 && stamp.nanosec == 0) {
        pub_uav_result_rect.header.stamp = this->now();
    } else {
        pub_uav_result_rect.header.stamp = stamp;
    }
    pub_uav_result_rect.x = rect.x;
    pub_uav_result_rect.y = rect.y;
    pub_uav_result_rect.width = rect.width;
    pub_uav_result_rect.height = rect.height;
    pub_uav_result_rect.depth = 0;

    uav_detect_result_publisher_->publish(pub_uav_result_rect);
}

void UavTopicSubscrib::image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
{
    cv_bridge::CvImagePtr cv_ptr;
    try {
        cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    } catch (cv_bridge::Exception& e) {
        RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
        return;
    }

    cv::Mat frame = cv_ptr->image;
    uav_camera_frame = frame;

    cv::Rect result_rect(-1, -1, -1, -1);
    bool target_found = false;
    std::string status_text;
    cv::Scalar color(0, 255, 0);

    double t = static_cast<double>(cv::getTickCount());

    bool need_yolo_detection = (!enable_tracking_) || (enable_tracking_ && light_track_flag == 0);

    // ===========================
    // 1. YOLO 检测 / 重捕获（优先局部原分辨率 ROI，失败回退全图）
    // ===========================
    if (need_yolo_detection && yolo_detector_) {
        cv::Rect safe_rect;
        float best_score = 0.0f;
        bool has_valid = false;

        if (frames_since_valid_ < 30 && last_valid_rect_.width > 0) {
            has_valid = detect_best_in_roi(frame, last_valid_rect_, safe_rect, best_score);
        }
        if (!has_valid) {
            has_valid = detect_best_full(frame, safe_rect, best_score);
        }

        if (has_valid) {
            if (!enable_tracking_) {
                result_rect = safe_rect;
                target_found = true;
                status_text = "YOLO (" + std::to_string(best_score).substr(0, 4) + ")";
                color = cv::Scalar(0, 0, 255);
                light_track_flag = 0;
            } else {
                light_track_flag = 1;
                track_frame_count_ = 0;
                verify_miss_count_ = 0;
                this->trackWindow = safe_rect;

                Bbox box;
                box.x0 = static_cast<float>(safe_rect.x);
                box.y0 = static_cast<float>(safe_rect.y);
                box.x1 = static_cast<float>(safe_rect.x + safe_rect.width);
                box.y1 = static_cast<float>(safe_rect.y + safe_rect.height);

                siam_tracker->init(frame.data, box, frame.rows, frame.cols);
                init_box_w_ = safe_rect.width;
                std::fill(std::begin(w_ring_), std::end(w_ring_), safe_rect.width);
                w_ring_idx_ = 0;

                result_rect = safe_rect;
                target_found = true;
                status_text = "Track Init (" + std::to_string(best_score).substr(0, 4) + ")";
                color = cv::Scalar(255, 0, 0);
            }
        }
    }

    // ===========================
    // 2. LightTrack 局部跟踪 + 周期性 ROI YOLO 校验防漂移
    // ===========================
    if (enable_tracking_ && light_track_flag == 1 && !need_yolo_detection) {
        siam_tracker->track(frame.data);
        track_frame_count_++;

        cv::Rect rect;
        cxy_wh_2_rect(siam_tracker->target_pos, siam_tracker->target_sz, rect);
        cv::Rect safe_rect = rect & cv::Rect(0, 0, frame.cols, frame.rows);

        // 物理合理性检查：
        // 1) 12 帧（~0.4s）滑动窗口内，远中距目标（w_old < 110px, d > 7m）按物理闭合速度最多放大 ~1.5x；
        //    若 0.4s 内框宽突增 >2.2x 且 >140px，必为 LightTrack 漂移到天空/背景，立即重置
        // 2) 持续超大框（>600px 超过 8 帧）或占据画面 >75% 也强制重置回 YOLO
        if (safe_rect.width > 600 || safe_rect.height > 450) {
            large_box_streak_++;
        } else {
            large_box_streak_ = 0;
        }
        int w_old = w_ring_[w_ring_idx_];
        w_ring_[w_ring_idx_] = safe_rect.width;
        w_ring_idx_ = (w_ring_idx_ + 1) % kWWindow;

        bool rapid_blowup = (w_old > 0 && w_old < 110) &&
                            (safe_rect.width > std::max(140, static_cast<int>(w_old * 2.2f)));
        bool box_blowup = rapid_blowup ||
                          (safe_rect.width > static_cast<int>(frame.cols * 0.75)) ||
                          (safe_rect.height > static_cast<int>(frame.rows * 0.80)) ||
                          (large_box_streak_ > 8);
        bool box_sane = (safe_rect.area() >= 10) && (!box_blowup);
        bool track_ok = box_sane &&
                        (!siam_tracker->target_pos_change(track_score_thresh_, 5));

        if (track_ok) {
            result_rect = safe_rect;
            target_found = true;
            status_text = "Track (" + std::to_string(siam_tracker->track_score).substr(0, 4) + ")";
            color = cv::Scalar(0, 255, 0);

            // 周期性 YOLO 校验（每 8 帧一次，始终启用防漂移；若框已较大直接跑全图校验）
            if (yolo_verify_interval_ > 0 && (track_frame_count_ % yolo_verify_interval_ == 0) && yolo_detector_) {
                cv::Rect yolo_rect;
                float yolo_score = 0.0f;
                bool verified = (safe_rect.width < 400)
                    ? detect_best_in_roi(frame, safe_rect, yolo_rect, yolo_score)
                    : detect_best_full(frame, yolo_rect, yolo_score);
                if (verified) {
                    verify_miss_count_ = 0;
                    if (rect_iou(safe_rect, yolo_rect) < 0.45f) {
                        Bbox box{
                            static_cast<float>(yolo_rect.x),
                            static_cast<float>(yolo_rect.y),
                            static_cast<float>(yolo_rect.x + yolo_rect.width),
                            static_cast<float>(yolo_rect.y + yolo_rect.height)
                        };
                        siam_tracker->init(frame.data, box, frame.rows, frame.cols);
                        init_box_w_ = yolo_rect.width;
                        std::fill(std::begin(w_ring_), std::end(w_ring_), yolo_rect.width);
                        w_ring_idx_ = 0;
                        result_rect = yolo_rect;
                        large_box_streak_ = 0;
                        status_text = "Re-anchored";
                        color = cv::Scalar(255, 165, 0);
                    }
                } else {
                    verify_miss_count_++;
                    // 仅当 LightTrack 置信度偏低、贴近画面边缘或框体异常偏大时才在 YOLO 连续 2 次漏检后重置；
                    // 画面中央高置信度合理尺寸的跟踪框绝不误杀，保证终末近距（草地背景）连续锁死直至命中
                    int cx = safe_rect.x + safe_rect.width / 2;
                    bool near_edge = (cx < 180) || (cx > frame.cols - 180);
                    bool low_conf_or_huge = (siam_tracker->track_score < 0.50f) ||
                                            (safe_rect.width > 420) ||
                                            (safe_rect.height > 360) ||
                                            near_edge;
                    if (low_conf_or_huge && verify_miss_count_ >= 2) {
                        target_found = false;
                        result_rect = cv::Rect(-1, -1, -1, -1);
                        light_track_flag = 0;
                        large_box_streak_ = 0;
                        status_text = "Drift Reset";
                    }
                }
            }
        } else {
            // 跟踪丢帧时当帧立即尝试一次局部 ROI YOLO 快速救回，减少 1 帧空窗
            cv::Rect rescue_rect;
            float rescue_score = 0.0f;
            if (yolo_detector_ && last_valid_rect_.width > 0 &&
                detect_best_in_roi(frame, last_valid_rect_, rescue_rect, rescue_score)) {
                Bbox box{
                    static_cast<float>(rescue_rect.x),
                    static_cast<float>(rescue_rect.y),
                    static_cast<float>(rescue_rect.x + rescue_rect.width),
                    static_cast<float>(rescue_rect.y + rescue_rect.height)
                };
                siam_tracker->init(frame.data, box, frame.rows, frame.cols);
                init_box_w_ = rescue_rect.width;
                std::fill(std::begin(w_ring_), std::end(w_ring_), rescue_rect.width);
                w_ring_idx_ = 0;
                result_rect = rescue_rect;
                target_found = true;
                track_frame_count_ = 0;
                verify_miss_count_ = 0;
                status_text = "ROI Rescue";
                color = cv::Scalar(0, 200, 255);
            } else {
                status_text = "Track Lost";
                light_track_flag = 0;
            }
        }
    }

    // ===========================
    // 3. 事件驱动发布（严格 1 帧图像 → 1 帧结果）
    // ===========================
    if (target_found) {
        uav_result_rect = result_rect;
        last_valid_rect_ = result_rect;
        frames_since_valid_ = 0;
    } else {
        uav_result_rect = cv::Rect(-1, -1, -1, -1);
        frames_since_valid_++;
    }
    publish_result(uav_result_rect, msg->header.stamp);

    // ===========================
    // 4. 可选可视化显示
    // ===========================
    if (show_window_) {
        if (target_found) {
            cv::rectangle(frame, result_rect, color, 2);
            cv::putText(frame, status_text, cv::Point(20, 40),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, color, 2);
        } else if (!status_text.empty()) {
            cv::putText(frame, status_text, cv::Point(20, 40),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
        }
        double fps = cv::getTickFrequency() / ((double)cv::getTickCount() - t);
        std::string frameLabel = "FPS: " + std::to_string(fps).substr(0, 5);
        cv::putText(frame, frameLabel, cv::Point(20, 80),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 0), 2);

        cv::namedWindow("Result", cv::WINDOW_NORMAL);
        cv::resizeWindow("Result", 640, 640);
        cv::imshow("Result", frame);
        cv::waitKey(1);
    }
}

void UavTopicSubscrib::cxy_wh_2_rect(const cv::Point2f& pos, const cv::Point2f& sz, cv::Rect &rect)
{
    rect.x = std::max(0, static_cast<int>(std::round(pos.x - sz.x * 0.5f)));
    rect.y = std::max(0, static_cast<int>(std::round(pos.y - sz.y * 0.5f)));
    rect.width = std::max(1, static_cast<int>(std::round(sz.x)));
    rect.height = std::max(1, static_cast<int>(std::round(sz.y)));
}
