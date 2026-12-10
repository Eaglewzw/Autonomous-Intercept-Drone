#pragma once

#include <opencv2/core/mat.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>

#include <px4_msgs/msg/vehicle_global_position.hpp>
#include <px4_msgs/msg/vehicle_local_position.hpp>


#include "LightTrack.h"
#include <px4_msgs/msg/sensor_gps.hpp>

#include "uav_common_msg/msg/rect_msg.hpp"

#include "yolo_detector.hpp"


class UavTopicSubscrib : public rclcpp::Node
{

    public:
        cv::Mat uav_camera_frame;
        cv::Rect uav_result_rect;
        UavTopicSubscrib();
        // 析构函数释放资源
        ~UavTopicSubscrib();


    private:
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr uav_image_sub_;
        rclcpp::Subscription<px4_msgs::msg::VehicleGlobalPosition>::SharedPtr global_position_sub_;
        rclcpp::Subscription<px4_msgs::msg::VehicleLocalPosition>::SharedPtr local_position_sub_;
        rclcpp::Subscription<px4_msgs::msg::SensorGps>::SharedPtr gps_position_sub_;


        rclcpp::Publisher<uav_common_msg::msg::RectMsg>::SharedPtr uav_detect_result_publisher_;
        
        
        uav_common_msg::msg::RectMsg pub_uav_result_rect;

        cv_bridge::CvImagePtr orig_cv_ptr;


        /************************LightTrack跟踪部分************************/
        cv::Rect trackWindow;
        cv::Mat init_window;

        LightTrack *siam_tracker;
        int light_track_flag = 0;

        // 上一次有效框（用于局部原分辨率 ROI 检测与周期性重校验）
        cv::Rect last_valid_rect_{-1, -1, -1, -1};
        int frames_since_valid_ = 1000;
        int track_frame_count_  = 0;
        int verify_miss_count_  = 0;
        int large_box_streak_   = 0;
        int init_box_w_         = 0;
        static constexpr int kWWindow = 12;
        int w_ring_[kWWindow]   = {0};
        int w_ring_idx_         = 0;

        // 可配置参数
        std::string yolo_model_path_ = "/home/verser/ros2_ws/src/uav_vision_dectect/model/yolov5/GDUT_UAV.onnx";
        bool  enable_tracking_       = true;
        float yolo_conf_thresh_      = 0.78f;  ///< 全图初捕阈值（抑制云层/边缘误检）
        float roi_conf_thresh_       = 0.38f;  ///< 局部 ROI 校验/救回阈值（提高草地背景近距召回）
        float track_score_thresh_    = 0.35f;
        int   yolo_verify_interval_  = 8;
        bool  show_window_           = true;

        /************************YOLO Detector 资源成员变量************************/

        // 初始化 YOLO Detector 的函数
        void initTensorRT();

        std::unique_ptr<YoloDetector> yolo_detector_;

        /**************************************************/
        bool detect_best_in_roi(const cv::Mat& frame, const cv::Rect& hint_rect,
                                cv::Rect& best_rect, float& best_score);
        bool detect_best_full(const cv::Mat& frame,
                              cv::Rect& best_rect, float& best_score);
        static float rect_iou(const cv::Rect& a, const cv::Rect& b);
        void publish_result(const cv::Rect& rect, const builtin_interfaces::msg::Time& stamp);

        void image_callback(const sensor_msgs::msg::Image::SharedPtr msg);
        void global_position_callback(const px4_msgs::msg::VehicleGlobalPosition::SharedPtr msg);
        void cxy_wh_2_rect(const cv::Point2f& pos, const cv::Point2f& sz, cv::Rect &rect);
};



