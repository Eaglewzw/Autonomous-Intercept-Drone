#pragma once
/*
 * vision_png_control.hpp
 *
 * 基于视觉的三维矢量比例导引（3D Vision-based Proportional Navigation Guidance）
 *
 * 导引算法（纯视觉，严禁使用目标 GPS）：
 *   1. 视觉-姿态时间戳同步：维护 VehicleOdometry 四元数历史队列，按图像曝光时刻 SLERP 插值姿态
 *   2. 三维单位视线向量 α-β 滤波：在惯性 NED 系平滑估计单位视线向量 u_hat 及视线角速度 omega_los
 *   3. 三维球面纯比例导引（3D Vector PNG）：以 N * omega_los 旋转期望速度方向 d_hat，
 *      并施加最大前置角约束（防噪声发散）与软视场边界保护（消除硬加 ey*k_ey 导致的冲顶问题）
 *   4. 惯性系视线方位角 + 角速度前馈偏航锁定（消除末端大横向像素误差脱锁）
 *   5. 主动旋转搜索 + 预测续飞与平滑减速恢复
 */

#include <rclcpp/rclcpp.hpp>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <fstream>
#include <string>
#include <array>
#include <deque>
#include <chrono>

// PX4 消息
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_local_position.hpp>
#include <px4_msgs/msg/sensor_gps.hpp>
#include <px4_msgs/msg/hover_thrust_estimate.hpp>

// 自定义消息
#include <uav_common_msg/msg/rect_msg.hpp>
#include <uav_common_msg/msg/data.hpp>

// 地理坐标库（仅统计模块使用）
#include <GeographicLib/LocalCartesian.hpp>

using OffboardControlMode  = px4_msgs::msg::OffboardControlMode;
using TrajectorySetpoint   = px4_msgs::msg::TrajectorySetpoint;
using VehicleCommand       = px4_msgs::msg::VehicleCommand;
using VehicleStatus        = px4_msgs::msg::VehicleStatus;
using VehicleOdometry      = px4_msgs::msg::VehicleOdometry;
using VehicleLocalPosition = px4_msgs::msg::VehicleLocalPosition;
using SensorGps            = px4_msgs::msg::SensorGps;
using HoverThrustEstimate  = px4_msgs::msg::HoverThrustEstimate;
using RectMsg              = uav_common_msg::msg::RectMsg;
using DataMsg              = uav_common_msg::msg::Data;

enum class VpngState : uint8_t {
    TAKE_OFF,       // 起飞到待机高度，等待悬停推力收敛
    SEARCHING,      // 已到高度，主动慢旋扫描目标
    INTERCEPT,      // 三维视觉 PNG 导引拦截中
    TRACK_LOST,     // 目标长时间丢失，平滑减速并旋转搜索
    DONE            // 拦截完成（命中目标）
};

struct AttitudeSample {
    double time_s;
    Eigen::Quaterniond q_b2n;
};

class VisionPNG : public rclcpp::Node
{
public:
    VisionPNG();
    ~VisionPNG();

private:
    // ----------------------------------------------------------
    //  核心控制循环
    // ----------------------------------------------------------
    void control_loop();          ///< 200 Hz 心跳/状态机/指令发布
    void png_calculate();         ///< 40  Hz 视觉三维 PNG 滤波与更新

    // ----------------------------------------------------------
    //  姿态时间同步辅助
    // ----------------------------------------------------------
    Eigen::Quaterniond query_attitude_at(double img_time_s) const;

    // ----------------------------------------------------------
    //  状态机各阶段处理
    // ----------------------------------------------------------
    void handle_takeoff();
    void handle_searching();
    void handle_intercept();
    void handle_track_lost();
    void handle_done();

    // ----------------------------------------------------------
    //  PX4 发布辅助
    // ----------------------------------------------------------
    void arm();
    void set_offboard_mode();
    void publish_offboard_position_mode();
    void publish_offboard_velocity_mode();
    void publish_position_setpoint(float x, float y, float z);
    void publish_velocity_setpoint(float vx, float vy, float vz,
                                   float yaw, float yaw_rate);
    void publish_vehicle_command(uint16_t command, float p1 = 0.0f, float p2 = 0.0f);

    // ----------------------------------------------------------
    //  统计 / CSV 记录（不参与导引）
    // ----------------------------------------------------------
    void save_stats_to_csv();

    // ----------------------------------------------------------
    //  定时器
    // ----------------------------------------------------------
    rclcpp::TimerBase::SharedPtr timer_control_;   ///< 200 Hz
    rclcpp::TimerBase::SharedPtr timer_png_;       ///< 40  Hz

    // ----------------------------------------------------------
    //  发布者
    // ----------------------------------------------------------
    rclcpp::Publisher<OffboardControlMode>::SharedPtr  offboard_pub_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr   traj_pub_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr       cmd_pub_;
    rclcpp::Publisher<DataMsg>::SharedPtr              data_pub_;

    // ----------------------------------------------------------
    //  订阅者 —— 导引用
    // ----------------------------------------------------------
    rclcpp::Subscription<RectMsg>::SharedPtr              detect_sub_;
    rclcpp::Subscription<VehicleOdometry>::SharedPtr      odometry_sub_;
    rclcpp::Subscription<VehicleLocalPosition>::SharedPtr local_pos_sub_;
    rclcpp::Subscription<VehicleStatus>::SharedPtr        status_sub_;
    rclcpp::Subscription<HoverThrustEstimate>::SharedPtr  hover_sub_;

    // ----------------------------------------------------------
    //  订阅者 —— 纯统计用（导引算法禁止使用这些数据）
    // ----------------------------------------------------------
    rclcpp::Subscription<SensorGps>::SharedPtr self_gps_sub_;
    rclcpp::Subscription<SensorGps>::SharedPtr target_gps_sub_;

    // ===========================================================
    //  ██  导引相关成员变量  ██
    // ===========================================================

    // ---- 相机内参（IMX214 @ OAK-D Lite，hFOV=1.204rad, 1920x1080）----
    double focal_length_  = 1397.2;
    int    image_width_   = 1920;
    int    image_height_  = 1080;

    // 相机→机体坐标系旋转矩阵 R_c2b（Cx→By, Cy→Bz, Cz→Bx）
    Eigen::Matrix3d R_c2b_;

    // ---- 最新检测结果 ----
    int detect_x_      = 0;
    int detect_y_      = 0;
    int detect_w_      = -1;
    int detect_h_      = 0;
    bool detect_fresh_ = false;
    double detect_img_time_s_ = 0.0;  ///< 图像原始曝光时间戳 (s)
    double last_filter_time_s_ = 0.0;

    // 连续丢失帧计数与阈值（消除 coast 与 lost 之间的盲加速空窗）
    int lost_frames_   = 0;
    int coast_thresh_  = 25;   ///< 低于此值时基于预测视线惯性续飞（约 0.8s@30Hz）
    int lost_thresh_   = 25;   ///< 达到此值直接切换 TRACK_LOST 平滑减速搜索

    // ---- 自身状态（导引使用）----
    double roll_  = 0.0;
    double pitch_ = 0.0;
    double yaw_   = 0.0;
    Eigen::Quaterniond q_b2n_latest_{1.0, 0.0, 0.0, 0.0};
    std::deque<AttitudeSample> attitude_history_;
    double vision_latency_s_ = 0.03;  ///< 当图像时间戳与节点时钟不同源时的补偿延迟 (s)

    float vx_ = 0.0f;
    float vy_ = 0.0f;
    float vz_ = 0.0f;
    float local_z_ = 0.0f;

    float hover_thrust_    = 0.5f;
    bool  hover_thrust_ok_ = false;
    bool  offboard_active_ = false;

    // ---- 三维矢量 PNG 滤波器与导引状态 ----
    Eigen::Vector3d u_los_hat_{1.0, 0.0, 0.0};      ///< 滤波后惯性系单位视线向量 (NED)
    Eigen::Vector3d omega_los_hat_{0.0, 0.0, 0.0};  ///< 滤波后惯性系视线角速度 (rad/s, NED)
    Eigen::Vector3d d_vel_hat_{1.0, 0.0, 0.0};      ///< 期望速度单位方向向量 (NED)
    int outlier_streak_ = 0;

    double LOS_angle_v_      = 0.0;
    double LOS_angle_z_      = 0.0;
    double last_LOS_angle_v_ = 0.0;
    double last_LOS_angle_z_ = 0.0;

    double d_v_angle_v_  = 0.0;
    double d_v_angle_z_  = 0.0;

    double ex_ = 0.0;
    double ey_ = 0.0;

    // ---- PNG 与滤波器参数 ----
    double N_png_          = 4.5;    ///< 三维比例导引导航比 N
    double speed_cmd_      = 7.5;    ///< 期望冲击速度上限 (m/s，兼顾高速拦截与 x500_depth 推力裕度防掉高)
    double d_gain_         = 1.5;    ///< 平滑加速步长 (m/s)
    double kv_             = 4.5;    ///< 兼容旧参数（作为垂直导航比缩放）
    double kz_             = 4.5;    ///< 兼容旧参数（作为水平导航比缩放）
    double los_alpha_      = 0.55;   ///< 视线 α-β 滤波位置增益
    double los_beta_       = 0.22;   ///< 视线 α-β 滤波角速度增益
    double max_lead_rad_   = 0.95;   ///< 最大前置角限幅 (~54°)，防止噪声导致背离目标
    double max_elev_rad_   = M_PI / 4.0; ///< 最大俯仰速度角 (±45°)

    // ---- 惯性系偏航锁定参数 ----
    double k1_yaw_          = 0.0005; ///< 保留兼容参数
    double k2_yaw_          = 0.0002;
    double yaw_cmd_         = 0.0;    ///< 期望偏航角 (rad, PX4 NED: North=0, East=+pi/2)
    double d_yaw_           = 0.0;    ///< 期望偏航前馈角速率 (rad/s)
    double search_yaw_rate_ = 0.75;   ///< SEARCHING / TRACK_LOST 主动扫描角速率 (rad/s)
    double last_yaw_dir_    = 1.0;    ///< 最近目标偏航移动方向 (+1/-1)

    // ---- 软视场边界保护参数 ----
    double k_ey_            = 0.008;  ///< 边界区垂直保护增益 (m/s per px)
    double ey_deadzone_px_  = 220.0;  ///< 超过此像素偏差启动软视场保护 (半高 540px)
    int    terminal_w_px_   = 220;    ///< 超过此目标框宽后逐步关闭视场偏置，确保末端纯三维碰撞

    // 续飞/平滑减速缓存
    float coast_vx_  = 0.0f;
    float coast_vy_  = 0.0f;
    float coast_vz_  = 0.0f;
    float coast_yaw_ = 0.0f;
    float coast_yaw_rate_ = 0.0f;

    bool png_initialized_ = false;

    // 起飞参数：略高于目标 5m 约 1.8m，兼顾天空背景高置信度检测与俯冲视场余量
    double standby_altitude_  = -6.8;
    int    takeoff_counter_   = 0;
    int    takeoff_frames_    = 500;

    // 状态机
    VpngState state_ = VpngState::TAKE_OFF;

    // ===========================================================
    //  ██  统计记录成员变量（不参与导引）██
    // ===========================================================
    GeographicLib::LocalCartesian lc_stats_;
    bool lc_stats_init_ = false;

    Eigen::Vector3f self_pos_stats_   = {0, 0, 0};
    Eigen::Vector3f target_pos_stats_ = {0, 0, 0};
    bool target_pos_ok_ = false;

    float hit_radius_ = 0.5f;

    std::ofstream csv_file_;
    std::string   csv_path_ = "/home/verser/ros2_ws/vpng_intercept_stats.csv";

    struct InterceptStats {
        int    total_detect_frames  = 0;
        int    lost_frames_total    = 0;
        double min_distance         = 1e9;
        double intercept_time       = -1.0;
        bool   hit_recorded         = false;
    } stats_;
};
