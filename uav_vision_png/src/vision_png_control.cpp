/**
 * vision_png_control.cpp
 *
 * 基于视觉的三维矢量比例导引（3D Vision-based PNG）实现
 *
 * 纯视觉导引链路（严禁使用目标 GPS）：
 *   1. 视觉-姿态时间戳同步（SLERP 查表消除俯仰/滚转延迟引入的虚假 LOS 跳变）
 *   2. 惯性系三维单位视线向量 α-β 滤波（平滑估计 u_los_hat 与 omega_los_hat）
 *   3. 三维球面纯比例导引（以 N * omega_los_hat 旋转期望速度方向 + 最大前置角保护）
 *   4. 软垂直视场边界保护（仅近边缘生效并在末端平滑退出，避免冲顶掠过）
 *   5. 惯性系视线方位角 + 视线角速度前馈偏航锁死（消除末端大 ex 脱锁）
 */

#include "uav_vision_png/vision_png_control.hpp"
#include <iomanip>
#include <cmath>
#include <algorithm>

namespace {
inline double clamp_d(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

inline double wrap_pi_d(double a) {
    while (a >  M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
}
} // namespace

// ============================================================
//  构造函数
// ============================================================
VisionPNG::VisionPNG() : Node("uav_vision_png")
{
    rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
    auto qos = rclcpp::QoS(
        rclcpp::QoSInitialization(qos_profile.history, 5), qos_profile);

    // ---- 参数声明（与 config/params.yaml 保持一致）----
    this->declare_parameter("focal_length",      focal_length_);
    this->declare_parameter("image_width",        image_width_);
    this->declare_parameter("image_height",       image_height_);
    this->declare_parameter("N_png",              N_png_);
    this->declare_parameter("speed_cmd",          speed_cmd_);
    this->declare_parameter("d_gain",             d_gain_);
    this->declare_parameter("kv",                 kv_);
    this->declare_parameter("kz",                 kz_);
    this->declare_parameter("k1_yaw",             k1_yaw_);
    this->declare_parameter("k2_yaw",             k2_yaw_);
    this->declare_parameter("k_ey",               k_ey_);
    this->declare_parameter("los_alpha",          los_alpha_);
    this->declare_parameter("los_beta",           los_beta_);
    this->declare_parameter("max_lead_rad",       max_lead_rad_);
    this->declare_parameter("vision_latency_s",   vision_latency_s_);
    this->declare_parameter("search_yaw_rate",    search_yaw_rate_);
    this->declare_parameter("ey_deadzone_px",     ey_deadzone_px_);
    this->declare_parameter("terminal_w_px",      terminal_w_px_);
    this->declare_parameter("standby_altitude",   standby_altitude_);
    this->declare_parameter("coast_thresh",       coast_thresh_);
    this->declare_parameter("lost_thresh",        lost_thresh_);
    this->declare_parameter("hit_radius",         static_cast<double>(hit_radius_));
    this->declare_parameter("csv_path",           csv_path_);

    focal_length_      = this->get_parameter("focal_length").as_double();
    image_width_       = this->get_parameter("image_width").as_int();
    image_height_      = this->get_parameter("image_height").as_int();
    N_png_             = this->get_parameter("N_png").as_double();
    speed_cmd_         = this->get_parameter("speed_cmd").as_double();
    d_gain_            = this->get_parameter("d_gain").as_double();
    kv_                = this->get_parameter("kv").as_double();
    kz_                = this->get_parameter("kz").as_double();
    k1_yaw_            = this->get_parameter("k1_yaw").as_double();
    k2_yaw_            = this->get_parameter("k2_yaw").as_double();
    k_ey_              = this->get_parameter("k_ey").as_double();
    los_alpha_         = this->get_parameter("los_alpha").as_double();
    los_beta_          = this->get_parameter("los_beta").as_double();
    max_lead_rad_      = this->get_parameter("max_lead_rad").as_double();
    vision_latency_s_  = this->get_parameter("vision_latency_s").as_double();
    search_yaw_rate_   = this->get_parameter("search_yaw_rate").as_double();
    ey_deadzone_px_    = this->get_parameter("ey_deadzone_px").as_double();
    terminal_w_px_     = this->get_parameter("terminal_w_px").as_int();
    standby_altitude_  = this->get_parameter("standby_altitude").as_double();
    coast_thresh_      = this->get_parameter("coast_thresh").as_int();
    lost_thresh_       = this->get_parameter("lost_thresh").as_int();
    hit_radius_        = static_cast<float>(this->get_parameter("hit_radius").as_double());
    csv_path_          = this->get_parameter("csv_path").as_string();

    // 相机→机体旋转矩阵（Cx→By, Cy→Bz, Cz→Bx）
    R_c2b_ << 0, 0, 1,
              1, 0, 0,
              0, 1, 0;

    // ============================================================
    //  发布者
    // ============================================================
    offboard_pub_ = create_publisher<OffboardControlMode>(
        "/px4_1/fmu/in/offboard_control_mode", 10);
    traj_pub_ = create_publisher<TrajectorySetpoint>(
        "/px4_1/fmu/in/trajectory_setpoint", 10);
    cmd_pub_ = create_publisher<VehicleCommand>(
        "/px4_1/fmu/in/vehicle_command", 10);
    data_pub_ = create_publisher<DataMsg>("/vpng_data", 10);

    // ============================================================
    //  订阅者 —— 导引专用
    // ============================================================
    detect_sub_ = create_subscription<RectMsg>(
        "/camera_detect_result", 10,
        [this](const RectMsg::UniquePtr msg) {
            detect_x_ = msg->x;
            detect_y_ = msg->y;
            detect_w_ = msg->width;
            detect_h_ = msg->height;
            detect_fresh_ = true;

            double now_s = this->now().seconds();
            double stamp_s = static_cast<double>(msg->header.stamp.sec) +
                             static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
            // 若图像时间戳与当前节点时钟同源且滞后在合理范围 [0, 0.5s]，直接使用；
            // 否则按配置的视觉延迟回推曝光时刻
            if (stamp_s > 0.0 && (now_s - stamp_s) >= -0.02 && (now_s - stamp_s) <= 0.5) {
                detect_img_time_s_ = stamp_s;
            } else {
                detect_img_time_s_ = now_s - vision_latency_s_;
            }

            stats_.total_detect_frames++;
            if (msg->width <= 0) {
                lost_frames_++;
                stats_.lost_frames_total++;
            } else {
                lost_frames_ = 0;
                if (state_ == VpngState::SEARCHING) {
                    RCLCPP_INFO(get_logger(), "→ 视觉检测到目标，进入 INTERCEPT");
                    png_initialized_ = false;
                    state_ = VpngState::INTERCEPT;
                } else if (state_ == VpngState::TRACK_LOST) {
                    RCLCPP_INFO(get_logger(), "→ 目标重新出现，恢复 INTERCEPT");
                    png_initialized_ = false;
                    state_ = VpngState::INTERCEPT;
                }
            }
        });

    odometry_sub_ = create_subscription<VehicleOdometry>(
        "/px4_1/fmu/out/vehicle_odometry", qos,
        [this](const VehicleOdometry::SharedPtr msg) {
            double q0 = msg->q[0], q1 = msg->q[1];
            double q2 = msg->q[2], q3 = msg->q[3];
            Eigen::Quaterniond q(q0, q1, q2, q3);
            if (q.norm() > 1e-6) {
                q.normalize();
                q_b2n_latest_ = q;
            }
            roll_  = std::atan2(2.0 * (q0*q1 + q2*q3), 1.0 - 2.0 * (q1*q1 + q2*q2));
            pitch_ = std::asin(clamp_d(2.0 * (q0*q2 - q3*q1), -1.0, 1.0));
            yaw_   = std::atan2(2.0 * (q0*q3 + q1*q2), 1.0 - 2.0 * (q2*q2 + q3*q3));

            double t_now = this->now().seconds();
            attitude_history_.push_back({t_now, q_b2n_latest_});
            // 保留最近 0.5s 姿态历史用于视觉时间对齐
            while (attitude_history_.size() > 2 &&
                   (t_now - attitude_history_.front().time_s) > 0.5) {
                attitude_history_.pop_front();
            }
        });

    local_pos_sub_ = create_subscription<VehicleLocalPosition>(
        "/px4_1/fmu/out/vehicle_local_position", qos,
        [this](const VehicleLocalPosition::SharedPtr msg) {
            vx_ = msg->vx;
            vy_ = msg->vy;
            vz_ = msg->vz;
            local_z_ = msg->z;
        });

    status_sub_ = create_subscription<VehicleStatus>(
        "/px4_1/fmu/out/vehicle_status", qos,
        [this](const VehicleStatus::SharedPtr msg) {
            offboard_active_ =
                (msg->nav_state == msg->NAVIGATION_STATE_OFFBOARD);
        });

    hover_sub_ = create_subscription<HoverThrustEstimate>(
        "/px4_1/fmu/out/hover_thrust_estimate", qos,
        [this](const HoverThrustEstimate::SharedPtr msg) {
            if (msg->hover_thrust_var < 0.0025f) {
                hover_thrust_    = msg->hover_thrust;
                hover_thrust_ok_ = true;
            }
        });

    // ============================================================
    //  订阅者 —— 纯统计用（导引算法严禁使用）
    // ============================================================
    self_gps_sub_ = create_subscription<SensorGps>(
        "/px4_1/fmu/out/vehicle_gps_position", qos,
        [this](const SensorGps::SharedPtr msg) {
            if (!lc_stats_init_) {
                lc_stats_ = GeographicLib::LocalCartesian(
                    msg->latitude_deg, msg->longitude_deg, msg->altitude_msl_m);
                lc_stats_init_ = true;
                RCLCPP_INFO(get_logger(),
                    "[统计] 坐标系原点初始化: lat=%.7f lon=%.7f",
                    msg->latitude_deg, msg->longitude_deg);
            }
            double e, n, u;
            lc_stats_.Forward(msg->latitude_deg, msg->longitude_deg,
                              msg->altitude_msl_m, e, n, u);
            self_pos_stats_ = {static_cast<float>(n),
                               static_cast<float>(e),
                               static_cast<float>(-u)};
        });

    target_gps_sub_ = create_subscription<SensorGps>(
        "/px4_2/fmu/out/vehicle_gps_position", qos,
        [this](const SensorGps::SharedPtr msg) {
            if (!lc_stats_init_) return;
            double e, n, u;
            lc_stats_.Forward(msg->latitude_deg, msg->longitude_deg,
                              msg->altitude_msl_m, e, n, u);
            target_pos_stats_ = {static_cast<float>(n),
                                 static_cast<float>(e),
                                 static_cast<float>(-u)};
            target_pos_ok_ = true;
        });

    // ============================================================
    //  定时器
    // ============================================================
    timer_control_ = create_wall_timer(
        std::chrono::microseconds(5000),
        std::bind(&VisionPNG::control_loop, this));

    timer_png_ = create_wall_timer(
        std::chrono::milliseconds(25),
        std::bind(&VisionPNG::png_calculate, this));

    RCLCPP_INFO(get_logger(),
        "VisionPNG(3D-Filter) 已启动 | focal=%.1f N=%.1f spd=%.1f alpha=%.2f beta=%.2f",
        focal_length_, N_png_, speed_cmd_, los_alpha_, los_beta_);
}

VisionPNG::~VisionPNG()
{
    if (csv_file_.is_open()) {
        csv_file_ << "\n# ========== 统计摘要 ==========\n";
        csv_file_ << "# 总检测帧数,"    << stats_.total_detect_frames << "\n";
        csv_file_ << "# 累计丢失帧数,"  << stats_.lost_frames_total   << "\n";
        csv_file_ << "# 最近接距离(m)," << stats_.min_distance         << "\n";
        if (stats_.hit_recorded) {
            csv_file_ << "# 命中时刻(s)," << stats_.intercept_time << "\n";
        }
        csv_file_.close();
        RCLCPP_INFO(get_logger(), "[统计] CSV 已保存至: %s", csv_path_.c_str());
    }
}

// ============================================================
//  按图像时间戳 SLERP 插值查询曝光瞬间机体姿态
// ============================================================
Eigen::Quaterniond VisionPNG::query_attitude_at(double img_time_s) const
{
    if (attitude_history_.empty()) {
        return q_b2n_latest_;
    }
    if (img_time_s <= attitude_history_.front().time_s) {
        return attitude_history_.front().q_b2n;
    }
    if (img_time_s >= attitude_history_.back().time_s) {
        return attitude_history_.back().q_b2n;
    }

    for (size_t i = attitude_history_.size() - 1; i > 0; --i) {
        const auto& s1 = attitude_history_[i];
        const auto& s0 = attitude_history_[i - 1];
        if (s0.time_s <= img_time_s && img_time_s <= s1.time_s) {
            double denom = s1.time_s - s0.time_s;
            if (denom < 1e-6) return s1.q_b2n;
            double alpha = clamp_d((img_time_s - s0.time_s) / denom, 0.0, 1.0);
            return s0.q_b2n.slerp(alpha, s1.q_b2n);
        }
    }
    return q_b2n_latest_;
}

// ============================================================
//  200 Hz 主控制循环
// ============================================================
void VisionPNG::control_loop()
{
    switch (state_) {
    case VpngState::TAKE_OFF:    handle_takeoff();    break;
    case VpngState::SEARCHING:   handle_searching();  break;
    case VpngState::INTERCEPT:   handle_intercept();  break;
    case VpngState::TRACK_LOST:  handle_track_lost(); break;
    case VpngState::DONE:        handle_done();       break;
    }
}

// ============================================================
//  40 Hz 三维视觉 PNG 视线滤波与导引角更新
// ============================================================
void VisionPNG::png_calculate()
{
    if (state_ != VpngState::INTERCEPT) return;

    double now_s = this->now().seconds();

    // ---- 分支 A: 目标短暂丢失 -> 仅外推预测视线向量与偏航，不重置 ----
    if (detect_w_ <= 0) {
        if (png_initialized_ && lost_frames_ < coast_thresh_) {
            double dt_pred = clamp_d(now_s - last_filter_time_s_, 0.005, 0.1);
            last_filter_time_s_ = now_s;
            // 视线按衰减角速度外推
            omega_los_hat_ *= 0.92;
            u_los_hat_ = (u_los_hat_ + omega_los_hat_.cross(u_los_hat_) * dt_pred).normalized();
            yaw_cmd_ = std::atan2(u_los_hat_(1), u_los_hat_(0));
            double rxy2 = u_los_hat_(0)*u_los_hat_(0) + u_los_hat_(1)*u_los_hat_(1);
            if (rxy2 > 1e-4) {
                Eigen::Vector3d u_dot = omega_los_hat_.cross(u_los_hat_);
                d_yaw_ = clamp_d((u_los_hat_(0)*u_dot(1) - u_los_hat_(1)*u_dot(0)) / rxy2, -1.5, 1.5);
            }
        }
        return;
    }

    // 仅在收到新检测帧时执行量测更新（避免重复帧污染视线角速度估计）
    if (!detect_fresh_) return;
    detect_fresh_ = false;

    // ---------- Step 1: 像素误差与相机系 LOS 向量 ----------
    double cx = image_width_  * 0.5;
    double cy = image_height_ * 0.5;
    ex_ = (detect_x_ + detect_w_ * 0.5) - cx;
    ey_ = (detect_y_ + detect_h_ * 0.5) - cy;

    Eigen::Vector3d los_cam(ex_, ey_, focal_length_);

    // ---------- Step 2: 时间对齐的姿态旋转 (Camera -> Body -> NED) ----------
    Eigen::Quaterniond q_sync = query_attitude_at(detect_img_time_s_);
    Eigen::Vector3d u_meas = (q_sync.toRotationMatrix() * R_c2b_ * los_cam).normalized();

    // ---------- Step 3: 首次初始化 ----------
    if (!png_initialized_) {
        u_los_hat_ = u_meas;
        omega_los_hat_.setZero();
        d_vel_hat_ = u_meas;
        outlier_streak_ = 0;
        last_filter_time_s_ = detect_img_time_s_;

        double rxy = std::hypot(u_los_hat_(0), u_los_hat_(1));
        LOS_angle_v_ = std::atan2(u_los_hat_(2), rxy);
        LOS_angle_z_ = std::atan2(u_los_hat_(0), u_los_hat_(1));
        last_LOS_angle_v_ = LOS_angle_v_;
        last_LOS_angle_z_ = LOS_angle_z_;
        d_v_angle_v_ = clamp_d(LOS_angle_v_, -max_elev_rad_, max_elev_rad_);
        d_v_angle_z_ = LOS_angle_z_;
        yaw_cmd_ = std::atan2(u_los_hat_(1), u_los_hat_(0));
        d_yaw_ = 0.0;

        png_initialized_ = true;
        RCLCPP_INFO(get_logger(),
            "[3D-PNG 初始化] u_los=(%.3f,%.3f,%.3f) yaw_cmd=%.3f",
            u_los_hat_(0), u_los_hat_(1), u_los_hat_(2), yaw_cmd_);
        return;
    }

    // ---------- Step 4: 球面 α-β 滤波器估计 u_los_hat 与 omega_los_hat ----------
    double dt = clamp_d(detect_img_time_s_ - last_filter_time_s_, 0.01, 0.25);
    last_filter_time_s_ = detect_img_time_s_;

    // 预测
    Eigen::Vector3d u_pred = (u_los_hat_ + omega_los_hat_.cross(u_los_hat_) * dt).normalized();

    // 残差旋转向量 r = u_pred x u_meas（方向为旋转轴，模长 sin(dtheta) ≈ dtheta）
    Eigen::Vector3d r_vec = u_pred.cross(u_meas);
    double r_norm = r_vec.norm();

    // 单帧野点门控（> 20° 跳变先降权，连续 2 帧才接受）
    double eff_alpha = los_alpha_;
    double eff_beta  = los_beta_;
    if (r_norm > 0.35 && outlier_streak_ < 1) {
        outlier_streak_++;
        eff_alpha *= 0.2;
        eff_beta  *= 0.1;
    } else {
        outlier_streak_ = 0;
    }

    // 状态更新
    u_los_hat_ = (u_pred + eff_alpha * r_vec.cross(u_pred)).normalized();
    omega_los_hat_ = omega_los_hat_ + (eff_beta / dt) * r_vec;
    // 保持 omega_los_hat 与 u_los_hat 正交并限幅（高速末端允许更高视线角速度）
    omega_los_hat_ -= omega_los_hat_.dot(u_los_hat_) * u_los_hat_;
    double w_norm = omega_los_hat_.norm();
    constexpr double kMaxOmegaLos = 4.0;
    if (w_norm > kMaxOmegaLos) {
        omega_los_hat_ *= (kMaxOmegaLos / w_norm);
    }

    // ---------- Step 5: 三维球面纯比例导引更新期望速度方向 d_vel_hat_ ----------
    // 支持 kv_/kz_ 分别缩放垂直与水平导引增益，默认均等于 N_png_
    double n_eff = N_png_;
    Eigen::Vector3d rot_vec = (n_eff * omega_los_hat_) * dt;
    double rot_angle = rot_vec.norm();
    if (rot_angle > 1e-6) {
        Eigen::AngleAxisd dR(rot_angle, rot_vec / rot_angle);
        d_vel_hat_ = (dR * d_vel_hat_).normalized();
    }

    // 限制前置角 <= max_lead_rad_（防止极端噪声下期望速度方向背离目标）
    double cos_lead = clamp_d(d_vel_hat_.dot(u_los_hat_), -1.0, 1.0);
    double lead_angle = std::acos(cos_lead);
    if (lead_angle > max_lead_rad_) {
        Eigen::Vector3d axis = u_los_hat_.cross(d_vel_hat_);
        if (axis.norm() > 1e-6) {
            Eigen::AngleAxisd clampR(max_lead_rad_, axis.normalized());
            d_vel_hat_ = (clampR * u_los_hat_).normalized();
        } else {
            d_vel_hat_ = u_los_hat_;
        }
    }

    // 限制期望速度仰角在 ±45° 内
    double d_rxy = std::hypot(d_vel_hat_(0), d_vel_hat_(1));
    d_v_angle_v_ = clamp_d(std::atan2(d_vel_hat_(2), d_rxy), -max_elev_rad_, max_elev_rad_);
    d_v_angle_z_ = std::atan2(d_vel_hat_(0), d_vel_hat_(1));
    d_vel_hat_ << std::cos(d_v_angle_v_) * std::sin(d_v_angle_z_),
                  std::cos(d_v_angle_v_) * std::cos(d_v_angle_z_),
                  std::sin(d_v_angle_v_);

    // 更新调试 LOS 角
    last_LOS_angle_v_ = LOS_angle_v_;
    last_LOS_angle_z_ = LOS_angle_z_;
    double u_rxy = std::hypot(u_los_hat_(0), u_los_hat_(1));
    LOS_angle_v_ = std::atan2(u_los_hat_(2), u_rxy);
    LOS_angle_z_ = std::atan2(u_los_hat_(0), u_los_hat_(1));

    // ---------- Step 6: 惯性系偏航锁死（期望偏航角 + 视线角速度前馈）----------
    // PX4 NED yaw = atan2(East, North) = atan2(u_y, u_x)
    yaw_cmd_ = std::atan2(u_los_hat_(1), u_los_hat_(0));
    double rxy2 = u_los_hat_(0)*u_los_hat_(0) + u_los_hat_(1)*u_los_hat_(1);
    if (rxy2 > 1e-4) {
        Eigen::Vector3d u_dot = omega_los_hat_.cross(u_los_hat_);
        double psi_dot = (u_los_hat_(0)*u_dot(1) - u_los_hat_(1)*u_dot(0)) / rxy2;
        d_yaw_ = clamp_d(psi_dot, -1.5, 1.5);
        if (std::abs(d_yaw_) > 0.05) {
            last_yaw_dir_ = (d_yaw_ > 0.0) ? 1.0 : -1.0;
        }
    } else {
        d_yaw_ = 0.0;
    }

    // ---------- Step 7: 发布 /vpng_data 调试话题 ----------
    Eigen::Vector3d Vt(vx_, vy_, vz_);
    DataMsg data{};
    data.d_v_angle_v      = static_cast<float>(d_v_angle_v_);
    data.d_v_angle_z      = static_cast<float>(d_v_angle_z_);
    data.v_angle_v        = static_cast<float>(std::atan2(Vt(2), std::hypot(Vt(0), Vt(1))));
    data.v_angle_z        = static_cast<float>(std::atan2(Vt(0), Vt(1)));
    data.los_angle_v      = static_cast<float>(LOS_angle_v_);
    data.los_angle_z      = static_cast<float>(LOS_angle_z_);
    data.diff_los_angle_v = static_cast<float>(wrap_pi_d(LOS_angle_v_ - last_LOS_angle_v_));
    data.diff_los_angle_z = static_cast<float>(wrap_pi_d(LOS_angle_z_ - last_LOS_angle_z_));
    data.ex               = static_cast<float>(ex_);
    data.ey               = static_cast<float>(ey_);
    data.yaw              = static_cast<float>(yaw_);
    data.pitch            = static_cast<float>(pitch_);
    data.roll             = static_cast<float>(roll_);
    data.pixel_u          = static_cast<float>(detect_x_ + detect_w_ * 0.5);
    data.pixel_v          = static_cast<float>(detect_y_ + detect_h_ * 0.5);
    data.vel_total        = static_cast<float>(Vt.norm());
    data_pub_->publish(data);
}

// ============================================================
//  状态机：TAKE_OFF
// ============================================================
void VisionPNG::handle_takeoff()
{
    // 2 Hz 节流发送 arm + offboard，避免 200Hz 刷屏堵塞 PX4 命令队列
    static int cmd_div = 0;
    if (!offboard_active_ && (cmd_div++ % 100 == 0)) {
        set_offboard_mode();
        arm();
    }

    if (takeoff_counter_ < takeoff_frames_) {
        publish_offboard_position_mode();
        publish_position_setpoint(0.0f, 0.0f, static_cast<float>(standby_altitude_));
        takeoff_counter_++;
        return;
    }

    float alt_err = std::abs(local_z_ - static_cast<float>(standby_altitude_));
    if (hover_thrust_ok_ && (alt_err < 1.2f || local_z_ <= static_cast<float>(standby_altitude_) + 1.2f)) {
        RCLCPP_INFO(get_logger(),
            "→ 起飞完成 z=%.2f hover_thrust=%.3f，进入 SEARCHING",
            local_z_, hover_thrust_);
        state_ = VpngState::SEARCHING;
        return;
    }

    // 若已解锁但位置环爬升缓慢（GPS 高度噪声/重载），改用速度环稳定爬升到待机高度
    publish_offboard_velocity_mode();
    float vz_climb = static_cast<float>(clamp_d((standby_altitude_ - local_z_) * 0.8, -2.2, 1.0));
    publish_velocity_setpoint(0.0f, 0.0f, vz_climb, static_cast<float>(yaw_), 0.0f);

    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
        "[TAKEOFF] z=%.2f/%.2f hover_ok=%s vz=%.2f",
        local_z_, static_cast<float>(standby_altitude_),
        hover_thrust_ok_ ? "YES" : "NO", vz_climb);
}

// ============================================================
//  状态机：SEARCHING（主动慢速旋转扫描，避免目标在初始视场外永远找不到）
// ============================================================
void VisionPNG::handle_searching()
{
    publish_offboard_velocity_mode();
    // 保持待机高度的微弱闭环 + 慢速水平扫描
    float vz_hold = static_cast<float>(clamp_d((standby_altitude_ - local_z_) * 1.0, -1.0, 1.0));
    publish_velocity_setpoint(0.0f, 0.0f, vz_hold,
                              std::nanf(""),
                              static_cast<float>(search_yaw_rate_));

    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
        "[SEARCHING] 主动旋转扫描目标... yaw=%.2f detect_w=%d", yaw_, detect_w_);
}

// ============================================================
//  状态机：INTERCEPT
// ============================================================
void VisionPNG::handle_intercept()
{
    static int cmd_div = 0;
    if (!offboard_active_ && (cmd_div++ % 100 == 0)) {
        set_offboard_mode();
        arm();
    }

    // ---- 目标丢失分级处理（无空窗：丢失即续飞，超过 coast/lost 阈值立即切 TRACK_LOST）----
    if (detect_w_ <= 0 || lost_frames_ > 0) {
        if (lost_frames_ >= lost_thresh_) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 500,
                "[INTERCEPT] 目标丢失 lost_frames=%d，切换 TRACK_LOST", lost_frames_);
            state_ = VpngState::TRACK_LOST;
            return;
        }
        // 短暂丢失：沿预测碰撞速度续飞，同时机头继续跟踪外推视线角
        publish_offboard_velocity_mode();
        publish_velocity_setpoint(coast_vx_, coast_vy_, coast_vz_,
                                  static_cast<float>(yaw_cmd_),
                                  static_cast<float>(d_yaw_));
        save_stats_to_csv();
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 200,
            "[INTERCEPT/COAST] 预测续飞 lost=%d v=(%.1f,%.1f,%.1f) yaw_cmd=%.2f",
            lost_frames_, coast_vx_, coast_vy_, coast_vz_, yaw_cmd_);
        return;
    }

    if (!png_initialized_) {
        // 等待首帧滤波初始化完成
        publish_offboard_velocity_mode();
        publish_velocity_setpoint(0.0f, 0.0f, 0.0f, static_cast<float>(yaw_), 0.0f);
        return;
    }

    // ---- 速度大小平滑加速（兼顾边缘对中控速 + 上视场防低头脱锁控速，末端全速穿透）----
    Eigen::Vector3d Vt(vx_, vy_, vz_);
    double fov_speed_scale = 1.0;
    if (detect_w_ < 150) {
        double edge_excess = std::max(0.0, std::abs(ex_) - 480.0);
        fov_speed_scale = std::min(fov_speed_scale, clamp_d(1.0 - edge_excess / 750.0, 0.45, 1.0));
    }
    if (detect_w_ < terminal_w_px_ && ey_ < -300.0) {
        // 目标逼近画面上边缘（高速低头所致）：适度降低前飞速度以减小低头角，保住垂直视场
        double top_excess = (-300.0 - ey_);
        fov_speed_scale = std::min(fov_speed_scale, clamp_d(1.0 - top_excess / 420.0, 0.58, 1.0));
    }
    double eff_speed_cap = speed_cmd_ * fov_speed_scale;
    double d_v = clamp_d(Vt.norm() + d_gain_, 2.0, eff_speed_cap);

    // 水平通道在积分前置方向 d_vel_hat_ 上叠加比例视线角速度前馈（PD 导引，抑制圆周转向滞后）
    Eigen::Vector3d u_dot = omega_los_hat_.cross(u_los_hat_);
    Eigen::Vector2d dir_xy(d_vel_hat_(0) + 0.30 * u_dot(0),
                           d_vel_hat_(1) + 0.30 * u_dot(1));
    double dir_xy_norm = dir_xy.norm();
    double horiz_scale = std::hypot(d_vel_hat_(0), d_vel_hat_(1));
    float vx_cmd, vy_cmd;
    if (dir_xy_norm > 1e-4) {
        vx_cmd = static_cast<float>((dir_xy(0) / dir_xy_norm) * horiz_scale * d_v);
        vy_cmd = static_cast<float>((dir_xy(1) / dir_xy_norm) * horiz_scale * d_v);
    } else {
        vx_cmd = static_cast<float>(d_vel_hat_(0) * d_v);
        vy_cmd = static_cast<float>(d_vel_hat_(1) * d_v);
    }

    // 垂直通道直接锚定惯性系视线仰角 u_los_hat_(2) + 视线垂向角速度阻尼，
    // 并叠加高速抗掉高升力补偿（抵消 x500_depth 高速大倾角推力掉高）
    double vz_dir = clamp_d(u_los_hat_(2) + 0.6 * u_dot(2), -0.65, 0.65);
    float vz_cmd = static_cast<float>(vz_dir * d_v);
    if (Vt.norm() > 4.5) {
        vz_cmd -= 0.35f;  // NED 负值=上升，抵消高速掉高
    }

    // ---- 软垂直视场边界保护（仅在目标逼近画面上下极边缘且未进入末端时生效）----
    if (std::abs(ey_) > ey_deadzone_px_) {
        double excess = std::abs(ey_) - ey_deadzone_px_;
        double sign_ey = (ey_ > 0.0) ? 1.0 : -1.0;
        double terminal_fade = 1.0;
        if (detect_w_ > terminal_w_px_) {
            terminal_fade = clamp_d(
                1.0 - static_cast<double>(detect_w_ - terminal_w_px_) / 120.0,
                0.0, 1.0);
        }
        float vz_barrier = static_cast<float>(
            clamp_d(sign_ey * k_ey_ * excess * terminal_fade, -2.0, 2.0));
        vz_cmd += vz_barrier;
    }

    // 缓存供续飞/平滑减速使用
    coast_vx_       = vx_cmd;
    coast_vy_       = vy_cmd;
    coast_vz_       = vz_cmd;
    coast_yaw_      = static_cast<float>(yaw_cmd_);
    coast_yaw_rate_ = static_cast<float>(d_yaw_);

    publish_offboard_velocity_mode();
    publish_velocity_setpoint(vx_cmd, vy_cmd, vz_cmd,
                              static_cast<float>(yaw_cmd_),
                              static_cast<float>(d_yaw_));

    save_stats_to_csv();

    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 200,
        "[INTERCEPT] v=(%.2f,%.2f,%.2f) yaw=%.2f(r=%.2f) |V|=%.2f ex=%.0f ey=%.0f w=%d",
        vx_cmd, vy_cmd, vz_cmd, yaw_cmd_, d_yaw_, Vt.norm(), ex_, ey_, detect_w_);
}

// ============================================================
//  状态机：TRACK_LOST（平滑减速避免急刹抬头丢视场，沿最后运动方向扫描）
// ============================================================
void VisionPNG::handle_track_lost()
{
    // 200Hz 下指数平滑减速（时间常数 ~0.5s），避免瞬间发 0 速度导致猛烈抬头看天
    coast_vx_ *= 0.985f;
    coast_vy_ *= 0.985f;
    coast_vz_ *= 0.96f;
    if (std::hypot(coast_vx_, coast_vy_) < 0.15f) {
        coast_vx_ = 0.0f;
        coast_vy_ = 0.0f;
        coast_vz_ = 0.0f;
    }

    float scan_yaw_rate = static_cast<float>(last_yaw_dir_ * search_yaw_rate_);
    publish_offboard_velocity_mode();
    publish_velocity_setpoint(coast_vx_, coast_vy_, coast_vz_,
                              std::nanf(""), scan_yaw_rate);

    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
        "[TRACK_LOST] 平滑减速旋转搜索... v=(%.1f,%.1f) scan_yaw=%.2f",
        coast_vx_, coast_vy_, scan_yaw_rate);
}

// ============================================================
//  状态机：DONE
// ============================================================
void VisionPNG::handle_done()
{
    publish_offboard_velocity_mode();
    publish_velocity_setpoint(0.0f, 0.0f, 0.0f, std::nanf(""), 0.0f);
    RCLCPP_INFO_ONCE(get_logger(), "★★★ 拦截完成，悬停中 ★★★");
}

// ============================================================
//  统计记录 —— 写 CSV（仅统计用，导引算法严禁调用）
// ============================================================
void VisionPNG::save_stats_to_csv()
{
    if (!csv_file_.is_open()) {
        csv_file_.open(csv_path_, std::ios::out);
        if (!csv_file_.is_open()) {
            RCLCPP_ERROR(get_logger(), "[统计] 无法打开 CSV 文件: %s", csv_path_.c_str());
            return;
        }
        csv_file_ << "time_s,"
                  << "self_x,self_y,self_z,"
                  << "target_x,target_y,target_z,"
                  << "dist_m,"
                  << "los_angle_v,los_angle_z,"
                  << "d_v_angle_v,d_v_angle_z,"
                  << "ex,ey,"
                  << "vx,vy,vz,"
                  << "detect_w,state\n";
        RCLCPP_INFO(get_logger(), "[统计] CSV 已创建: %s", csv_path_.c_str());
    }

    double ros_time = this->now().seconds();

    float dist = -1.0f;
    bool just_hit = false;
    if (target_pos_ok_) {
        dist = (target_pos_stats_ - self_pos_stats_).norm();

        if (static_cast<double>(dist) < stats_.min_distance) {
            stats_.min_distance = static_cast<double>(dist);
        }

        if (dist < hit_radius_ && !stats_.hit_recorded) {
            stats_.hit_recorded   = true;
            stats_.intercept_time = ros_time;
            just_hit = true;
            RCLCPP_WARN(get_logger(),
                "★ [统计] 检测到命中！真实距离=%.3f m (统计专用)", dist);
            state_ = VpngState::DONE;
        }
    }

    static int csv_counter = 0;
    csv_counter++;
    if ((csv_counter % 2 != 0) && !just_hit) {
        return;
    }

    csv_file_ << std::fixed << std::setprecision(4)
              << ros_time << ","
              << self_pos_stats_(0) << "," << self_pos_stats_(1) << "," << -self_pos_stats_(2) << ","
              << target_pos_stats_(0) << "," << target_pos_stats_(1) << "," << -target_pos_stats_(2) << ","
              << dist << ","
              << LOS_angle_v_ << "," << LOS_angle_z_ << ","
              << d_v_angle_v_ << "," << d_v_angle_z_ << ","
              << ex_ << "," << ey_ << ","
              << vx_ << "," << vy_ << "," << vz_ << ","
              << detect_w_ << ","
              << static_cast<int>(state_) << "\n";
    csv_file_.flush();
}

// ============================================================
//  PX4 发布辅助函数
// ============================================================
void VisionPNG::arm()
{
    publish_vehicle_command(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
}

void VisionPNG::set_offboard_mode()
{
    publish_vehicle_command(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f);
}

void VisionPNG::publish_offboard_position_mode()
{
    OffboardControlMode msg{};
    msg.position  = true;
    msg.velocity  = false;
    msg.timestamp = get_clock()->now().nanoseconds() / 1000;
    offboard_pub_->publish(msg);
}

void VisionPNG::publish_offboard_velocity_mode()
{
    OffboardControlMode msg{};
    msg.position  = false;
    msg.velocity  = true;
    msg.timestamp = get_clock()->now().nanoseconds() / 1000;
    offboard_pub_->publish(msg);
}

void VisionPNG::publish_position_setpoint(float x, float y, float z)
{
    TrajectorySetpoint msg{};
    msg.position  = {x, y, z};
    msg.velocity  = {std::nanf(""), std::nanf(""), std::nanf("")};
    msg.yaw       = static_cast<float>(yaw_);
    msg.timestamp = get_clock()->now().nanoseconds() / 1000;
    traj_pub_->publish(msg);
}

void VisionPNG::publish_velocity_setpoint(
    float vx, float vy, float vz, float yaw, float yaw_rate)
{
    TrajectorySetpoint msg{};
    msg.position  = {std::nanf(""), std::nanf(""), std::nanf("")};
    msg.velocity  = {vx, vy, vz};
    msg.yaw       = yaw;
    msg.yawspeed  = yaw_rate;
    msg.timestamp = get_clock()->now().nanoseconds() / 1000;
    traj_pub_->publish(msg);
}

void VisionPNG::publish_vehicle_command(uint16_t command, float p1, float p2)
{
    VehicleCommand msg{};
    msg.param1           = p1;
    msg.param2           = p2;
    msg.command          = command;
    msg.target_system    = 2;
    msg.target_component = 1;
    msg.source_system    = 1;
    msg.source_component = 1;
    msg.from_external    = true;
    msg.timestamp        = get_clock()->now().nanoseconds() / 1000;
    cmd_pub_->publish(msg);
}

int main(int argc, char* argv[])
{
    setvbuf(stdout, NULL, _IONBF, BUFSIZ);
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<VisionPNG>());
    rclcpp::shutdown();
    return 0;
}
