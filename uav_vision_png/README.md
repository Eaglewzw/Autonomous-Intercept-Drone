# uav_vision_png — 基于视觉的三维比例导引拦截 (Vision-based 3D PNG)

本功能包为无人机纯视觉自主拦截制导控制节点，整体思想参考 IEEE T-IE 2025 论文 *"Precise Interception Flight Targets by Image-based Visual Servoing of Multicopter"*。与原论文采用角速率/推力环直接控制不同，本实现采用**纯视觉三维矢量比例导引（3D Vector PNG）+ PX4 速度环控制**，通过单目相机实现对动态非合作飞行目标的拦截。

<div align="center">
  <img src="assets/vision_png_architecture.png" alt="uav_vision_png 系统架构图" width="90%">
</div>

## 🚀 核心特性

- **视觉 + 比例导引（3D PNG）**：纯视觉提取惯性系视线角并引入比例导引律，通过控制速度方向使拦截轨迹更平滑，显著降低末端过载。
- **视野保持控制器 (FOV Holding)**：水平方向偏航锁定、纵向软视场边界保护，确保目标在拦截过程中始终处于相机视野内。
- **多状态机管理**：包含起飞 (`TAKE_OFF`)、搜索 (`SEARCHING`)、拦截 (`INTERCEPT`)、丢失重搜 (`TRACK_LOST`) 与完成 (`DONE`) 完整逻辑。
- **PX4 Offboard 模式集成**：兼容 PX4 固件，支持位置环起飞与速度环导引控制。

## 🧠 算法原理

核心实现位于 `src/vision_png_control.cpp` 与 `include/uav_vision_png/vision_png_control.hpp`，分为三个层面：

### 1. 引导层 (Guidance Layer)

由像素偏差 `ex`、`ey` 与相机焦距 `f` 构造相机系视线向量，经外参旋转矩阵与曝光时刻 SLERP 同步的机体姿态变换至惯性 NED 系并单位化：

$$
\mathbf{v}_{\mathrm{cam}} = \begin{bmatrix} e_x \\ e_y \\ f \end{bmatrix}, \qquad
\mathbf{u}_{\mathrm{meas}} = \frac{R_{b2n}(q_{\mathrm{sync}})\, R_{c2b}\, \mathbf{v}_{\mathrm{cam}}}{\left\|R_{b2n}(q_{\mathrm{sync}})\, R_{c2b}\, \mathbf{v}_{\mathrm{cam}}\right\|}
$$

随后通过球面 α-β 滤波器估计惯性系单位视线向量与视线角速度，按比例导引律旋转期望速度方向，使视线角速率趋于零：

$$
\frac{d\sigma}{dt} = N \frac{dq}{dt}, \qquad
\Delta\boldsymbol{\theta} = N\, \hat{\boldsymbol{\omega}}_{\mathrm{los}}\, \Delta t
$$

实现中直接以角位移向量在三维球面上旋转期望速度单位向量，并施加最大前置角（`max_lead_rad`）与俯仰角（±45°）限幅。

### 2. 视野保持层 (FOV Holding Layer)

- **水平方向（`ex`）**：以滤波后惯性系视线方位角作为期望偏航角，并叠加视线方位角速率前馈，使机头持续对准目标：

$$
\psi_d = \mathrm{atan2}(u_y, u_x)
$$

- **纵向方向（`ey`）**：仅在纵向像素偏差超出死区 `ey_deadzone_px` 时叠加垂直速度补偿 `k_ey`，并在目标框宽超过 `terminal_w_px` 时平滑退出，保证末端精确命中。

最终实现视野保持控制目标：

$$
\begin{cases}
e_x \rightarrow 0 \\
|e_y| \le \epsilon
\end{cases}
$$

### 3. 控制层 (Control Layer)

- **位置模式**：用于 `TAKE_OFF` 阶段，爬升至待机高度 `standby_altitude` 并等待悬停推力估计收敛。
- **速度模式**：用于 `SEARCHING`、`INTERCEPT` 与 `TRACK_LOST` 阶段，输出期望速度矢量与偏航指令至 `/px4_1/fmu/in/trajectory_setpoint`。

## 🎮 使用说明

### 1. 自动化状态机流程

- **TAKE_OFF**：节点启动后自动解锁（Arm）并切换至 Offboard 模式，升至 `standby_altitude`（默认 `-6.8 m`，NED），等待 PX4 悬停推力方差收敛后切换至搜索状态。
- **SEARCHING**：在待机高度保持悬停并以 `search_yaw_rate` 主动慢速旋转扫描，一旦 `/camera_detect_result` 检出有效目标立即转入拦截。
- **INTERCEPT**：以 40 Hz 更新三维视觉 PNG 导引、200 Hz 下发速度指令；若目标短暂丢失（`< coast_thresh`），沿衰减视线角速度与缓存速度惯性续飞。
- **TRACK_LOST**：若目标连续丢失达到 `lost_thresh` 帧，平滑减速并重新旋转扫描；重新捕获目标后自动恢复 `INTERCEPT`。
- **DONE**：统计模块检测到相对距离小于 `hit_radius`（默认 `0.5 m`）即记录命中并输出 CSV 统计摘要。

### 2. 关键参数配置

可调参数位于 `config/params.yaml`，参数生效优先级为 **launch 命令行 > `params.yaml` > `.hpp` 成员初始值**：

- `focal_length` / `image_width` / `image_height`：相机内参（默认 `1397.2`、`1920`、`1080`）。
- `N_png` / `kv` / `kz`：比例导引导航比（`params.yaml` 默认 `4.8`）。
- `los_alpha` / `los_beta`：球面 α-β 视线滤波增益（默认 `0.55` / `0.22`）。
- `speed_cmd` / `d_gain`：期望冲击速度上限（默认 `7.5 m/s`）与平滑加速步长（默认 `1.5 m/s`）。
- `ey_deadzone_px` / `k_ey` / `terminal_w_px`：软垂直视场边界保护参数。
- `standby_altitude`：待机高度（NED，默认 `-6.8`）。

### 3. 话题接口

| 类型 | 话题名称 | 消息类型 | 说明 |
| :--- | :--- | :--- | :--- |
| 订阅 | `/camera_detect_result` | `uav_common_msg/msg/RectMsg` | 上游视觉节点发布的检测框坐标与曝光时间戳 |
| 订阅 | `/px4_1/fmu/out/vehicle_odometry` | `px4_msgs/msg/VehicleOdometry` | 自身四元数姿态，用于 SLERP 时间同步 |
| 订阅 | `/px4_1/fmu/out/vehicle_local_position` | `px4_msgs/msg/VehicleLocalPosition` | 自身本地速度与高度 |
| 订阅 | `/px4_1/fmu/out/hover_thrust_estimate` | `px4_msgs/msg/HoverThrustEstimate` | 悬停推力估计收敛标志 |
| 订阅 | `/px4_1/fmu/out/vehicle_status` | `px4_msgs/msg/VehicleStatus` | PX4 Offboard 状态监测 |
| 发布 | `/px4_1/fmu/in/trajectory_setpoint` | `px4_msgs/msg/TrajectorySetpoint` | 发布起飞位置或拦截速度与偏航指令 |
| 发布 | `/vpng_data` | `uav_common_msg/msg/Data` | 算法内部变量监控（视线角、速度角、像素误差等） |

> 注：节点同时订阅 `/px4_1/fmu/out/vehicle_gps_position` 与 `/px4_2/fmu/out/vehicle_gps_position`，**仅用于离线统计与 CSV 距离评估，不参与任何导引计算**。

## 📁 目录结构

```text
uav_vision_png/
├── CMakeLists.txt
├── package.xml
├── README.md
├── config/
│   └── params.yaml                   # 导引、滤波、视场保护与统计参数
├── launch/
│   └── vision_png.launch.py          # 自动加载 params.yaml 的启动文件
├── include/uav_vision_png/
│   └── vision_png_control.hpp        # VisionPNG 节点类声明与状态机定义
└── src/
    └── vision_png_control.cpp        # 三维视觉 PNG 核心实现
```

## 🔧 运行节点

确保仿真环境与视觉检测节点已启动并发布 `/camera_detect_result`：

```bash
# 直接运行（使用 .hpp 中的默认参数）
ros2 run uav_vision_png uav_vision_png

# 或通过 launch 文件加载 config/params.yaml
ros2 launch uav_vision_png vision_png.launch.py
```
