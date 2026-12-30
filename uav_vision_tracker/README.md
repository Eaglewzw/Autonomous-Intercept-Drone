# uav_vision_tracker

基于 **MAVNet** 的端到端小目标无人机检测与跟踪 ROS 2 功能包，推荐用于直接替代旧版 `uav_vision_dectect`。

<div align="center">
  <img src="assets/MAVNet.png" alt="MAVNet 端到端小目标无人机检测与跟踪架构" width="90%">
</div>

## 模型架构

MAVNet 是面向 `1920×1080` 点目标无人机的单模型端到端检测跟踪网络，参数量 **1.99M**，`mavnet.onnx` 体积 **10.6 MB**，无需首帧标注或手工点选，单次前向即可完成全图发现、局部精修与跨帧记忆更新：

* **5 通道时序输入**：将当前帧 BGR 与两帧历史灰度在 GPU 端通过 NPP 拼接归一化，为微弱小目标提供直接的帧间运动线索。
* **全图检测与候选分支**：P1–P5 卷积主干结合 P5 4 头 Transformer 自注意力与 P2 `480×270` 多尺度检测头，逐帧搜索并输出精排候选。
* **局部精修与独立找回**：`128×128` 局部跟踪器最高 2.5 倍放大精修边界框，并与全图 24 候选融合；独立的 Top-128 候选记忆支持误跟纠正与出画重入找回。
* **全 GPU 跨帧状态**：12 组跨帧记忆通过 ONNX Runtime CUDA Graph 与 I/O Binding 常驻显存，每帧原地推进。

## 基准性能

| 方案 | 架构 | AP50 / SR50 | 中心误差 | 1080p 推理速度 |
| :--- | :--- | :---: | :---: | :---: |
| 旧版 `uav_vision_dectect` | YOLOv5 + LightTrack 级联 | — | — | 多模型串行 |
| **新版 `uav_vision_tracker`** | **MAVNet 单模型端到端** | **93.89% / 94.79%** | **0.78 px** | **~14.6 ms · 66+ FPS** |

> 以上精度来自 9 段留出测试录像，速度测于 RTX 5070 Ti 单路 1080p。话题接口与 `uav_vision_dectect` 完全一致：订阅 `/camera/image`，发布 `/camera_detect_result` 并透传相机曝光时间戳，未检测到目标时输出 `-1`，下游 `uav_vision_png` 与 `uav_rl_guidance` 可直接无缝替换。

## 编译与运行

环境依赖：ROS 2 Humble、`cv_bridge`、OpenCV 4、ONNX Runtime GPU SDK 1.26 及以上、CUDA Toolkit 含 NPP 与 cuDNN。

```bash
cd /home/verser/ros2_ws
colcon build --packages-select uav_vision_tracker --symlink-install
source install/setup.bash

# 直接运行，默认开启可缩放预览窗口；按 R 重置记忆，按 Q 或 Esc 退出
ros2 run uav_vision_tracker uav_vision_tracker

# 通过 launch 文件加载 config/params.yaml
ros2 launch uav_vision_tracker vision_tracker.launch.py

# 无头模式，关闭预览窗口
ros2 run uav_vision_tracker uav_vision_tracker --ros-args -p show_window:=false
```
