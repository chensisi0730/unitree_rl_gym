# BMI Robot 双臂机械臂 Isaac Gym 仿真环境

## 概述

本项目为 **BMI Robot 双臂机械臂** 创建了完整的 Isaac Gym 仿真环境，使用真实的 STL mesh 文件。

## 文件结构

```
unitree_rl_gym/
├── resources/robots/URDF_model/
│   └── bmirobot_description/
│       ├── modle/
│       │   └── stl_V5/              # STL mesh 文件
│       │       ├── baselink.STL
│       │       ├── link1.STL ~ link7.STL
│       │       ├── hand-1.STL, hand-2.STL
│       │       └── *.dae (Collada格式，可选)
│       └── urdf/
│           ├── robotarm_description.urdf    # 原始 ROS URDF
│           └── bmirobot_isaacgym.urdf       # 适配 Isaac Gym 的 URDF
├── run_bmirobot_sim.py              # 主仿真脚本
├── run_robotarm_sim.py              # 基础版（几何体替代）
├── run_robotarm_sim_advanced.py     # 高级版（解析URDF）
├── ROBOTARM_SIM_README.md           # 原始说明文档
└── BMIROBOT_SIM_README.md           # 本说明文档
```

## 机械臂规格

### BMI Robot 双臂机械臂

| 属性 | 规格 |
|------|------|
| **类型** | 双臂协作机械臂 |
| **单臂自由度** | 7 DOF (关节) + 2 DOF (夹爪) |
| **总自由度** | 18 DOF |
| **关节类型** | 旋转关节 (revolute) |
| **控制模式** | 位置控制 (PD) |

### 关节配置

**右臂 (Right Arm)**:
- `right_joint1`: 肩部旋转 (X轴) [-90°, 180°]
- `right_joint2`: 肩部摆动 (Y轴) [-180°, 10°]
- `right_joint3`: 上臂旋转 (X轴) [-90°, 90°]
- `right_joint4`: 肘部摆动 (Y轴) [-50°, 120°]
- `right_joint5`: 前臂旋转 (X轴) [-180°, 100°]
- `right_joint6`: 腕部摆动 (Y轴) [-70°, 90°]
- `right_joint7`: 腕部旋转 (Z轴) [-90°, 90°]
- `right_hand_joint1/2`: 夹爪 [-90°, 90°]

**左臂 (Left Arm)**: 与右臂对称

## 使用方法

### 1. 运行完整仿真（推荐）

```bash
cd /home/css/work/robot/unitree_rl_gym
python run_bmirobot_sim.py
```

这将加载真实的 STL mesh 文件，显示完整的双臂机械臂。

### 2. 运行简化版仿真

如果 mesh 文件有问题，可以使用几何体替代版本：

```bash
python run_robotarm_sim.py
```

### 3. 运行高级版仿真

解析 URDF 结构并创建可视化：

```bash
python run_robotarm_sim_advanced.py
```

## URDF 修改说明

原始 URDF (`robotarm_description.urdf`) 使用 ROS 格式：
```xml
<mesh filename="package://bmirobot_description/modle/stl_V5/baselink.dae"/>
```

修改为 Isaac Gym 格式 (`bmirobot_isaacgym.urdf`)：
```xml
<mesh filename="../modle/stl_V5/baselink.STL"/>
```

主要修改：
1. 路径从 `package://` 改为相对路径 `../modle/stl_V5/`
2. 文件格式从 `.dae` 改为 `.STL` (Isaac Gym 对 STL 支持更好)
3. 移除了 ROS-specific 元素 (gazebo 插件, transmissions)
4. 优化了惯性参数

## 控制参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `stiffness` | 400.0 | PD 控制器 Kp |
| `damping` | 40.0 | PD 控制器 Kd |
| `effort` | 1000.0 | 最大关节力矩 (Nm) |
| `velocity` | 3.0 | 最大关节速度 (rad/s) |

## 仿真演示

运行后会看到：

1. **双臂机械臂**: 左右两臂对称放置
2. **正弦运动**: 关节自动进行正弦波运动演示
3. **夹爪开合**: 夹爪周期性地打开和关闭
4. **物理仿真**: 真实的重力、碰撞和动力学

## 键盘控制

| 按键 | 功能 |
|------|------|
| `ESC` | 退出仿真 |
| `R` | 重置视图 |

## 扩展功能

### 添加键盘控制

在 `run()` 方法中添加：

```python
# 检测按键
if self.gym.query_viewer_action_pressed(self.viewer, "W"):
    target_pos[:, 0] += 0.1  # 增加 right_joint1 目标位置
```

### 添加逆运动学 (IK)

```python
import pytorch_kinematics as pk

# 创建运动学链
chain = pk.build_serial_chain_from_urdf(open(urdf_path).read(), "rightgrasping_frame")

# 计算 IK
target_pos = chain.inverse_kinematics(end_effector_target)
```

### 添加相机传感器

在 URDF 中已定义相机，可以在代码中添加：

```python
# 获取相机传感器句柄
camera_handle = self.gym.find_camera_sensor(env, "camera1")

# 获取相机图像
self.gym.render_all_camera_sensors(self.sim)
image = self.gym.get_camera_image(self.sim, env, camera_handle, gymapi.IMAGE_COLOR)
```

## 训练 RL 策略

要在这个环境中训练强化学习策略：

1. **定义任务**: 继承 `BaseTask` 类
2. **定义奖励**: 到达目标、避免碰撞等
3. **定义观察**: 关节位置、速度、目标位置等
4. **使用 rsl_rl**: 与 G1/Go2 训练流程相同

示例：
```python
from legged_gym.envs.base.base_task import BaseTask

class BMIRobotTask(BaseTask):
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        # 初始化机械臂...
    
    def step(self, actions):
        # 执行动作...
        return obs, rewards, dones, infos
```

## 常见问题

### Q: 无法加载 mesh 文件？
A: 确保 STL 文件路径正确，使用相对路径 `../modle/stl_V5/`

### Q: 机械臂抖动或不稳定？
A: 调整 PD 参数：
- 增加 `stiffness` 提高跟踪精度
- 增加 `damping` 减少振荡

### Q: 仿真速度太慢？
A: 
- 使用 `--headless` 无头模式
- 减少 `num_envs`
- 降低 `sim_params.dt`

## 参考

- [Isaac Gym 文档](https://developer.nvidia.com/isaac-gym)
- [BMI Robot 官方文档](https://...)
- [URDF 教程](http://wiki.ros.org/urdf/Tutorials)

## 更新日志

- **2025-01-XX**: 创建 BMI Robot 仿真环境
- 添加完整的 URDF 适配
- 支持真实的 STL mesh 文件
- 添加双臂正弦运动演示
