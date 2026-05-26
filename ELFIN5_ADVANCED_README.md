# Elfin5 6-DOF 机械臂 + 夹爪 高级仿真环境

## 概述

本项目为 **Elfin5 6-DOF 机械臂** 创建了完整的 Isaac Gym 高级仿真环境，包含：
1. **两指平行夹爪** - 支持打开/闭合控制
2. **逆运动学 (IK)** - Jacobian 迭代数值解法
3. **轨迹规划** - 关节空间/笛卡尔空间插值
4. **RL 训练接口** - 兼容 rsl_rl 框架
5. **抓取演示** - Pick-and-place 任务

## 机械臂 + 夹爪规格

| 属性 | 规格 |
|------|------|
| **型号** | Elfin5 (EtherCAT) |
| **机械臂自由度** | 6 DOF |
| **夹爪自由度** | 2 DOF (平行夹爪) |
| **总自由度** | 8 |
| **最大负载** | 5 kg |
| **工作半径** | 800 mm |

### 夹爪规格

| 属性 | 值 |
|------|-----|
| **类型** | 平行两指夹爪 |
| **开合范围** | 0 ~ 0.04 m |
| **控制方式** | 位置控制 (Prismatic) |
| **最大夹持力** | 50 N |

## 文件结构

```
unitree_rl_gym/
├── elfin_model-main/
│   ├── model/
│   │   └── ethercat/
│   │       └── elfin5/
│   │           ├── elfin_base.STL ~ elfin_link6.STL
│   │           └── elfin_end_link.STL
│   └── urdf/
│       ├── elfin5_isaacgym.urdf          # 基础版 (无夹爪)
│       └── elfin5_with_gripper.urdf      # 高级版 (带夹爪)
├── run_elfin5_sim.py                      # 基础仿真脚本
├── run_elfin5_advanced.py                 # 高级仿真脚本
├── legged_gym/envs/elfin5/
│   ├── elfin5_config.py                   # RL 训练配置
│   └── elfin5_task.py                     # RL 任务定义
└── ELFIN5_ADVANCED_README.md              # 本说明文档
```

## 使用方法

### 1. 环境要求

- **Python**: 3.8
- **Isaac Gym**: Preview 4
- **PyTorch**: 2.3.1+

### 2. 激活环境

```bash
source /home/css/miniconda3/etc/profile.d/conda.sh
conda activate unitree-rl-PY38
```

### 3. 运行高级仿真

```bash
cd /home/css/work/robot/unitree_rl_gym
python run_elfin5_advanced.py
```

### 4. 运行基础仿真

```bash
python run_elfin5_sim.py
```

## 功能详解

### 1. 夹爪控制

```python
from run_elfin5_advanced import Elfin5AdvancedEnv

env = Elfin5AdvancedEnv(headless=False)

# 打开夹爪
env.gripper.open()

# 闭合夹爪
env.gripper.close()

# 设置夹爪位置 (0.0 ~ 0.04)
env.gripper.set_position(0.02)
```

### 2. 逆运动学 (IK)

```python
# 创建运动学求解器
kin = Elfin5Kinematics()

# 正运动学
q = np.array([0.0, -0.5, 1.0, 0.0, 0.5, 0.0])
T = kin.forward_kinematics(q)
print(f"末端位置: {T[:3, 3]}")

# 逆运动学
target_pos = np.array([0.5, 0.0, 0.5])
q_ik, success = kin.inverse_kinematics(target_pos, q_init=q)
if success:
    print(f"IK 解: {q_ik}")
```

### 3. 轨迹规划

```python
# 关节空间轨迹
planner = TrajectoryPlanner(TrajectoryConfig(duration=2.0))
traj = planner.plan_joint_space(q_start, q_end)

# 笛卡尔空间直线轨迹
traj = planner.plan_linear_cartesian(p_start, p_end, kin, q_init)

# 圆弧轨迹
traj = planner.plan_circular(center, radius, axis, start_angle, end_angle, kin, q_init)
```

### 4. 抓取放置 (Pick-and-Place)

```python
# 抓取位置
pick_pos = np.array([0.4, 0.0, 0.2])

# 放置位置
place_pos = np.array([0.4, 0.3, 0.2])

# 执行抓取放置
env.pick_and_place(pick_pos, place_pos)
```

### 5. 移动到指定位置

```python
# 关节空间
env.move_to_joint_position(np.array([0.5, -0.3, 1.0, 0.0, 0.5, 0.0]))

# 笛卡尔空间
env.move_to_cartesian(np.array([0.5, 0.0, 0.5]))
```

## RL 训练

### 训练命令

```bash
python legged_gym/scripts/train.py --task=elfin5 --headless
```

### 配置文件

[legged_gym/envs/elfin5/elfin5_config.py](file:///home/css/work/robot/unitree_rl_gym/legged_gym/envs/elfin5/elfin5_config.py)

```python
class Elfin5Cfg:
    class env:
        num_envs = 4096
        num_observations = 15   # 6(joint_pos) + 6(joint_vel) + 3(ee_pos)
        num_actions = 8         # 6(arm) + 2(gripper)
    
    class rewards:
        tracking_pos = 1.0      # 位置跟踪奖励
        tracking_rot = 0.5      # 姿态跟踪奖励
        action_rate = -0.01     # 动作平滑奖励
        joint_limits = -1.0     # 关节限制惩罚
        gripper = 0.1           # 夹爪奖励
        alive = 0.1             # 存活奖励
```

### 任务定义

[legged_gym/envs/elfin5/elfin5_task.py](file:///home/css/work/robot/unitree_rl_gym/legged_gym/envs/elfin5/elfin5_task.py)

- 目标: 控制机械臂末端到达随机目标位置
- 观察空间: 关节位置(6) + 关节速度(6) + 末端位置(3)
- 动作空间: 关节目标位置(6) + 夹爪开合(2)

## URDF 夹爪定义

夹爪使用几何体定义（无需额外 mesh）：

```xml
<!-- 夹爪基座 -->
<link name="gripper_base">
  <visual>
    <geometry>
      <cylinder radius="0.04" length="0.06"/>
    </geometry>
    <material name="orange"/>
  </visual>
</link>

<!-- 左手指 -->
<link name="gripper_left_finger">
  <visual>
    <geometry>
      <box size="0.02 0.015 0.08"/>
    </geometry>
    <material name="black"/>
  </visual>
</link>

<joint name="gripper_left_joint" type="prismatic">
  <axis xyz="0 1 0"/>
  <limit lower="0.0" upper="0.04" effort="50" velocity="0.1"/>
</joint>

<!-- 右手指 (对称) -->
<link name="gripper_right_finger">
  ...
</link>

<joint name="gripper_right_joint" type="prismatic">
  <axis xyz="0 -1 0"/>
  <limit lower="0.0" upper="0.04" effort="50" velocity="0.1"/>
</joint>
```

## 控制参数

| 参数 | 机械臂 | 夹爪 | 说明 |
|------|--------|------|------|
| `stiffness` (Kp) | 400.0 | 200.0 | 位置控制比例增益 |
| `damping` (Kd) | 40.0 | 20.0 | 位置控制微分增益 |
| `effort` | 420.0 | 50.0 | 最大关节力矩 (Nm) |
| `velocity` | 3.0 | 0.5 | 最大关节速度 (rad/s) |

## 常见问题

### Q: 夹爪无法显示？

A: 检查 URDF 文件路径是否正确：
```bash
ls elfin_model-main/urdf/elfin5_with_gripper.urdf
```

### Q: 夹爪运动不连续？

A: 调整夹爪 PD 参数：
- 降低 `stiffness` 减少振荡
- 增加 `damping` 提高稳定性

### Q: IK 求解失败？

A:
- 检查目标位置是否在可达空间内
- 调整初始猜测 `q_init`
- 增加最大迭代次数

### Q: 轨迹规划不光滑？

A:
- 增加轨迹持续时间
- 使用更高阶的多项式插值
- 限制最大速度和加速度

## 扩展功能

### 添加力传感器

```python
# 在 URDF 中添加力/力矩传感器
<gazebo reference="tcp">
  <sensor name="force_sensor" type="force_torque">
    <update_rate>100</update_rate>
  </sensor>
</gazebo>
```

### 添加相机

```python
# 在仿真中添加相机
camera_props = gymapi.CameraProperties()
camera_props.width = 640
camera_props.height = 480
camera_handle = self.gym.create_camera_sensor(env, camera_props)
```

### 添加物体

```python
# 创建抓取物体
box_opts = gymapi.AssetOptions()
box_asset = self.gym.create_box(self.sim, 0.05, 0.05, 0.05, box_opts)
box_handle = self.gym.create_actor(env, box_asset, pose, "box", i, 1)
```

## 参考

- [Elfin 机械臂官网](http://www.elite-robots.com/)
- [Isaac Gym 文档](https://developer.nvidia.com/isaac-gym)
- [URDF 教程](http://wiki.ros.org/urdf/Tutorials)

## 更新日志

- **2025-01-XX**: 创建高级仿真环境
  - 添加两指平行夹爪
  - 实现逆运动学 (Jacobian 迭代)
  - 实现轨迹规划器
  - 添加抓取放置功能
  - 集成 RL 训练接口
