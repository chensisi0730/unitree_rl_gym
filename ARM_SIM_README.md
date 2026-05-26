# 机械臂仿真环境使用说明

## 概述

本项目创建了一个简单的机械臂仿真环境，包含：
- **地板环境**：用于放置机械臂
- **XBot-Arm机械臂**：6自由度机械臂+夹爪（来自华研ROS机械臂教程）

## 文件结构

```
unitree_rl_gym/
├── simple_arm_env.py           # 主仿真环境类
├── run_xarm_sim.py             # XArm运行脚本
├── resources/robots/
│   └── xarm_description/       # XBot-Arm机械臂模型
│       ├── xarm_isaacgym.urdf  # 适配Isaac Gym的URDF
│       ├── meshes/             # STL网格文件
│       │   ├── base_link.STL
│       │   ├── arm_link1.STL ~ arm_link6.STL
│       │   ├── gipper_link1.STL
│       │   └── gipper_link2.STL
│       └── urdf/               # 原始URDF文件
└── temp_arm_repo/              # 临时下载的仓库（可删除）
```

## 使用方法

### 1. 运行XBot-Arm仿真

```bash
cd /home/css/work/robot/unitree_rl_gym
python run_xarm_sim.py
```

### 2. 运行其他机械臂

```bash
# 使用G1人形机器人测试
python simple_arm_env.py resources/robots/g1_description/g1_23dof.urdf

# 使用自定义URDF
python simple_arm_env.py /path/to/your/arm.urdf
```

## 机械臂参数

### XBot-Arm (6DOF + Gripper)

| 关节 | 名称 | 类型 | 范围 (rad) | 说明 |
|------|------|------|------------|------|
| 1 | arm_1_joint | 旋转 | -1.57 ~ 1.57 | 基座旋转 |
| 2 | arm_2_joint | 旋转 | -1.92 ~ 1.40 | 肩部 |
| 3 | arm_3_joint | 旋转 | -2.00 ~ 2.00 | 肘部 |
| 4 | arm_4_joint | 旋转 | -1.57 ~ 1.57 | 腕部1 |
| 5 | arm_5_joint | 旋转 | -2.00 ~ 2.00 | 腕部2 |
| 6 | arm_6_joint | 旋转 | -1.57 ~ 0.52 | 腕部3 |
| 7 | gripper_1_joint | 旋转 | 0 ~ 0.7 | 夹爪左 |
| 8 | gripper_2_joint | 旋转 | 0 ~ 0.7 | 夹爪右 |

### 控制参数

- **PD控制**：P=100, D=10
- **仿真频率**：60 Hz
- **物理引擎**：PhysX

## 代码说明

### SimpleArmEnv 类

主要功能：
- `__init__(urdf_path, headless)`：初始化环境
- `_create_ground()`：创建地板
- `_load_arm(urdf_path)`：加载机械臂
- `run()`：运行仿真循环
- `cleanup()`：清理资源

### 自定义机械臂

要添加新的机械臂：

1. **准备URDF文件**
   - 确保mesh路径是相对路径（如 `meshes/link.STL`）
   - 不要使用 `package://` 协议

2. **放置文件**
   ```
   resources/robots/your_arm/
   ├── your_arm.urdf
   └── meshes/
       └── *.STL
   ```

3. **创建运行脚本**
   ```python
   from simple_arm_env import SimpleArmEnv
   
   env = SimpleArmEnv("resources/robots/your_arm/your_arm.urdf")
   env.run()
   ```

## 常见问题

### 1. Mesh加载失败

**问题**：`Failed to load mesh`

**解决**：检查URDF中的mesh路径是否为相对路径
```xml
<!-- 正确 -->
<mesh filename="meshes/base_link.STL"/>

<!-- 错误（ROS格式，Isaac Gym不支持） -->
<mesh filename="package://xarm_description/meshes/base_link.STL"/>
```

### 2. 机械臂倒下

**问题**：机械臂加载后倒下或抖动

**解决**：
- 检查URDF中的质量参数是否合理
- 增加关节阻尼（damping）
- 确保基座固定（`fix_base_link=True`）

### 3. 控制不稳定

**问题**：关节控制震荡

**解决**：调整PD参数
```python
dof_props['stiffness'][i] = 100.0  # 减小P增益
dof_props['damping'][i] = 10.0     # 增加D增益
```

## 扩展功能

### 添加相机

```python
# 在 _load_arm 后添加
camera_props = gymapi.CameraProperties()
camera_props.width = 1920
camera_props.height = 1080
camera_handle = self.gym.create_camera_sensor(self.env, camera_props)
```

### 添加物体

```python
# 创建箱子
box_opts = gymapi.AssetOptions()
box_asset = self.gym.create_box(self.sim, 0.1, 0.1, 0.1, box_opts)
box_pose = gymapi.Transform(p=gymapi.Vec3(0.5, 0, 0.05))
box_actor = self.gym.create_actor(self.env, box_asset, box_pose, "box", 0, 0)
```

### 键盘控制

```python
# 在 run() 中添加
if self.gym.query_viewer_action_pressed(self.viewer, "RESET"):
    self.gym.set_actor_dof_position_targets(
        self.env, self.arm_actor, self.default_dof_pos
    )
```

## 参考资源

- **XBot-Arm来源**：[ROS机械臂开发与实践](https://gitee.com/xiao_yun_wang/ros_arm_tutorials)
- **Isaac Gym文档**：NVIDIA Isaac Gym Preview 4
- **URDF教程**：http://wiki.ros.org/urdf/Tutorials

## 下一步

1. **添加逆运动学（IK）控制**
2. **集成夹爪抓取功能**
3. **添加相机和视觉处理**
4. **训练强化学习策略**
