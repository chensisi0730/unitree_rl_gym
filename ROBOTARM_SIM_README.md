# RobotArm (bmirobot) 双臂机械臂仿真环境

## 概述

本环境为 **bmirobot 双臂机械臂** 创建了简单的 Isaac Gym 仿真环境。

## 问题说明

提供的 URDF 文件 (`robotarm_description.urdf`) 使用 ROS 格式的路径引用 mesh：

```xml
<mesh filename="package://bmirobot_description/modle/stl_V5/baselink.dae"/>
```

**Isaac Gym 不支持 `package://` 协议**，因此无法直接加载此 URDF。

## 解决方案

当前实现使用 **几何体替代** mesh 进行可视化：

- 基座：长方体 (0.5 x 0.3 x 0.1 m)
- 每个关节：圆柱体 (半径 0.03 m, 长度 0.15 m)
- 颜色：橙色和黑色交替

## 文件结构

```
unitree_rl_gym/
├── resources/
│   └── robotarm_description.urdf    # 原始 URDF（ROS格式，无法直接加载）
├── run_robotarm_sim.py               # 仿真运行脚本
└── ROBOTARM_SIM_README.md            # 本说明文档
```

## 使用方法

### 运行仿真

```bash
cd /home/css/work/robot/unitree_rl_gym
python run_robotarm_sim.py
```

### 界面说明

- **3D 视图**：显示双臂机械臂
- **相机控制**：鼠标拖拽旋转，滚轮缩放
- **退出**：按 ESC 键

## 机械臂结构

### 右臂 (Right Arm)
- 基座位置：(0.22, 0, 0.1) m
- 7 个关节（圆柱体表示）
- 颜色：橙-黑-橙-黑-橙-黑-橙

### 左臂 (Left Arm)
- 基座位置：(-0.03, 0, 0.1) m
- 7 个关节（圆柱体表示）
- 颜色：橙-黑-橙-黑-橙-黑-橙

### 原始 URDF 结构
根据 `robotarm_description.urdf`：

```
world
├── odom_combined
│   └── base_link
│       ├── right_link1 (fixed to base)
│       │   └── right_link2
│       │       └── right_link3
│       │           └── right_link4
│       │               └── right_link5
│       │                   └── right_link6
│       │                       └── right_link7
│       │                           └── right_link8 (palm)
│       │                               ├── hand_1 (gripper)
│       │                               └── hand_4 (gripper)
│       └── left_link1 (fixed to base, rotated 180°)
│           └── ... (对称结构)
```

## 改进建议

### 方案 1：获取 Mesh 文件并修改 URDF

1. 找到 `bmirobot_description` 包的 mesh 文件（`.dae` 或 `.stl`）
2. 复制到 `resources/meshes/bmirobot/` 目录
3. 修改 URDF，将路径改为相对路径：
   ```xml
   <!-- 修改前 -->
   <mesh filename="package://bmirobot_description/modle/stl_V5/baselink.dae"/>
   
   <!-- 修改后 -->
   <mesh filename="meshes/bmirobot/baselink.dae"/>
   ```

### 方案 2：使用 MuJoCo

MuJoCo 可以更好地处理这种 URDF：

```bash
# 安装 MuJoCo
pip install mujoco

# 使用 MuJoCo 加载（需要修改路径）
python -c "import mujoco; model = mujoco.MjModel.from_xml_path('robotarm_description.urdf')"
```

### 方案 3：使用 ROS + Gazebo

如果需要完整的仿真（包括相机、夹爪等）：

```bash
# 在 ROS 环境中运行
roslaunch bmirobot_description display.launch
```

## 技术细节

### 当前实现

- **物理引擎**：NVIDIA PhysX (via Isaac Gym)
- **仿真频率**：60 Hz
- **重力**：-9.81 m/s² (Z轴向下)
- **地面**：静态平面，摩擦系数 1.0

### 颜色定义

| 部件 | RGBA |
|------|------|
| 基座 | (0.5, 0.5, 0.5, 1.0) 灰色 |
| 奇数关节 | (1.0, 0.42, 0.04, 1.0) 橙色 |
| 偶数关节 | (0.0, 0.0, 0.0, 1.0) 黑色 |

## 下一步

1. **获取 mesh 文件** 并更新 URDF 路径
2. **添加关节控制**（当前为静态模型）
3. **添加夹爪控制**
4. **集成相机传感器**
5. **训练抓取策略**

## 参考

- [Isaac Gym 文档](https://developer.nvidia.com/isaac-gym)
- [URDF 格式规范](http://wiki.ros.org/urdf/XML)
- [bmirobot 原始仓库](https://github.com/...)（请补充实际来源）
