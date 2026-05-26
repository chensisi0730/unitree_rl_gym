# Elfin5 6-DOF 机械臂 Isaac Gym 仿真环境

## 概述

本项目为 **Elfin5 6-DOF 机械臂** 创建了完整的 Isaac Gym 仿真环境，使用真实的 STL mesh 文件。

## 机械臂规格

| 属性 | 规格 |
|------|------|
| **型号** | Elfin5 (EtherCAT 版本) |
| **自由度** | 6 DOF |
| **关节类型** | 旋转关节 (revolute) |
| **最大负载** | 5 kg |
| **重复定位精度** | ±0.05 mm |
| **工作半径** | 800 mm |

### 关节配置

| 关节 | 名称 | 范围 (rad) | 最大力矩 (Nm) | 最大速度 (rad/s) |
|------|------|-----------|--------------|-----------------|
| 1 | elfin_joint1 | [-3.14, 3.14] | 420 | 1.57 |
| 2 | elfin_joint2 | [-2.35, 2.35] | 420 | 1.57 |
| 3 | elfin_joint3 | [-2.61, 2.61] | 200 | 1.57 |
| 4 | elfin_joint4 | [-3.14, 3.14] | 200 | 1.57 |
| 5 | elfin_joint5 | [-2.56, 2.56] | 69 | 1.57 |
| 6 | elfin_joint6 | [-3.14, 3.14] | 69 | 1.57 |

## 文件结构

```
unitree_rl_gym/
├── elfin_model-main/
│   ├── model/
│   │   └── ethercat/
│   │       └── elfin5/
│   │           ├── elfin_base.STL
│   │           ├── elfin_link1.STL ~ elfin_link6.STL
│   │           └── elfin_end_link.STL
│   └── urdf/
│       ├── ROS1/
│       │   └── ethercat/
│       │       └── elfin5.urdf.xacro    # 原始 xacro 文件
│       └── elfin5_isaacgym.urdf         # Isaac Gym 适配版本
├── run_elfin5_sim.py                     # 主仿真脚本
└── ELFIN5_SIM_README.md                  # 本说明文档
```

## 使用方法

### 1. 环境要求

- **Python**: 3.8
- **Isaac Gym**: Preview 4
- **PyTorch**: 2.3.1+
- **CUDA**: 可选（CPU 模式也支持）

### 2. 激活环境

```bash
source /home/css/miniconda3/etc/profile.d/conda.sh
conda activate unitree-rl-PY38
```

### 3. 运行仿真

```bash
cd /home/css/work/robot/unitree_rl_gym
python run_elfin5_sim.py
```

### 4. 运行参数

```python
# 有头模式（显示 GUI）
env = Elfin5Env(urdf_path, headless=False, num_envs=1)

# 无头模式（训练用）
env = Elfin5Env(urdf_path, headless=True, num_envs=4096)
```

## URDF 修改说明

### 原始文件

原始 `elfin5.urdf.xacro` 使用 ROS 格式：
```xml
<mesh filename="package://elfin_description/meshes/elfin5/elfin_base.STL" />
```

### 适配修改

1. **移除 xacro 宏定义**
   - 将 xacro 文件展开为标准 URDF

2. **修改 mesh 路径**
   ```xml
   <!-- 修改前 -->
   <mesh filename="package://elfin_description/meshes/elfin5/elfin_base.STL" />
   
   <!-- 修改后 -->
   <mesh filename="../model/ethercat/elfin5/elfin_base.STL" />
   ```

3. **移除 ROS-specific 元素**
   - 移除 `<gazebo>` 标签
   - 移除 `<transmission>` 标签
   - 移除 `<plugin>` 标签

4. **优化惯性参数**
   - 使用更精确的惯性矩阵

## 控制参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `stiffness` (Kp) | 400.0 | 位置控制比例增益 |
| `damping` (Kd) | 40.0 | 位置控制微分增益 |
| `effort` | 420.0 | 最大关节力矩 (Nm) |
| `velocity` | 3.0 | 最大关节速度 (rad/s) |
| `dt` | 1/60 | 仿真步长 (s) |
| `substeps` | 2 | 物理仿真子步数 |

## 仿真演示

运行后会看到：

1. **6-DOF 机械臂**: Elfin5 完整模型
2. **正弦运动**: 各关节进行正弦波运动演示
3. **物理仿真**: 真实的重力、碰撞和动力学
4. **PD 控制**: 平滑的位置跟踪

## 代码示例

### 基本使用

```python
from run_elfin5_sim import Elfin5Env

# 创建环境
env = Elfin5Env(urdf_path, headless=False)

# 重置到默认位置
env.reset()

# 运行仿真
env.run()
```

### 自定义关节位置

```python
import torch

# 设置目标位置 (6个关节)
target_pos = torch.zeros(1, 6)
target_pos[0, 0] = 0.5   # joint1
target_pos[0, 1] = -0.3  # joint2
target_pos[0, 2] = 1.0   # joint3
target_pos[0, 3] = 0.0   # joint4
target_pos[0, 4] = 0.5   # joint5
target_pos[0, 5] = 0.0   # joint6

# 执行一步
env.step(target_pos)
```

### 逆运动学 (IK)

```python
import pytorch_kinematics as pk

# 创建运动学链
chain = pk.build_serial_chain_from_urdf(
    open("elfin5_isaacgym.urdf").read(),
    "elfin_end_link"
)

# 目标位姿
target_pos = torch.tensor([0.5, 0.0, 0.5])
target_rot = torch.eye(3)

# 计算 IK
joint_angles = chain.inverse_kinematics(
    target_pos,
    target_rot,
    initial_position=env.dof_pos[0]
)
```

## 训练 RL 策略

要在这个环境中训练强化学习策略：

### 1. 定义任务类

```python
from legged_gym.envs.base.base_task import BaseTask

class Elfin5Task(BaseTask):
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        
        # 加载 Elfin5
        self.env = Elfin5Env(cfg.asset.file, headless)
        
    def step(self, actions):
        # 执行动作
        self.env.step(actions)
        
        # 计算奖励
        rewards = self.compute_rewards()
        
        # 检查是否完成
        dones = self.check_dones()
        
        # 获取观察
        obs = self.get_observations()
        
        return obs, rewards, dones, {}
    
    def compute_rewards(self):
        # 到达目标奖励
        # 平滑运动奖励
        # 避免奇异点奖励
        pass
    
    def get_observations(self):
        # 关节位置
        # 关节速度
        # 目标位置
        pass
```

### 2. 配置文件

```python
class Elfin5Cfg(BaseConfig):
    class env:
        num_envs = 4096
        num_actions = 6
        
    class asset:
        file = "{LEGGED_GYM_ROOT_DIR}/elfin_model-main/urdf/elfin5_isaacgym.urdf"
        name = "elfin5"
        
    class rewards:
        class scales:
            tracking = 1.0
            smoothness = 0.1
            energy = 0.01
```

### 3. 训练命令

```bash
python legged_gym/scripts/train.py --task=elfin5 --headless
```

## 常见问题

### Q: 无法加载 mesh 文件？

A: 确保 STL 文件路径正确。Isaac Gym 使用 URDF 所在目录作为根目录解析相对路径。

### Q: 机械臂抖动或不稳定？

A: 调整 PD 参数：
- 增加 `stiffness` 提高跟踪精度
- 增加 `damping` 减少振荡
- 降低 `dt` 提高仿真精度

### Q: 仿真速度太慢？

A:
- 使用 `--headless` 无头模式
- 减少 `num_envs`
- 使用 GPU 加速（需要 CUDA）

### Q: 关节运动不连续？

A:
- 检查关节限制是否正确设置
- 确保目标位置在关节限制范围内
- 增加平滑度奖励

## 参考

- [Elfin 机械臂官网](http://www.elite-robots.com/)
- [Isaac Gym 文档](https://developer.nvidia.com/isaac-gym)
- [URDF 教程](http://wiki.ros.org/urdf/Tutorials)
- [PyTorch Kinematics](https://github.com/UM-ARM-Lab/pytorch_kinematics)

## 更新日志

- **2025-01-XX**: 创建 Elfin5 仿真环境
  - 适配 xacro 到标准 URDF
  - 修改 mesh 路径为相对路径
  - 实现 PD 位置控制
  - 添加正弦运动演示
