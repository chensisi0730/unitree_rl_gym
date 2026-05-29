# Elfin5 6-DOF 机械臂 + 夹爪 完整仿真与训练环境

## 概述

本项目为 **Elfin5 6-DOF 机械臂** 创建了完整的 Isaac Gym 仿真和 RL 训练环境，包含：
1. **两指平行夹爪** - 支持打开/闭合控制
2. **可抓取物体** - 每个训练环境自动生成红色方块
3. **逆运动学 (IK)** - Jacobian 迭代数值解法
4. **轨迹规划** - 关节空间/笛卡尔空间插值
5. **相机传感器** - RGB/深度/分割图像采集
6. **力/力矩传感器** - 六维力/力矩检测
7. **域随机化** - 物体位置/摩擦/质量/光照
8. **装配任务** - 8步装配流程
9. **RL 训练接口** - 兼容 rsl_rl PPO 框架，已注册到任务注册表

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
│   ├── model/ethercat/elfin5/
│   │   └── elfin_base.STL ~ elfin_end_link.STL
│   └── urdf/
│       ├── elfin5_isaacgym.urdf          # 基础版 (无夹爪)
│       └── elfin5_with_gripper.urdf      # 完整版 (带夹爪 + TCP)
├── run_elfin5_sim.py                      # 基础仿真脚本
├── run_elfin5_complete.py                 # 完整仿真脚本 (10大功能)
├── legged_gym/envs/elfin5/
│   ├── elfin5_config.py                   # RL 训练配置 (继承 LeggedRobotCfg)
│   └── elfin5_task.py                     # RL 任务定义 (继承 LeggedRobot)
├── legged_gym/envs/__init__.py            # 任务注册 (已注册 elfin5)
└── ELFIN5_ADVANCED_README.md              # 本说明文档
```

## 快速开始

### 1. 环境要求

- **Python**: 3.8
- **Conda 环境**: `unitree-rl-PY38`
- **Isaac Gym**: Preview 4
- **PyTorch**: 2.3.1+
- **GPU**: NVIDIA A5000 (推荐)

### 2. 激活环境

```bash
source /home/css/miniconda3/etc/profile.d/conda.sh
conda activate unitree-rl-PY38
cd /home/css/work/robot/unitree_rl_gym
```

### 3. RL 训练 (GPU 必须)

```bash
# 训练 Elfin5 抓取任务 (4096 并行环境)
python legged_gym/scripts/train.py --task=elfin5 --headless

# 自定义环境数
python legged_gym/scripts/train.py --task=elfin5 --headless --num_envs=1024

# 恢复训练
python legged_gym/scripts/train.py --task=elfin5 --headless --resume
```

### 4. 可视化训练结果

```bash
python legged_gym/scripts/play.py --task=elfin5
```

### 5. 运行完整仿真演示

```bash
python run_elfin5_complete.py
```

## RL 训练详解

### 观察空间 (25 维)

| 维度 | 内容 | 说明 |
|------|------|------|
| 0-2 | `base_ang_vel` | 基座角速度 (本地坐标系) |
| 3-5 | `projected_gravity` | 投影重力方向 |
| 6-8 | `target_ee_pos` | 目标末端位置 (tx, ty, tz) |
| 9-16 | `dof_pos` | 关节位置偏差 (6臂 + 2夹爪) |
| 17-24 | `dof_vel` | 关节速度 (6臂 + 2夹爪) |

### 特权观察空间 (28 维)

| 维度 | 内容 | 说明 |
|------|------|------|
| 0-2 | `base_lin_vel` | 基座线速度 (仅 Critic 可见) |
| 3-27 | 同观察空间 | — |

### 动作空间 (8 维)

| 维度 | 内容 | 范围 | 说明 |
|------|------|------|------|
| 0-5 | `elfin_joint1~6` | [-1, 1] | 机械臂关节目标偏移 |
| 6-7 | `gripper_left/right` | [-1, 1] | 夹爪开合控制 |

### 奖励函数

| 奖励项 | 缩放 | 说明 |
|--------|------|------|
| `tracking_ee_pos` | 2.0 | 末端执行器跟踪目标位置 (高斯奖励) |
| `gripper_reward` | 0.5 | 夹爪接近物体 + 闭合奖励 |
| `alive` | 0.1 | 存活奖励 |
| `torques` | -1e-2 | 力矩惩罚 (能量效率) |
| `dof_vel` | -1e-3 | 关节速度惩罚 (平滑运动) |
| `dof_acc` | -2.5e-7 | 关节加速度惩罚 (平滑运动) |
| `dof_pos_limits` | -10.0 | 关节位置限制惩罚 |
| `action_rate` | -0.01 | 动作变化率惩罚 |

### 训练环境中的物体

每个并行环境自动生成一个 **红色方块** (0.04m × 0.04m × 0.04m)：
- 位置：机械臂前方 0.3~0.6m，随机偏移
- 摩擦系数：1.0
- 密度：500 kg/m³
- 每次环境重置时随机化位置

### 网络结构

```
Actor MLP:  25 → 256 → 256 → 128 → 8  (ELU 激活)
Critic MLP: 28 → 256 → 256 → 128 → 1  (ELU 激活)
```

### PD 控制参数

| 参数 | 机械臂 | 夹爪 |
|------|--------|------|
| `stiffness` (Kp) | 400.0 | 200.0 |
| `damping` (Kd) | 40.0 | 20.0 |
| `action_scale` | 0.5 | 0.5 |
| `decimation` | 4 | 4 |

### 域随机化

| 参数 | 范围 | 说明 |
|------|------|------|
| 摩擦系数 | [0.5, 1.5] | 刚体形状属性 |
| 基座质量 | [-0.2, +0.2] kg | 刚体质量属性 |

## 完整仿真功能 (run_elfin5_complete.py)

### 10 大功能模块

| # | 功能 | 类 | 说明 |
|---|------|-----|------|
| 1 | 夹爪控制 | `GripperController` | 打开/闭合/位置控制/力控 |
| 2 | 逆运动学 | `Elfin5Kinematics` | DH 参数 + Jacobian 迭代 |
| 3 | 轨迹规划 | `TrajectoryPlanner` | 关节空间/笛卡尔直线/圆弧/5次多项式 |
| 4 | 可抓取物体 | `SceneObject` | box/sphere/cylinder，支持自定义质量/摩擦/颜色 |
| 5 | 相机传感器 | `CameraSensor` | RGB/深度/分割，点云生成 |
| 6 | 力/力矩传感器 | `ForceSensor` | 六维力/力矩，接触检测，噪声模拟 |
| 7 | 碰撞检测 | `get_contact_forces()` | 接触力监控 |
| 8 | 域随机化 | `DomainRandomizer` | 物体位置/摩擦/质量/光照 |
| 9 | 装配任务 | `AssemblyTask` | 8步装配：接近→抓取→抬起→搬运→对齐→插入→松开→退出 |
| 10 | RL 训练接口 | `elfin5_config.py` / `elfin5_task.py` | 兼容 rsl_rl PPO 框架 |

### 使用示例

```python
from run_elfin5_complete import Elfin5CompleteEnv

env = Elfin5CompleteEnv(headless=False)

# 抓取放置
env.pick_and_place(pick_pos, place_pos)

# 装配任务
env.run_assembly_task()

# 相机采集
images = env.capture_camera()

# 域随机化
env.domain_randomizer.randomize_object(obj)
env.domain_randomizer.randomize_lighting(env.gym, env.sim)
```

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
<joint name="gripper_right_joint" type="prismatic">
  <axis xyz="0 -1 0"/>
  <limit lower="0.0" upper="0.04" effort="50" velocity="0.1"/>
</joint>

<!-- TCP (工具中心点) -->
<link name="tcp"/>
<joint name="tcp_joint" type="fixed">
  <origin xyz="0 0 0.08" rpy="0 0 0"/>
  <parent link="gripper_base"/>
  <child link="tcp"/>
</joint>
```

## 关键实现细节

### 多 Actor 环境处理

由于每个环境包含 **机器人 + 物体** 两个 Actor，`root_states` 张量包含所有 Actor 的状态。`Elfin5Robot` 通过 `robot_actor_indices` 正确提取机器人专属状态：

```python
# 获取机器人的 actor index
self.robot_actor_indices[i] = self.gym.get_actor_index(
    self.envs[i], self.actor_handles[i], gymapi.DOMAIN_SIM
)

# 从 root_states 中提取机器人状态
self.robot_root_states = self.root_states.view(-1, 13)[self.robot_actor_indices]
self.base_quat = self.robot_root_states[:, 3:7]
```

### 末端执行器状态获取

通过 `rigid_body_state_tensor` 获取 TCP 位置：

```python
rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
self.rigid_body_states_view = self.rigid_body_states.view(self.num_envs, -1, 13)
ee_states = self.rigid_body_states_view[:, self.ee_body_idx, :]
self.ee_pos = ee_states[:, :3].clone()
```

### 物体位置随机化

每次环境重置时，物体位置在原始位置附近随机偏移：

```python
def _reset_objects(self, env_ids):
    for i in env_ids:
        ox += np.random.uniform(-0.05, 0.05)
        oy += np.random.uniform(-0.1, 0.1)
```

## 常见问题

### Q: 训练时 `Task with name: elfin5 was not registered`？

A: 确保在 `legged_gym/envs/__init__.py` 中已注册：
```python
task_registry.register("elfin5", Elfin5Robot, Elfin5Cfg(), Elfin5CfgPPO())
```

### Q: 夹爪无法显示？

A: 检查 URDF 文件路径是否正确：
```bash
ls elfin_model-main/urdf/elfin5_with_gripper.urdf
```

### Q: CUDA 错误？

A: Elfin5 训练需要 GPU，确保：
- NVIDIA 驱动已安装
- CUDA 可用：`python -c "import torch; print(torch.cuda.is_available())"`
- 使用 `--sim_device=cuda:0` 参数

### Q: IK 求解失败？

A:
- 检查目标位置是否在可达空间内 (半径 800mm)
- 调整初始猜测 `q_init`
- 增加最大迭代次数

### Q: 物体掉落或不稳定？

A:
- 增大物体密度：`object_asset_options.density = 1000.0`
- 增大摩擦系数：`sp.friction = 2.0`
- 减小仿真时间步长

## 命令速查

```bash
# 激活环境
source /home/css/miniconda3/etc/profile.d/conda.sh && conda activate unitree-rl-PY38

# 训练
python legged_gym/scripts/train.py --task=elfin5 --headless
python legged_gym/scripts/train.py --task=elfin5 --headless --num_envs=1024
python legged_gym/scripts/train.py --task=elfin5 --headless --resume

# 可视化
python legged_gym/scripts/play.py --task=elfin5

# 完整仿真演示
python run_elfin5_complete.py

# 基础仿真
python run_elfin5_sim.py

# 其他机器人训练 (对比参考)
python legged_gym/scripts/train.py --task=g1 --headless
python legged_gym/scripts/train.py --task=g1_29dof --headless
python legged_gym/scripts/train.py --task=go2 --headless
python legged_gym/scripts/train.py --task=h1 --headless
python legged_gym/scripts/train.py --task=h1_2 --headless
```

## 常见问题排查 (Troubleshooting)

### Q: `RuntimeError: CUDA error: an illegal memory access was encountered`

**现象：** 运行训练时立即崩溃，CUDA 非法内存访问，PhysX 内部错误。

**根因：** Isaac Gym Preview 4 的 PhysX GPU 二进制用 **CUDA 11.7** 编译，与 PyTorch 2.3.1 的 **CUDA 12.1** 运行时不兼容。`gym.refresh_actor_root_state_tensor()` 调用 `PxScene::copyBodyData` 时因 CUDA runtime ABI 不匹配而崩溃。

**解决方法：**

- **方案 A（推荐，当前可用）**：使用 CPU pipeline 运行，避免 PhysX GPU 加速：
  ```bash
  python legged_gym/scripts/train.py --task=elfin5 --sim_device=cpu
  ```
  性能参考：64 envs 约 1500 steps/s（CPU模式）。

- **方案 B（GPU 加速）**：降级 PyTorch 到 CUDA 11.7 版本：
  ```bash
  pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2+cu117 --index-url https://download.pytorch.org/whl/cu117
  ```
  完成后即可使用 GPU pipeline（无需 `--sim_device=cpu`），训练速度大幅提升。
  
  > **验证 GPU pipeline 是否可用：** 运行 `python tmp/test_ig_gpu.py`，若 `refresh_actor_root_state_tensor` 不崩溃则成功。

- **方案 C（备选）**：创建新环境从零安装 CUDA 11.7 版本：
  ```bash
  conda create -n unitree-rl-cu117 python=3.8
  conda activate unitree-rl-cu117
  pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2+cu117 --index-url https://download.pytorch.org/whl/cu117
  # 安装 Isaac Gym
  cd /media/css/软件/chensisi/robot/unitree_robot/IsaacGym_Preview_4_Package/isaacgym/python
  pip install -e .
  # 安装 rsl_rl
  cd /media/css/软件/chensisi/robot/unitree_robot/rsl_rl
  pip install -e .
  # 安装本项目
  cd /home/css/work/robot/unitree_rl_gym
  pip install -e .
  ```

---

### Q: `RuntimeError: The expanded size of the tensor (64) must match the existing size (128)`

**现象：** CPU pipeline 下训练崩溃，`self.base_pos[:] = self.root_states[:, 0:3]` 形状不匹配。

**根因：** elfin5 每环境创建了 **2 个 actor**（机器人 + 物体），而 `root_states` 包含所有 actor 的状态（形状 `[num_envs × 2, 13]`）。父类 `LeggedRobot.post_physics_step()` 假设每环境只有 1 个 actor，直接用 `root_states` 索引导致形状不匹配。

**修复方法（已在 `elfin5_task.py` 中完成）：**

1. 在 `_init_buffers()` 中记录机器人 actor 索引：
   ```python
   self.robot_actor_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
   for i in range(self.num_envs):
       self.robot_actor_indices[i] = self.gym.get_actor_index(
           self.envs[i], self.actor_handles[i], gymapi.DOMAIN_SIM
       )
   self.robot_actor_indices = self.robot_actor_indices.to(self.device)
   self.robot_root_states = self.root_states.view(-1, 13)[self.robot_actor_indices]
   ```

2. 覆盖 `post_physics_step()`，使用 `robot_root_states` 代替 `root_states`：
   ```python
   def post_physics_step(self):
       # 只读取机器人 actor 的状态 (跳过物体)
       self.base_pos[:] = self.robot_root_states[:, 0:3]
       self.base_quat[:] = self.robot_root_states[:, 3:7]
       self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.robot_root_states[:, 7:10])
       self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.robot_root_states[:, 10:13])
       ...
   ```

3. 覆盖 `_reset_root_states()`，使用 `robot_actor_indices` 索引：
   ```python
   robot_indices = self.robot_actor_indices[env_ids]
   self.root_states[robot_indices] = self.base_init_state
   ```

---

### Q: `AttributeError: 'Elfin5Robot' object has no attribute 'add_noise'`

**现象：** 训练在 `compute_observations()` 中崩溃，找不到 `add_noise` 属性。

**根因：** elfin5 覆盖了父类的 `_init_buffers()` 和 `_get_noise_scale_vec()`，但未在这些方法中初始化 `self.add_noise`（父类在 `_get_noise_scale_vec` 中初始化）。

**修复方法（已在 `elfin5_task.py` 中完成）：** 在 `_get_noise_scale_vec()` 开头添加：
```python
self.add_noise = self.cfg.noise.add_noise
```

---

### Q: `[Error] [carb.gym.plugin] Failed to fill root state tensor`

**现象：** Isaac Gym 扩展加载时打印该错误。

**根因：** 同 CUDA 版本不兼容问题（见第一个 FAQ）。PhysX GPU 在 CUDA 12.x 下无法正确分配/填充 GPU 内存。

**解决方法：** 使用 `--sim_device=cpu` 或降级 PyTorch 到 CUDA 11.7。

---

### Q: 其他机器人任务（go2, h1, g1）也报错

**现象：** `KeyError: 'policy_class_name'` 或其他配置错误。

**根因：** `rsl_rl` 的 `OnPolicyRunner` 需要配置字典中包含 `policy_class_name` 等字段。某些任务的 PPO 配置可能未正确传递。这是一个独立的配置问题，与 CUDA 无关。

**解决方法：** 检查对应任务的 PPO 配置类是否定义了 `runner.policy_class_name` 等必需字段。

---

## 参考

- [Elfin 机械臂官网](http://www.elite-robots.com/)
- [Isaac Gym 文档](https://developer.nvidia.com/isaac-gym)
- [URDF 教程](http://wiki.ros.org/urdf/Tutorials)
- [rsl_rl PPO](https://github.com/leggedrobotics/rsl_rl)

## 更新日志

- **2025-05-26**: 完整训练环境
  - 注册 elfin5 任务到 task_registry
  - 重写 elfin5_task.py 继承 LeggedRobot，支持多 Actor
  - 每个环境自动生成可抓取物体
  - 末端执行器跟踪奖励 + 夹爪接近奖励
  - 正确处理 root_states 多 Actor 索引
  - 更新 README 文档

- **2025-01-XX**: 创建高级仿真环境
  - 添加两指平行夹爪
  - 实现逆运动学 (Jacobian 迭代)
  - 实现轨迹规划器
  - 添加抓取放置功能
  - 集成 RL 训练接口
