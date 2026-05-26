# Unitree RL Gym — 工程架构分析文档

## 一、整体架构概览

本项目是 Unitree Robotics 开源的 **纯无模型强化学习（Model-Free RL）** 框架，用于训练四足和人形机器人的运动控制策略。完整流程为：

```
训练 (Isaac Gym) → 可视化验证 (Play) → 跨引擎验证 (Mujoco Sim2Sim) → 实机部署 (Sim2Real)
```

### 技术栈

| 层次 | 技术 | 说明 |
|------|------|------|
| 训练仿真 | NVIDIA Isaac Gym Preview 4 | PhysX 物理引擎，GPU 并行仿真，4096 个并行环境 |
| 部署仿真 | Mujoco 3.2.3 | 跨引擎验证，排除 Gym 过拟合 |
| RL 算法 | rsl_rl (leggedrobotics) | PPO，支持 ActorCritic / ActorCriticRecurrent (LSTM) |
| 深度学习 | PyTorch | 训练；TorchScript JIT 导出供部署推理 |
| 硬件通信 | unitree_sdk2py | DDS 协议 (`rt/lowcmd` 发布 / `rt/lowstate` 订阅) |
| C++ 部署 | LibTorch + CMake | 高性能实机推理 |
| 支持机器人 | Go2 (四足), G1/H1/H1_2 (人形) | 各自独立的环境配置与策略 |

### 关键结论：VLA / 模仿学习 / 世界模型

**本项目不涉及以下技术：**

| 技术 | 状态 | 原因 |
|------|------|------|
| VLA (Vision-Language-Action) | ❌ 未实现 | 无视觉输入（无摄像头、无图像观测）、无语言条件 |
| 模仿学习 (BC / GAIL) | ❌ 未实现 | 纯 on-policy PPO，无专家数据集、无逆强化学习 |
| 学习型世界模型 | ❌ 未实现 | "世界模型" 仅指 Isaac Gym 的 PhysX 物理引擎，非学习型 latent dynamics |
| 离线 RL / 回放缓冲区 | ❌ 未实现 | 数据由仿真即时生成，全 on-policy rollouts |

**这是一个纯粹的 proprioceptive RL 系统：** 观测仅来自 IMU（角速度）、关节编码器、速度指令和步态相位时钟。

---

## 二、项目结构

```
unitree_rl_gym/
├── legged_gym/
│   ├── envs/
│   │   ├── base/              # 基础框架
│   │   │   ├── base_task.py            # VecEnv 基类，Isaac Gym 初始化
│   │   │   ├── base_config.py          # 递归实例化嵌套配置类
│   │   │   ├── legged_robot.py         # 核心环境：step/reward/obs/domain_rand
│   │   │   └── legged_robot_config.py  # 默认配置（PPO超参、奖励权重、噪声）
│   │   ├── go2/
│   │   │   └── go2_config.py           # Go2 配置（无自定义 env，直接用 LeggedRobot）
│   │   ├── g1/
│   │   │   ├── g1_config.py            # G1 配置（12 DOF 腿，LSTM 策略）
│   │   │   └── g1_env.py               # G1 自定义环境（步态相位、接触奖励）
│   │   ├── h1/
│   │   │   ├── h1_config.py            # H1 配置（10 DOF 腿，LSTM）
│   │   │   └── h1_env.py               # H1 自定义环境
│   │   ├── h1_2/
│   │   │   ├── h1_2_config.py          # H1_2 配置（12 DOF 腿，LSTM）
│   │   │   ├── h1_2_env.py             # H1_2 自定义环境
│   │   │   └── README.md               # H1_2 专属说明
│   │   └── __init__.py                 # TaskRegistry 注册
│   ├── scripts/
│   │   ├── train.py                    # 训练入口
│   │   └── play.py                     # 可视化 + 策略导出
│   └── utils/
│       ├── task_registry.py            # 环境/算法注册与工厂
│       ├── helpers.py                  # 参数解析、seed、TorchScript 导出
│       ├── terrain.py                  # 地形生成（课程学习）
│       ├── isaacgym_utils.py           # 四元数、欧拉角工具
│       └── math.py                     # wrap_to_pi 等数学工具
├── deploy/
│   ├── deploy_mujoco/
│   │   ├── deploy_mujoco.py            # Mujoco Sim2Sim 部署
│   │   └── configs/{g1,h1,h1_2}.yaml   # Mujoco 部署配置
│   ├── deploy_real/
│   │   ├── deploy_real.py              # Python 实机部署
│   │   ├── config.py                   # YAML 配置解析
│   │   ├── configs/{g1,h1,h1_2}.yaml   # 实机部署配置
│   │   ├── common/
│   │   │   ├── command_helper.py       # 零力矩/阻尼命令
│   │   │   ├── remote_controller.py    # 遥控器输入
│   │   │   └── rotation_helper.py      # IMU 坐标系变换
│   │   └── cpp_g1/                     # C++ 部署 (LibTorch)
│   │       ├── main.cpp                # 入口，状态机
│   │       ├── Controller.cpp/.h       # 策略推理 + PD 控制
│   │       └── CMakeLists.txt          # 构建
│   └── pre_train/{g1,h1,h1_2}/         # 预训练策略 .pt 文件
├── resources/robots/                   # URDF / Mesh / MJCF 文件
│   ├── go2/urdf/
│   ├── g1_description/
│   ├── h1/urdf/
│   └── h1_2/
└── setup.py                            # 依赖声明（numpy==1.20 硬约束）
```

---

## 三、强化学习实现详解

### 3.1 训练流程

```
train.py → TaskRegistry.make_env() → TaskRegistry.make_alg_runner() → PPORunner.learn()
```

**核心参数：**
- `--task`: `go2` | `g1` | `h1` | `h1_2`
- `--headless`: 无 GUI（推荐，更高效率）
- `--num_envs`: 默认 4096 并行环境
- `--sim_device`: 仿真设备（默认 `cuda:0`）
- `--rl_device`: RL 计算设备（默认 `cuda:0`）
- `--max_iterations`: G1/H1/H1_2 = 10000，Go2 = 1500
- `--resume`: 从 checkpoint 继续训练

**输出路径：** `logs/<experiment_name>/<date_time>_<run_name>/model_<iteration>.pt`

### 3.2 PPO 算法超参数

| 参数 | 值 |
|------|-----|
| 算法 | PPO (Proximal Policy Optimization) |
| learning_rate | 1e-3 |
| gamma | 0.99 |
| lam (GAE) | 0.95 |
| clip_param | 0.2 |
| desired_kl | 0.01 |
| num_learning_epochs | 5 |
| num_mini_batches | 4 |
| num_steps_per_env | 24 |
| entropy_coef | 0.01 |
| schedule | adaptive |

**每个 PPO iteration：**
1. 4096 个环境各执行 24 步 → 98,304 个 transition
2. GAE 优势估计
3. 5 轮 mini-batch PPO 更新（每轮 4 个 mini-batch，每 batch 256 个 env 步）
4. KL 自适应学习率调整

### 3.3 策略网络架构

**Go2：** MLP（ActorCritic，无前馈记忆）
```
Actor: obs_dim → [512, 256, 128] ELU → action_dim
Critic: priv_obs_dim → [512, 256, 128] ELU → 1
```

**G1 / H1 / H1_2：** LSTM 递归网络（ActorCriticRecurrent）
```
Actor: obs_dim → ELU → [32] → ELU → action_dim
Critic: priv_obs_dim → ELU → [32] → ELU → 1
LSTM: hidden_size=64, num_layers=1, 串联在 Actor 之前
init_noise_std: 0.8
```

### 3.4 观测空间（非对称 Actor-Critic）

**关键设计：** Actor 无法看到基座线速度（实机不可用），Critic 可以（privileged observation）。

#### G1 观测（47 维 Actor / 50 维 Critic）

| 索引 | 维度 | 内容 | 缩放 | 来源 |
|------|------|------|------|------|
| 0-2 | 3 | 角速度 (机体帧) | ×0.25 | IMU |
| 3-5 | 3 | 投影重力向量 | ×1.0 | IMU |
| 6-8 | 3 | 速度指令 (vx, vy, yaw) | ×cmd_scale | 环境/遥控器 |
| 9-20 | 12 | 关节位置偏移 (dof_pos - default) | ×1.0 | 编码器 |
| 21-32 | 12 | 关节速度 | ×0.05 | 编码器 |
| 33-44 | 12 | 上一时刻动作 | ×1.0 | 策略 |
| 45-46 | 2 | sin/cos 步态相位 | ×1.0 | 时钟 |
| — | — | **Critic 额外** | — | — |
| 0-2 | 3 | 基座线速度 (机体帧) | ×2.0 | 仿真（实机无） |

#### H1 观测（41 维 Actor / 44 维 Critic）

结构同 G1，但只有 10 个腿部关节：`3+3+3+10+10+10+2 = 41`

#### H1_2 观测（47 维 Actor / 50 维 Critic）

与 G1 同维度，12 DOF 腿：`3+3+3+12+12+12+2 = 47`

**观测噪声（训练时添加）：**
- ang_vel: ±0.2×1.0×0.25
- gravity: ±0.05
- dof_pos: ±0.01×1.0
- dof_vel: ±1.5×1.0×0.05
- commands / actions / phase **不加噪声**

### 3.5 奖励函数体系

奖励函数按权重加权求和，每步乘以 `dt`。`only_positive_rewards=True`，总奖励 clip 到 ≥0。

#### G1 奖励权重表

| 奖励项 | 权重 | 类型 | 说明 |
|--------|------|------|------|
| `tracking_lin_vel` | **1.0** | ✅ 正 | XY 线速度跟踪，`exp(-error²/σ²)`，σ=0.25 |
| `tracking_ang_vel` | **0.5** | ✅ 正 | 偏航角速度跟踪 |
| `alive` | **0.15** | ✅ 正 | 每步存活奖励 |
| `contact` | **0.18** | ✅ 正 | 步态相位接触一致性（XNOR） |
| `lin_vel_z` | **-2.0** | ❌ 负 | 惩罚垂向速度（防跳跃/下沉） |
| `ang_vel_xy` | **-0.05** | ❌ 负 | 惩罚 roll/pitch 角速度（姿态稳定） |
| `orientation` | **-1.0** | ❌ 负 | 惩罚倾斜姿态 |
| `base_height` | **-10.0** | ❌ 负 | 惩罚高度偏离 0.78m |
| `feet_swing_height` | **-20.0** | ❌ 负 | 摆动脚偏离目标高度 0.08m |
| `dof_pos_limits` | **-5.0** | ❌ 负 | 接近关节限位（soft limit 90%） |
| `hip_pos` | **-1.0** | ❌ 负 | 髋关节偏离零位 (dof[1,2,7,8]) |
| `contact_no_vel` | **-0.2** | ❌ 负 | 支撑脚接触时速度惩罚（防滑/拖） |
| `dof_acc` | **-2.5e-7** | ❌ 负 | 关节加速度（平滑运动） |
| `dof_vel` | **-1e-3** | ❌ 负 | 关节速度 |
| `action_rate` | **-0.01** | ❌ 负 | 动作变化率（动作平滑） |
| `feet_air_time` | 0.0 | — | 禁用 |
| `collision` | 0.0 | — | 禁用 |

#### H1 差异
- `base_height_target = 1.05m`
- `collision = -1.0`（启用碰撞惩罚）
- `hip_pos` 索引为 `[0,1,5,6]`

#### H1_2 差异
- `base_height_target = 1.0m`
- `hip_pos` 索引为 `[0,2,6,8]`

#### 自定义奖励函数实现（g1_env.py）

```python
# _reward_contact: 步态相位接触一致性
# 左腿 phase < 0.55 → 应着地；右腿 offset=0.5 → 反相
# XNOR: 接触状态与支撑相一致时奖励

# _reward_feet_swing_height: 摆动脚高度
# 非接触脚 z 坐标偏离 0.08m 的平方误差

# _reward_contact_no_vel: 支撑脚速度
# 接触脚的线速度平方和（防滑/拖）

# _reward_alive: 每步固定 +1.0
```

### 3.6 域随机化（Domain Randomization）

G1 / H1 / H1_2 统一配置：

| 随机化项 | 配置 | 说明 |
|----------|------|------|
| 摩擦系数 | [0.1, 1.25] | 64 个 bucket 随机采样 |
| 基座质量 | [-1, +3] kg | 质量扰动 |
| 推力扰动 | 每 5 秒 | XY 方向最大 1.5 m/s 的随机速度冲击 |
| 观测噪声 | 见上表 | 高斯噪声注入 |

### 3.7 控制与 PD 参数

**控制模式：** 位置 PD 控制 (`control_type='P'`)
```
torque = kp * (action_scale * action + default_pos - current_pos) - kd * current_vel
```

| 参数 | G1 | H1 | H1_2 |
|------|-----|-----|------|
| sim.dt | 0.005s | 0.005s | 0.0025s |
| decimation | 4 | 4 | 8 |
| **策略频率** | **50 Hz** | **50 Hz** | **50 Hz** |
| action_scale | 0.25 | 0.25 | 0.25 |

#### PD 刚度/阻尼（训练时）

**G1：**
| 关节类型 | kp | kd |
|---------|-----|-----|
| hip_yaw/roll/pitch | 100 | 2 |
| knee | 150 | 4 |
| ankle | 40 | 2 |

**H1：**
| 关节类型 | kp | kd |
|---------|-----|-----|
| hip | 150 | 2 |
| knee | 200 | 4 |
| ankle | 40 | 2 |
| torso | 300 | 6 |
| shoulder | 150 | 2 |
| elbow | 100 | 2 |

**H1_2：**
| 关节类型 | kp | kd |
|---------|-----|-----|
| hip | 200 | 2.5 |
| knee | 300 | 4 |
| ankle | 40 | 2.0 |

### 3.8 地形课程学习

- **mesh_type**: `plane`（默认平地）
- **curriculum**: True
- 地形类型比例：平滑斜坡(10%)、粗糙斜坡(10%)、上楼梯(35%)、下楼梯(25%)、离散障碍(20%)
- 10 行 × 20 列子地形，difficulty 按行递增
- vertical_scale = 0.005m, horizontal_scale = 0.1m

### 3.9 步态相位时钟

三个机器人统一：
- `period = 0.8s`，左右腿 `offset = 0.5`（反相）
- `phase = (episode_length * dt) % period / period`
- `sin(2π·phase)` + `cos(2π·phase)` 作为观测输入
- `phase < 0.55` 定义为 stance phase（支撑相）

---

## 四、数据采集

**无独立数据采集管线。** 所有训练数据由仿真即时生成：

```
Isaac Gym 4096 并行环境
  → Policy rollout 每 iteration 24 步
  → 98,304 transitions / iteration
  → PPO on-policy 更新（无 replay buffer）
  → 下一 iteration 覆盖旧数据
```

- 无 offline dataset
- 无经验回放
- 学习完全 on-policy

---

## 五、训练与部署流程

### 5.1 完整流程图

```
┌─────────────────────────────────────────────────────────────┐
│                    训练阶段 (Isaac Gym)                        │
│                                                             │
│  URDF/Mesh ─→ LeggedRobot 环境 ─→ 4096 并行仿真               │
│       │                    │                    │           │
│       ▼                    ▼                    ▼           │
│  域随机化           PPO (rsl_rl)          TensorBoard        │
│  (friction/           │                  监控训练             │
│   mass/push)          ▼                                      │
│             model_<iter>.pt                                  │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   验证阶段 (Play)                             │
│                                                             │
│  play.py ─→ 加载 checkpoint ─→ 可视化推理                     │
│               │                    │                        │
│               ▼                    ▼                        │
│       policy_lstm_1.pt         TensorBoard 日志               │
│       (TorchScript JIT)                                  │
└────────────────────────┬────────────────────────────────────┘
                         │
          ┌──────────────┼──────────────┐
          ▼                              ▼
┌──────────────────┐      ┌──────────────────────────┐
│   Sim2Sim (Mujoco)│      │    Sim2Real (实机)         │
│                  │      │                            │
│ deploy_mujoco.py │      │ deploy_real.py (Python)    │
│ 50 Hz PD 控制    │      │ deploy_real/cpp_g1 (C++)   │
│ DDS 无依赖验证   │      │ unitree_sdk2py DDS 通信     │
└──────────────────┘      └──────────────────────────┘
```

### 5.2 Play（策略导出）

```bash
python legged_gym/scripts/play.py --task=g1
```

- 默认加载 `logs/<experiment>/` 下最新 run 的最新 checkpoint
- 自动导出 TorchScript JIT 模型到 `logs/<experiment>/exported/policies/`
  - MLP 策略 → `policy_1.pt`
  - LSTM 策略 → `policy_lstm_1.pt`
- LSTM 导出通过 `PolicyExporterLSTM` 包装器，将 hidden/cell state 注册为 module buffer

### 5.3 Sim2Sim（Mujoco 跨引擎验证）

```bash
python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml
```

**工作原理：**
1. Mujoco 以 500 Hz (dt=0.002s) 运行物理仿真
2. 每 10 步（50 Hz）执行一次策略推理
3. 观测构造与训练时**完全一致**（索引顺序、缩放因子）
4. PD 控制输出到 Mujoco `d.ctrl[]`
5. 验证策略在不同物理引擎下的泛化能力

**YAML 配置关键参数：**
```yaml
policy_path: "{LEGGED_GYM_ROOT_DIR}/deploy/pre_train/g1/motion.pt"
simulation_dt: 0.002           # 2ms
control_decimation: 10         # 50Hz 策略频率
ang_vel_scale: 0.25           # 必须与训练一致
dof_pos_scale: 1.0
dof_vel_scale: 0.05
action_scale: 0.25
num_actions: 12
num_obs: 47
cmd_init: [0.5, 0, 0]         # 前向 0.5 m/s
```

### 5.4 Sim2Real（实机部署）

#### Python 部署

```bash
python deploy/deploy_real/deploy_real.py enp3s0 g1.yaml
```

**状态机流程：**
```
1. zero_torque_state:  零力矩，等待遥控器 Start 键
2. move_to_default_pos: 2秒内渐近移动到默认关节角度
3. default_pos_state:  保持默认姿态，等待遥控器 A 键
4. run():              主控制循环，50Hz
   → 按 Select 键退出
5. damping:            退出后进入阻尼模式 (kp=0, kd=8)
```

**控制循环（run 方法）：**
1. 从 `low_state` 读取关节位置/速度、IMU 数据
2. H1/H1_2 需执行 IMU 坐标变换（torso → pelvis 帧）
3. 构造 47 维观测向量（与训练时完全一致的顺序）
4. LibTorch 策略推理 → action
5. PD 控制输出到 `low_cmd`
6. 手臂/腰部关节保持固定目标姿态
7. DDS CRC32 校验后发送

**遥控器映射：**
| 按键/摇杆 | 功能 |
|----------|------|
| 左摇杆 Y | vx 命令 (前/后) |
| 左摇杆 X | vy 命令 (左/右，取反) |
| 右摇杆 X | yaw 命令 (旋转，取反) |
| Start | 启动控制 |
| A | 进入策略控制模式 |
| Select | 退出 |

**max_cmd:** `[0.8, 0.5, 1.57]` m/s, rad/s

#### C++ 部署

```bash
cd deploy/deploy_real/cpp_g1
mkdir build && cd build
cmake .. && make -j4
./g1_deploy_run {net_interface}
```

**架构：**
- 依赖 LibTorch（CPU 版本即可）
- 状态机与 Python 版本相同
- `low_cmd_write_handler`：后台线程以 2000 Hz 发送 DDS 命令
- 策略推理在主线程 50 Hz 执行

### 5.5 YAML 部署配置解析（g1.yaml）

```yaml
control_dt: 0.02              # 控制周期 20ms (50Hz)
msg_type: "hg"                # G1/H1_2 用 hg，H1 用 go
imu_type: "pelvis"            # G1 IMU 在 pelvis；H1 在 torso
lowcmd_topic: "rt/lowcmd"     # DDS 发布 topic
lowstate_topic: "rt/lowstate" # DDS 订阅 topic
policy_path: "..."            # TorchScript 策略文件

# 腿部关节
leg_joint2motor_idx: [0-11]   # 12 个腿关节映射到 motor 索引
kps: [100,100,100,150,40,40, 100,100,100,150,40,40]
kds: [2,2,2,4,2,2, 2,2,2,4,2,2]
default_angles: [...]         # 12 个默认关节角度

# 手臂/腰部关节（保持固定姿态）
arm_waist_joint2motor_idx: [12-28]
arm_waist_kps: [300,300,300, 100×4, 50×2, 20×3, ...]
arm_waist_kds: [...]
arm_waist_target: [0×17]      # 手臂/腰部保持零位

# 观测缩放（必须与训练时一致！）
ang_vel_scale: 0.25
dof_pos_scale: 1.0
dof_vel_scale: 0.05
action_scale: 0.25
cmd_scale: [2.0, 2.0, 0.25]
num_actions: 12
num_obs: 47
max_cmd: [0.8, 0.5, 1.57]
```

---

## 六、关键实现细节与陷阱

### 6.1 观测顺序必须严格匹配

部署脚本中观测向量是**按硬编码索引**构造的。修改训练时的观测空间结构后，必须同步更新：
- `deploy/deploy_mujoco/deploy_mujoco.py` 第 100-117 行
- `deploy/deploy_real/deploy_real.py` 第 189-196 行
- `deploy/deploy_real/cpp_g1/Controller.cpp` 中的观测构造代码

### 6.2 缩放因子一致性

部署 YAML 中的缩放因子**必须与训练配置完全一致**：
```
ang_vel_scale    ↔ cfg.normalization.obs_scales.ang_vel  (0.25)
dof_pos_scale    ↔ cfg.normalization.obs_scales.dof_pos  (1.0)
dof_vel_scale    ↔ cfg.normalization.obs_scales.dof_vel  (0.05)
action_scale     ↔ cfg.control.action_scale              (0.25)
cmd_scale        ↔ cfg.normalization.obs_scales.lin_vel  (2.0 for cmd)
```

### 6.3 版本约束

- **Isaac Gym Preview 4 必需**，不兼容 Isaac Sim 或更新的 Isaac Gym
- **numpy==1.20**（`setup.py` 硬约束，Isaac Gym 要求）
- **rsl_rl** 需单独安装（`pip install rsl-rl`，来自 leggedrobotics 仓库）

### 6.4 实机部署特殊处理

- **Phase clock 不重置**：实机部署是连续运行，没有 episode 边界，步态相位时钟持续累加
- **H1/H1_2 IMU 变换**：IMU 位于 torso 而非 pelvis，需在 `rotation_helper.transform_imu_data()` 中将 IMU 数据变换到 pelvis 坐标系
- **Go2 无自定义环境**：直接使用 `LeggedRobot` 基类，不覆盖 `compute_observations()` 或奖励函数

### 6.5 策略导出机制

LSTM 策略导出通过 `PolicyExporterLSTM` 特殊包装器：
```python
class PolicyExporterLSTM(torch.nn.Module):
    # 将 LSTM hidden/cell state 注册为 buffer
    self.register_buffer('hidden_state', torch.zeros(...))
    self.register_buffer('cell_state', torch.zeros(...))
    # forward 中自动更新 state
```

这使得 TorchScript 可以序列化完整的 recurrent 状态，供 C++ LibTorch 加载。

---

## 七、命令速查

```bash
# ===== 训练 =====
# G1 12自由度（仅腿部，默认）
python legged_gym/scripts/train.py --task=g1 --headless

# G1 29自由度（腿部+腰部+手臂）
python legged_gym/scripts/train.py --task=g1_29dof --headless

# 继续训练
python legged_gym/scripts/train.py --task=g1 --resume

# 自定义参数
python legged_gym/scripts/train.py --task=g1 --headless --num_envs=4096 \
    --max_iterations=10000 --experiment_name=g1 --seed=42

# ===== 可视化 =====
# G1 12自由度
python legged_gym/scripts/play.py --task=g1

# G1 29自由度
python legged_gym/scripts/play.py --task=g1_29dof

# ===== Sim2Sim =====
# G1 12自由度
python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml

# G1 29自由度
python deploy/deploy_mujoco/deploy_mujoco.py g1_29dof.yaml

# ===== Sim2Real (Python) =====
python deploy/deploy_real/deploy_real.py enp3s0 g1.yaml

# ===== Sim2Real (C++) =====
cd deploy/deploy_real/cpp_g1 && mkdir build && cd build && cmake .. && make -j4
./g1_deploy_run enp3s0
```

---

## 八、扩展新机器人的步骤

1. 在 `resources/robots/<name>/` 放置 URDF 和 Mesh 文件
2. 在 `legged_gym/envs/<name>/` 创建 `<name>_config.py`（继承 `LeggedRobotCfg`）
3. 如需自定义观测/奖励，创建 `<name>_env.py`（继承 `LeggedRobot`）
4. 在 `legged_gym/envs/__init__.py` 中注册到 `task_registry`
5. 创建部署 YAML 配置
6. 验证观测顺序和缩放因子在训练和部署间一致

---

## 九、与先进范式的对比

| 特性 | 本项目 | RMPflow / WBC | Diffusion Policy | RT-1 / RT-2 |
|------|--------|---------------|------------------|-------------|
| 学习方式 | 在线 RL (PPO) | 规则/优化 | 离线行为克隆 | 监督学习 (VLA) |
| 观测类型 | 本体感知 | 本体感知 | 视觉+本体 | 视觉+语言 |
| 世界模型 | PhysX 仿真器 | 无 | 无 | 无 |
| 训练数据 | 仿真即时生成 | 无需数据 | 真实数据集 | 真实数据集 |
| 策略类型 | 确定性 LSTM | 反馈控制器 | 扩散模型 | Transformer |
| Sim2Real | 域随机化 | 直接部署 | 数据增强 | 数据增强 |

**定位总结：** 本项目是经典的 **模型-free、本体感知、域随机化 RL** 方案，适用于快速原型验证和实机部署。如需扩展到视觉引导或语言指令，需要在观测空间中引入图像嵌入和指令编码器，并更换为更大的策略网络（如 Transformer）。
