# Unitree RL 训练与部署流程分析报告

本报告针对 `unitree_rl_gym` 工程进行深度分析，涵盖技术栈、训练流程、部署流程及硬件（Unitree G1, Go2, OPENARM）适配建议。

## **1. 技术栈分析**

该工程是一个基于强化学习（RL）的机器人控制框架，主要技术栈如下：

* **仿真引擎**: [NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym) (Preview 4) - 用于大规模并行仿真训练。
* **深度学习框架**: [PyTorch](https://pytorch.org/) - 用于构建和训练神经网络。
* **RL 算法**: [rsl_rl](https://github.com/leggedrobotics/rsl_rl) - 提供了高性能的 PPO (Proximal Policy Optimization) 算法实现。
* **机器人通信**: [unitree_sdk2py](https://github.com/unitreerobotics/unitree_sdk2py) - 基于 DDS 协议与 Unitree 机器人进行低级（Low-level）通信。
* **辅助仿真**: [Mujoco](https://mujoco.org/) - 用于部署前的跨引擎验证。
* **硬件支持**: Unitree Go2 (四足), G1 (人形), H1/H1_2 (人形)。

---

## **2. 整体流程框图**

```mermaid
8graph TD
    subgraph "训练阶段 (Isaac Gym)"
        A[URDF/Mesh 资源] --> B[legged_gym 环境配置]
        B --> C[PPO 算法训练]
        C --> D[Tensorboard 监控]
        D --> E[生成 .pt 模型文件]
    end

    subgraph "验证阶段 (Simulation)"
        E --> F[Isaac Gym Playback]
        E --> G[Mujoco 仿真部署]
    end

    subgraph "部署阶段 (Real Robot)"
        E --> H[TorchScript 导出]
        H --> I[Python 部署脚本 deploy_real.py]
        H --> J[C++ 部署程序 cpp_g1]
        I --> K[Unitree G1 / Go2 实体]
        J --> K
    end

    subgraph "OPENARM 扩展"
        L[OPENARM URDF] --> B
        K --> M[手臂动作执行]
    end
```

---

## **3. 训练流程详解**

### **3.1 环境准备**

1. **资源配置**: 在 [resources/robots](file:///media/css/软件/chensisi/robot/unitree_rl_gym-main/resources/robots) 中确认机器人的 URDF 和 Mesh 文件。
2. **参数设置**:
   * [go2_config.py](file:///media/css/软件/chensisi/robot/unitree_rl_gym-main/legged_gym/envs/go2/go2_config.py): 定义 Go2 的关节增益、观察空间、奖励函数。
   * [g1_config.py](file:///media/css/软件/chensisi/robot/unitree_rl_gym-main/legged_gym/envs/g1/g1_config.py): 定义 G1 的 12/23/29 DOF 配置。

### **3.2 执行训练**

运行以下命令开始训练：

```bash
python legged_gym/scripts/train.py --task=g1 --headless
```

* `--task`: 指定机器人任务（如 `g1`, `go2`）。
* `--headless`: 无界面运行，提升训练速度。

### **3.3 结果评估**

训练完成后，使用 [play.py](file:///media/css/软件/chensisi/robot/unitree_rl_gym-main/legged_gym/scripts/play.py) 可视化策略：

```bash
python legged_gym/scripts/play.py --task=g1
```

### **3.4 训练目标与奖励函数设计**

#### **训练目标**

G1 人形机器人的训练核心目标是**学会稳定行走**，具体包括：

- 跟踪期望的线速度和角速度命令
- 保持身体平衡和稳定姿态
- 高效地进行腿部摆动和着地控制
- 适应随机干扰（如推力）和环境变化

#### **奖励函数体系**

奖励函数由多个分量加权组成，在 `g1_config.py` 中定义了各项的权重系数：


| 奖励项              | 权重    | 作用                                     | 类型   |
| ------------------- | ------- | ---------------------------------------- | ------ |
| `tracking_lin_vel`  | 1.0     | 鼓励机器人跟踪 XY 平面线速度命令         | 正奖励 |
| `tracking_ang_vel`  | 0.5     | 鼓励机器人跟踪偏航角速度命令             | 正奖励 |
| `lin_vel_z`         | -2.0    | 惩罚 Z 轴方向的垂直速度（防止跳跃/下沉） | 惩罚   |
| `ang_vel_xy`        | -0.05   | 惩罚滚转和俯仰方向的角速度（保持稳定）   | 惩罚   |
| `orientation`       | -1.0    | 惩罚非水平的身体姿态                     | 惩罚   |
| `base_height`       | -10.0   | 惩罚基座高度偏离目标值（目标高度 0.78m） | 惩罚   |
| `dof_acc`           | -2.5e-7 | 惩罚关节加速度（平滑运动）               | 惩罚   |
| `dof_vel`           | -1e-3   | 惩罚关节速度（防止过快运动）             | 惩罚   |
| `action_rate`       | -0.01   | 惩罚动作变化率（动作平滑）               | 惩罚   |
| `dof_pos_limits`    | -5.0    | 惩罚关节位置接近限位                     | 惩罚   |
| `alive`             | 0.15    | 存活奖励（每步给予）                     | 正奖励 |
| `hip_pos`           | -1.0    | 惩罚髋关节位置偏差                       | 惩罚   |
| `contact_no_vel`    | -0.2    | 惩罚脚部接触地面但无速度（打滑/拖拽）    | 惩罚   |
| `feet_swing_height` | -20.0   | 惩罚摆动脚高度偏离目标（目标 0.08m）     | 惩罚   |
| `contact`           | 0.18    | 奖励正确的步态相位接触                   | 正奖励 |

#### **核心奖励逻辑解析**

1. **速度跟踪** (`tracking_lin_vel`, `tracking_ang_vel`)

   - 使用指数函数计算：`exp(-error/sigma)`
   - 速度越接近目标值，奖励越高
2. **姿态稳定** (`orientation`, `base_height`, `lin_vel_z`, `ang_vel_xy`)

   - 通过惩罚非理想状态来约束机器人保持水平直立
3. **运动平滑** (`dof_acc`, `dof_vel`, `action_rate`)

   - 惩罚快速变化，鼓励平滑的关节运动
4. **步态控制** (`contact`, `feet_swing_height`, `contact_no_vel`)

   - `contact` 奖励：基于步态相位判断接触是否正确（站立相<0.55周期应着地）
   - `feet_swing_height`：摆动脚应保持约 0.08m 高度
5. **存活奖励** (`alive`)

   - 基础奖励，确保机器人优先保持不倒地

---

## **4. 部署流程详解**

### **4.1 Mujoco 仿真验证**

在实机运行前，建议在 Mujoco 中测试模型，以验证 TorchScript 导出的正确性：

```bash
python deploy/deploy_mujoco/deploy_mujoco.py --task=g1
```

### **4.2 实机部署 (Real Robot)**

1. **模型导出**: 训练脚本会自动保存 `.pt` 文件（通常在 `logs/` 目录下）。
2. **Python 部署**:
   * 修改 [deploy_real.py](file:///media/css/软件/chensisi/robot/unitree_rl_gym-main/deploy/deploy_real/deploy_real.py) 中的模型路径。
   * 确保机器人的网络接口已连接，运行：

   ```bash
   python deploy/deploy_real/deploy_real.py --task=g1
   ```
3. **C++ 部署 (针对 G1)**:
   * 对于高性能需求，可以使用 [cpp_g1](file:///media/css/软件/chensisi/robot/unitree_rl_gym-main/deploy/deploy_real/cpp_g1) 目录下的代码进行编译部署。

---

## **5. OPENARM 与多设备集成建议**

针对您购入的 **OPENARM**, **G1** 和 **Go2**:

1. **Go2 (四足)**:

   * 重点在于足端力控和地形感知。
   * 使用 `go2` 相关配置进行运动控制训练。
2. **G1 (人形)**:

   * 支持全身控制（Whole-Body Control）。
   * 若需控制手臂，需将 URDF 切换为 [g1_29dof_with_hand.urdf](file:///media/css/软件/chensisi/robot/unitree_rl_gym-main/resources/robots/g1_description/g1_29dof_with_hand.urdf)，并在 `g1_config.py` 中增加手臂关节的控制参数。
3. **OPENARM**:

   * **集成方式**: 如果 OPENARM 是安装在 G1 或 Go2 上的外部机械臂，您需要更新相应的 URDF 文件，将机械臂模型 `joint` 到机器人的基座或躯干上。
   * **协同训练**: 在 `legged_gym` 中将机械臂的观察值（末端位姿）和动作（关节角度）加入到 RL 的 Observation 和 Action 空间中。
   * **部署**: `unitree_sdk2py` 同样支持对机械臂的控制，需在 `deploy_real.py` 中添加对应的 DDS Topic 订阅与发布。

---

## **6. 快速开始清单**

1. [ ]  **安装环境**: 按照 [doc/setup_zh.md](file:///media/css/软件/chensisi/robot/unitree_rl_gym-main/doc/setup_zh.md) 完成 Isaac Gym 和依赖安装。
2. [ ]  **运行训练**: 尝试 `python legged_gym/scripts/train.py --task=go2`。
3. [ ]  **模型转换**: 使用脚本将训练好的 `model_*.pt` 转换为部署用的 `policy.pt`。
4. [ ]  **实机测试**: 先从 `Go2` 的站立/行走开始，再过渡到 `G1` 的复杂动作。
