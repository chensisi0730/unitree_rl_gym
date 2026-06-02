# Unitree RL Gym — Agent Guide
CONDA使用unitree-rl-PY38环境
## Tech Stack

| Layer | Technology |
|-------|-----------|
| Simulation (train) | NVIDIA Isaac Gym Preview 4 (PhysX, GPU pipeline) |
| Simulation (deploy) | Mujoco 3.2.3 |
| RL Algorithm | rsl_rl — PPO (ActorCritic / ActorCriticRecurrent w/ LSTM) |
| Deep Learning | PyTorch (TorchScript for export) |
| Hardware Comms | unitree_sdk2py — DDS protocol |
| Robots | Go2 (quadruped), G1/H1/H1_2 (humanoid) |

## Project Structure

```
unitree_rl_gym/
├── legged_gym/
│   ├── envs/base/          # Base framework (LeggedRobot, BaseTask, config classes)
│   ├── envs/{go2,g1,h1,h1_2}/  # Robot-specific configs & envs
│   ├── scripts/{train,play}.py  # Entrypoints
│   └── utils/              # TaskRegistry, helpers, export
├── deploy/
│   ├── deploy_mujoco/      # Sim2Sim (Mujoco deployment)
│   ├── deploy_real/        # Sim2Real (Python + C++ deployment)
│   └── pre_train/          # Pretrained policy .pt files
└── resources/robots/       # URDF / Mesh files
```

## Pipeline: Train → Play → Sim2Sim → Sim2Real
use conda  : unitree-rl-PY38 
### 1. Train (Isaac Gym)
```bash
# G1 12 DOF (legs only, default)
conda run -n unitree-rl-PY38  python legged_gym/scripts/train.py --task=g1 --headless

# G1 29 DOF (legs + waist + arms)
conda run -n unitree-rl-PY38  python legged_gym/scripts/train.py --task=g1_29dof --headless

# Other robots
conda run -n unitree-rl-PY38  python legged_gym/scripts/train.py --task=go2 --headless
conda run -n unitree-rl-PY38  python legged_gym/scripts/train.py --task=h1 --headless
conda run -n unitree-rl-PY38  python legged_gym/scripts/train.py --task=h1_2 --headless

# task ∈ {go2, g1, g1_29dof, h1, h1_2}
```
Key args: `--num_envs`, `--resume`, `--experiment_name`, `--max_iterations`, `--sim_device`, `--rl_device`.

- Default: 4096 parallel envs, PPO with LSTM (G1/H1/H1_2) or MLP (Go2)
- **G1 12 DOF** (legs only): Observations = 47 (ang_vel(3) + gravity(3) + cmd(3) + dof_pos(12) + dof_vel(12) + actions(12) + phase(2))
- **G1 29 DOF** (legs + waist + arms): Observations = 98, Actions = 29, includes waist(3) + arm(14) joints
- Rewards: velocity tracking, orientation, base_height, action_rate, alive, contact phase, foot swing, etc.
- Domain randomization: friction, base mass, push perturbations
- Terrain curriculum: smooth slope, rough slope, stairs, discrete
- Output: `logs/<experiment>/<date>_<run>/model_<iter>.pt`

### 2. Play (Isaac Gym Visualization)
```bash
# G1 12 DOF
python legged_gym/scripts/play.py --task=g1

# G1 29 DOF
python legged_gym/scripts/play.py --task=g1_29dof
```
- Loads latest checkpoint from `logs/<experiment>/last_run/`
- Exports Actor network as TorchScript JIT to `logs/<experiment>/exported/policies/policy_lstm_1.pt`

### 3. Sim2Sim (Mujoco)
```bash
# G1 12 DOF
python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml

# G1 29 DOF
python deploy/deploy_mujoco/deploy_mujoco.py g1_29dof.yaml
```
- Config: `deploy/deploy_mujoco/configs/{robot}.yaml`
- Uses `torch.jit.load()` for policy inference, PD control at 50 Hz (10 decimation × 0.002 s = 0.02 s)
- Phase clock: period=0.8s, offset=0.5 for gait

### 4. Sim2Real (Physical Robot)
```bash
python deploy/deploy_real/deploy_real.py {net_interface} {config_name}
```
- Config: `deploy/deploy_real/configs/{robot}.yaml`
- Communication via DDS (unitree_sdk2py): `rt/lowcmd` (publish) / `rt/lowstate` (subscribe)
- State machine: zero torque → move to default pos → wait for A button → control loop
- Remote controller: left stick = x/y velocity, right stick x = yaw
- C++ deployment available at `deploy/deploy_real/cpp_g1/` using LibTorch

## World Model / VLA / Imitation Learning

This repository **does NOT implement** world models, VLA (Vision-Language-Action), or imitation learning (behavior cloning / GAIL). It is a pure **model-free RL** framework using PPO with privileged observation (asymmetric actor-critic) and domain randomization.

- The "world model" here is Isaac Gym's physics simulation (PhysX engine) — not a learned latent dynamics model.
- No vision inputs (no cameras, no image observations). Observations are entirely proprioceptive: IMU, joint encoders, commands, gait phase.
- No language conditioning. Commands are velocity vectors (vx, vy, omega_yaw) from a random curriculum or remote joystick.
- Policy architecture: MLP/LSTM actor takes noise-free observations; critic takes privileged observations (e.g., base linear velocity which is not available to the real robot).

## Data Collection

No separate data collection pipeline exists. Training data is generated **on the fly** by:
1. Isaac Gym simulates N=4096 parallel environments
2. Policy rollout collects `num_steps_per_env=24` steps per iteration
3. PPO updates use these on-policy rollouts
4. No offline dataset or replay buffer — learning is entirely on-policy

## Key Implementation Details

- **Control**: PD controller in position mode (`control_type='P'`). Action → scaled target joint offset → torque via `kp*(target - pos) - kd*vel`
- **Gait phase**: Sine/cosine of `(t % period)/period` as observation input (G1/H1: period=0.8s, offset=0.5)
- **Asymmetric actor-critic**: Actor gets 47-dim obs (no lin_vel), critic gets 50-dim (includes lin_vel)
- **Model export**: `PolicyExporterLSTM` wraps LSTM hidden/cell state as module buffers for TorchScript
- **Reward shaping**: G1 uses contact-phase reward (stance foot should contact ground when phase<0.55), swing height penalty (target 0.08m), alive bonus
- **No Go2 env override**: Go2 uses base `LeggedRobot` directly (no custom env class)

## Architecture Quirks & Gotchas

- **Isaac Gym Preview 4 required** — not compatible with Isaac Sim or later Isaac Gym versions
- **`rsl_rl` is a separate dependency** installed from GitHub (`pip install rsl-rl` or cloned from leggedrobotics/rsl_rl)
- **Observation order matters**: deploy scripts construct obs arrays with hardcoded indices matching training. Changing observation space in training requires updating all deploy configs
- **Deploy config scale factors** (`ang_vel_scale`, `dof_pos_scale`, etc.) must match training normalization
- **Phase clock reset**: Real robot deployment doesn't reset phase on episode boundaries (continuous deployment)
- **H1 IMU transform**: H1/H1_2 IMU is on torso, transformed to pelvis frame in `rotation_helper.transform_imu_data()`
- **`setup.py` pins numpy==1.20** (Isaac Gym requirement)

## Commands Quick Reference

```bash
# Train (headless for speed)
python legged_gym/scripts/train.py --task=g1 --headless

# Resume training
python legged_gym/scripts/train.py --task=g1 --resume

# Visualize
python legged_gym/scripts/play.py --task=g1

# Mujoco deploy
python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml

# Real robot deploy
python deploy/deploy_real/deploy_real.py enp3s0 g1.yaml
```

## rsl_rl 外部库修改

rsl_rl (`/media/css/software/chensisi/robot/unitree_robot/rsl_rl/`) 有两个 bug 修复：

1. **`utils/utils.py`**: `split_and_pad_trajectories` 的 mask 长度改为 `padded_trajectories.shape[0]`（原为 `tensor.shape[0]`）；`unpad_trajectories` 返回 `trajectories * masks.unsqueeze(-1)` 零化无效位置

2. **`storage/rollout_storage.py`**: `reccurent_mini_batch_generator` 中新增 padded_actions/mu/sigma/returns/advantages/values/log_prob_trajectories，所有 batch 索引从 `start:stop` 改为 `first_traj:last_traj`，与 obs 的轨迹切分对齐

重新安装 rsl_rl 后需重新应用这两处修改。
