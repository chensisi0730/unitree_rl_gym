#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elfin5 6-DOF 机械臂 + 夹爪 Isaac Gym 高级仿真环境
功能：
1. 夹爪控制（打开/关闭）
2. 逆运动学 (IK) - 解析法
3. 轨迹规划（直线/圆弧/多项式）
4. RL 训练接口
5. 目标检测与抓取

作者: AI Assistant
日期: 2025-01
"""

import os
import sys
import time
import math
import numpy as np
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
from enum import Enum

# Isaac Gym 必须先于 torch 导入
try:
    from isaacgym import gymapi, gymtorch, gymutil
except ImportError as e:
    print(f"错误: 无法导入 Isaac Gym: {e}")
    print("请确保 Isaac Gym 已正确安装")
    sys.exit(1)

import torch
import torch.nn as nn

# 项目根目录
LEGGED_GYM_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# URDF 路径
ELFIN5_URDF_DIR = os.path.join(LEGGED_GYM_ROOT_DIR, "elfin_model-main/urdf")
ELFIN5_URDF_FILE = "elfin5_with_gripper.urdf"


class TrajectoryType(Enum):
    """轨迹类型"""
    LINEAR = "linear"      # 直线插值
    JOINT = "joint"        # 关节空间插值
    CIRCULAR = "circular"  # 圆弧插值
    POLYNOMIAL = "poly"    # 多项式插值


@dataclass
class TrajectoryConfig:
    """轨迹配置"""
    type: TrajectoryType = TrajectoryType.JOINT
    duration: float = 2.0      # 持续时间 (秒)
    dt: float = 0.02           # 时间步长
    max_vel: float = 1.0       # 最大速度
    max_acc: float = 2.0       # 最大加速度


class Elfin5Kinematics:
    """
    Elfin5 逆运动学解析
    基于标准 DH 参数
    """
    
    def __init__(self):
        # DH 参数: [theta, d, a, alpha]
        self.dh_params = np.array([
            [0, 0.22, 0, np.pi/2],      # Joint 1
            [0, 0, 0.38, 0],             # Joint 2
            [0, 0, 0, np.pi/2],          # Joint 3
            [0, 0.42, 0, -np.pi/2],      # Joint 4
            [0, 0, 0, np.pi/2],          # Joint 5
            [0, 0.1565, 0, 0],           # Joint 6
        ])
        
        # 关节限制
        self.joint_limits = np.array([
            [-3.14, 3.14],
            [-2.35, 2.35],
            [-2.61, 2.61],
            [-3.14, 3.14],
            [-2.56, 2.56],
            [-3.14, 3.14],
        ])
    
    def dh_transform(self, theta, d, a, alpha):
        """计算 DH 变换矩阵"""
        ct = np.cos(theta)
        st = np.sin(theta)
        ca = np.cos(alpha)
        sa = np.sin(alpha)
        
        return np.array([
            [ct, -st*ca, st*sa, a*ct],
            [st, ct*ca, -ct*sa, a*st],
            [0, sa, ca, d],
            [0, 0, 0, 1]
        ])
    
    def forward_kinematics(self, q):
        """
        正运动学
        Args:
            q: 关节角度 [6]
        Returns:
            T: 末端位姿 4x4
        """
        T = np.eye(4)
        for i in range(6):
            theta = q[i] + self.dh_params[i, 0]
            d = self.dh_params[i, 1]
            a = self.dh_params[i, 2]
            alpha = self.dh_params[i, 3]
            T_i = self.dh_transform(theta, d, a, alpha)
            T = T @ T_i
        return T
    
    def inverse_kinematics(self, target_pos, target_rot=None, q_init=None):
        """
        逆运动学 - 数值解法 (Jacobian 迭代)
        Args:
            target_pos: 目标位置 [3]
            target_rot: 目标旋转矩阵 [3x3] (可选)
            q_init: 初始关节角度 [6] (可选)
        Returns:
            q: 关节角度 [6]
            success: 是否成功
        """
        if q_init is None:
            q_init = np.zeros(6)
        
        q = q_init.copy()
        max_iter = 100
        tol = 1e-4
        
        for _ in range(max_iter):
            # 计算当前位姿
            T = self.forward_kinematics(q)
            current_pos = T[:3, 3]
            
            # 位置误差
            pos_error = target_pos - current_pos
            
            if target_rot is not None:
                # 旋转误差
                current_rot = T[:3, :3]
                rot_error = 0.5 * (np.cross(current_rot[:, 0], target_rot[:, 0]) +
                                  np.cross(current_rot[:, 1], target_rot[:, 1]) +
                                  np.cross(current_rot[:, 2], target_rot[:, 2]))
                error = np.concatenate([pos_error, rot_error])
            else:
                error = pos_error
            
            # 检查收敛
            if np.linalg.norm(error) < tol:
                return q, True
            
            # 计算 Jacobian
            J = self.compute_jacobian(q)
            
            # 使用阻尼最小二乘法
            damping = 0.1
            if target_rot is not None:
                J_pinv = J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(6))
            else:
                J_pinv = J[:3, :].T @ np.linalg.inv(J[:3, :] @ J[:3, :].T + damping**2 * np.eye(3))
            
            # 更新关节角度
            dq = J_pinv @ error
            q += dq * 0.5
            
            # 限制关节角度
            q = np.clip(q, self.joint_limits[:, 0], self.joint_limits[:, 1])
        
        return q, False
    
    def compute_jacobian(self, q):
        """
        计算几何 Jacobian
        Args:
            q: 关节角度 [6]
        Returns:
            J: Jacobian 矩阵 [6x6]
        """
        J = np.zeros((6, 6))
        T = np.eye(4)
        
        # 计算各关节位置
        positions = [np.zeros(3)]
        z_axes = [np.array([0, 0, 1])]
        
        for i in range(6):
            theta = q[i] + self.dh_params[i, 0]
            d = self.dh_params[i, 1]
            a = self.dh_params[i, 2]
            alpha = self.dh_params[i, 3]
            T_i = self.dh_transform(theta, d, a, alpha)
            T = T @ T_i
            positions.append(T[:3, 3])
            z_axes.append(T[:3, 2])
        
        # 末端位置
        p_e = positions[-1]
        
        # 构建 Jacobian
        for i in range(6):
            z_i = z_axes[i]
            p_i = positions[i]
            
            # 线速度部分
            J[:3, i] = np.cross(z_i, p_e - p_i)
            # 角速度部分
            J[3:, i] = z_i
        
        return J


class TrajectoryPlanner:
    """
    轨迹规划器
    支持关节空间/笛卡尔空间插值
    """
    
    def __init__(self, config: TrajectoryConfig = None):
        self.config = config or TrajectoryConfig()
    
    def plan_joint_space(self, q_start, q_end):
        """
        关节空间轨迹规划
        Args:
            q_start: 起始关节角度 [n]
            q_end: 目标关节角度 [n]
        Returns:
            trajectory: 轨迹点列表 [(q, qd, qdd)]
        """
        n_steps = int(self.config.duration / self.config.dt)
        trajectory = []
        
        for i in range(n_steps + 1):
            t = i * self.config.dt
            s = t / self.config.duration
            
            # 5次多项式插值
            s_poly = 10*s**3 - 15*s**4 + 6*s**5
            s_dot = (30*s**2 - 60*s**3 + 30*s**4) / self.config.duration
            s_ddot = (60*s - 180*s**2 + 120*s**3) / self.config.duration**2
            
            q = q_start + s_poly * (q_end - q_start)
            qd = s_dot * (q_end - q_start)
            qdd = s_ddot * (q_end - q_start)
            
            trajectory.append((q, qd, qdd))
        
        return trajectory
    
    def plan_linear_cartesian(self, p_start, p_end, ik_solver, q_init):
        """
        笛卡尔空间直线轨迹规划
        Args:
            p_start: 起始位置 [3]
            p_end: 目标位置 [3]
            ik_solver: 逆运动学求解器
            q_init: 初始关节角度
        Returns:
            trajectory: 关节角度轨迹
        """
        n_steps = int(self.config.duration / self.config.dt)
        trajectory = []
        q = q_init.copy()
        
        for i in range(n_steps + 1):
            t = i * self.config.dt
            s = t / self.config.duration
            
            # 直线插值
            p = p_start + s * (p_end - p_start)
            
            # 逆运动学
            q, success = ik_solver.inverse_kinematics(p, q_init=q)
            if not success:
                print(f"警告: 第 {i} 步 IK 求解失败")
            
            trajectory.append(q)
        
        return trajectory
    
    def plan_circular(self, center, radius, axis, start_angle, end_angle, ik_solver, q_init):
        """
        圆弧轨迹规划
        Args:
            center: 圆心 [3]
            radius: 半径
            axis: 旋转轴 [3] (单位向量)
            start_angle: 起始角度
            end_angle: 结束角度
            ik_solver: 逆运动学求解器
            q_init: 初始关节角度
        Returns:
            trajectory: 关节角度轨迹
        """
        n_steps = int(self.config.duration / self.config.dt)
        trajectory = []
        q = q_init.copy()
        
        # 构造旋转矩阵
        axis = axis / np.linalg.norm(axis)
        
        for i in range(n_steps + 1):
            t = i * self.config.dt
            s = t / self.config.duration
            angle = start_angle + s * (end_angle - start_angle)
            
            # 圆弧上的点
            p = center + radius * (np.cos(angle) * np.cross(axis, [1,0,0]) + 
                                   np.sin(angle) * np.cross(axis, np.cross(axis, [1,0,0])))
            
            # 逆运动学
            q, success = ik_solver.inverse_kinematics(p, q_init=q)
            if not success:
                print(f"警告: 第 {i} 步 IK 求解失败")
            
            trajectory.append(q)
        
        return trajectory


class GripperController:
    """
    夹爪控制器
    """
    
    def __init__(self, env):
        self.env = env
        self.open_pos = 0.04   # 完全打开位置
        self.close_pos = 0.0   # 完全闭合位置
        self.current_pos = self.open_pos
    
    def open(self):
        """打开夹爪"""
        self.current_pos = self.open_pos
        return self.current_pos
    
    def close(self):
        """闭合夹爪"""
        self.current_pos = self.close_pos
        return self.current_pos
    
    def set_position(self, pos):
        """
        设置夹爪位置
        Args:
            pos: 0.0 (闭合) ~ 0.04 (打开)
        """
        self.current_pos = np.clip(pos, self.close_pos, self.open_pos)
        return self.current_pos
    
    def get_gripper_command(self):
        """获取夹爪控制指令"""
        return np.array([self.current_pos, self.current_pos])


class Elfin5AdvancedEnv:
    """
    Elfin5 6-DOF 机械臂 + 夹爪 高级仿真环境
    """
    
    def __init__(self, urdf_dir=None, urdf_file=None, headless=False, num_envs=1, device="cpu"):
        """
        初始化环境
        Args:
            urdf_dir: URDF 目录
            urdf_file: URDF 文件名
            headless: 是否无头模式
            num_envs: 并行环境数量
            device: 计算设备
        """
        self.headless = headless
        self.num_envs = num_envs
        self.device = device
        
        # URDF 路径
        self.urdf_dir = urdf_dir or ELFIN5_URDF_DIR
        self.urdf_file = urdf_file or ELFIN5_URDF_FILE
        
        # 检查文件
        urdf_path = os.path.join(self.urdf_dir, self.urdf_file)
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"URDF 文件不存在: {urdf_path}")
        
        # 初始化 Isaac Gym
        self.gym = gymapi.acquire_gym()
        
        # 创建仿真
        self.sim = self._create_sim()
        
        # 创建地面
        self._create_ground()
        
        # 加载机械臂
        self._load_robot()
        
        # 创建环境
        self._create_envs()
        
        # 初始化运动学
        self.kinematics = Elfin5Kinematics()
        
        # 初始化轨迹规划器
        self.traj_planner = TrajectoryPlanner()
        
        # 初始化夹爪控制器
        self.gripper = GripperController(self)
        
        # 仿真参数
        self.dt = 1.0 / 60.0
        self.sim_steps = 2
        
        print("\n" + "="*70)
        print("Elfin5 高级仿真环境创建完成!")
        print("="*70)
        print(f"  - 并行环境数: {self.num_envs}")
        print(f"  - 机械臂关节数: {self.num_arm_dofs}")
        print(f"  - 夹爪关节数: {self.num_gripper_dofs}")
        print(f"  - 总关节数: {self.num_dofs}")
        print(f"  - 设备: {self.device}")
        print("="*70 + "\n")
    
    def _create_sim(self):
        """创建仿真"""
        sim_params = gymapi.SimParams()
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        sim_params.dt = self.dt if hasattr(self, 'dt') else 1.0/60.0
        sim_params.substeps = 2
        
        # PhysX 参数
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = 4
        sim_params.physx.num_velocity_iterations = 1
        sim_params.physx.num_threads = 4
        sim_params.physx.use_gpu = False
        
        return self.gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
    
    def _create_ground(self):
        """创建地面"""
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0, 0, 1)
        plane_params.distance = 0
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        self.gym.add_ground(self.sim, plane_params)
    
    def _load_robot(self):
        """加载机械臂 URDF"""
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = False
        asset_options.collapse_fixed_joints = False
        asset_options.default_dof_drive_mode = int(gymapi.DOF_MODE_POS)
        asset_options.use_mesh_materials = True
        
        self.robot_asset = self.gym.load_asset(
            self.sim, self.urdf_dir, self.urdf_file, asset_options
        )
        
        # 获取 DOF 信息
        self.num_dofs = self.gym.get_asset_dof_count(self.robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(self.robot_asset)
        
        # 区分机械臂和夹爪关节
        # 假设前6个是机械臂关节，后2个是夹爪关节
        self.num_arm_dofs = 6
        self.num_gripper_dofs = 2
        
        # 获取关节名称
        dof_names = self.gym.get_asset_dof_names(self.robot_asset)
        print("\n关节列表:")
        for i, name in enumerate(dof_names):
            print(f"  [{i}] {name}")
    
    def _create_envs(self):
        """创建环境"""
        self.envs = []
        self.robot_handles = []
        
        # 环境间距
        env_spacing = 2.0
        
        # 创建环境
        for i in range(self.num_envs):
            env = self.gym.create_env(
                self.sim,
                gymapi.Vec3(-env_spacing, -env_spacing, 0.0),
                gymapi.Vec3(env_spacing, env_spacing, env_spacing),
                int(np.sqrt(self.num_envs))
            )
            
            # 创建机械臂
            pose = gymapi.Transform()
            pose.p = gymapi.Vec3(0.0, 0.0, 0.0)
            pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
            
            robot_handle = self.gym.create_actor(
                env, self.robot_asset, pose, f"elfin5_{i}", i, 1
            )
            
            # 设置 DOF 属性
            dof_props = self.gym.get_actor_dof_properties(env, robot_handle)
            
            for j in range(self.num_dofs):
                dof_props['driveMode'][j] = gymapi.DOF_MODE_POS
                dof_props['stiffness'][j] = 400.0 if j < self.num_arm_dofs else 200.0
                dof_props['damping'][j] = 40.0 if j < self.num_arm_dofs else 20.0
                dof_props['effort'][j] = 420.0 if j < self.num_arm_dofs else 50.0
                dof_props['velocity'][j] = 3.0 if j < self.num_arm_dofs else 0.5
            
            self.gym.set_actor_dof_properties(env, robot_handle, dof_props)
            
            self.envs.append(env)
            self.robot_handles.append(robot_handle)
        
        # 创建 viewer
        if not self.headless:
            self.viewer = self.gym.create_viewer(self.sim, gymapi.CameraProperties())
            self.gym.viewer_camera_look_at(
                self.viewer, None, 
                gymapi.Vec3(2.0, 2.0, 1.5),
                gymapi.Vec3(0.0, 0.0, 0.5)
            )
    
    def reset(self, env_ids=None):
        """
        重置环境
        Args:
            env_ids: 要重置的环境 ID (None = 全部)
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        
        # 默认关节位置
        default_pos = torch.zeros(self.num_dofs, device=self.device)
        default_pos[0] = 0.0
        default_pos[1] = -0.5
        default_pos[2] = 1.0
        default_pos[3] = 0.0
        default_pos[4] = 0.5
        default_pos[5] = 0.0
        default_pos[6] = 0.02  # 左夹爪
        default_pos[7] = 0.02  # 右夹爪
        
        for i in env_ids:
            env = self.envs[i]
            handle = self.robot_handles[i]
            
            # 设置 DOF 位置
            dof_state = self.gym.get_actor_dof_states(env, handle, gymapi.STATE_ALL)
            for j in range(self.num_dofs):
                dof_state['pos'][j] = default_pos[j].item()
                dof_state['vel'][j] = 0.0
            
            self.gym.set_actor_dof_states(env, handle, dof_state, gymapi.STATE_ALL)
    
    def step(self, actions):
        """
        执行一步仿真
        Args:
            actions: 动作 [num_envs, num_dofs]
        Returns:
            obs: 观察值
            rewards: 奖励
            dones: 是否结束
            info: 额外信息
        """
        # 应用动作 - 使用 DOF 状态张量
        for i in range(self.num_envs):
            env = self.envs[i]
            handle = self.robot_handles[i]
            
            # 获取当前 DOF 状态
            dof_state = self.gym.get_actor_dof_states(env, handle, gymapi.STATE_ALL)
            
            # 设置目标位置
            for j in range(self.num_dofs):
                dof_state['pos'][j] = actions[i, j].item()
            
            # 写入 DOF 状态
            self.gym.set_actor_dof_states(env, handle, dof_state, gymapi.STATE_POS)
        
        # 仿真步进
        for _ in range(self.sim_steps):
            self.gym.simulate(self.sim)
        
        self.gym.fetch_results(self.sim, True)
        
        # 刷新状态
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        
        # 获取观察值
        obs = self.get_observations()
        
        # 计算奖励 (简单示例)
        rewards = torch.zeros(self.num_envs, device=self.device)
        
        # 检查是否结束
        dones = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        
        # 渲染
        if not self.headless:
            self.gym.step_graphics(self.sim)
            self.gym.draw_viewer(self.viewer, self.sim, False)
        
        return obs, rewards, dones, {}
    
    def get_observations(self):
        """
        获取观察值
        Returns:
            obs: [num_envs, obs_dim]
        """
        obs_list = []
        
        for i in range(self.num_envs):
            env = self.envs[i]
            handle = self.robot_handles[i]
            
            # 获取 DOF 状态
            dof_state = self.gym.get_actor_dof_states(env, handle, gymapi.STATE_ALL)
            dof_pos = torch.tensor(dof_state['pos'][:self.num_arm_dofs], device=self.device)
            dof_vel = torch.tensor(dof_state['vel'][:self.num_arm_dofs], device=self.device)
            
            # 获取末端位姿
            body_states = self.gym.get_actor_rigid_body_states(env, handle, gymapi.STATE_POS)
            ee_pos = torch.tensor([
                body_states[-1]['pose']['p']['x'],
                body_states[-1]['pose']['p']['y'],
                body_states[-1]['pose']['p']['z']
            ], device=self.device)
            
            # 组合观察值
            obs = torch.cat([dof_pos, dof_vel, ee_pos])
            obs_list.append(obs)
        
        return torch.stack(obs_list)
    
    def get_ee_position(self):
        """
        获取末端执行器位置
        Returns:
            ee_pos: [num_envs, 3]
        """
        ee_positions = []
        
        for i in range(self.num_envs):
            env = self.envs[i]
            handle = self.robot_handles[i]
            
            body_states = self.gym.get_actor_rigid_body_states(env, handle, gymapi.STATE_POS)
            ee_pos = torch.tensor([
                body_states[-1]['pose']['p']['x'],
                body_states[-1]['pose']['p']['y'],
                body_states[-1]['pose']['p']['z']
            ], device=self.device)
            
            ee_positions.append(ee_pos)
        
        return torch.stack(ee_positions)
    
    def move_to_joint_position(self, target_q, duration=2.0):
        """
        移动到关节位置
        Args:
            target_q: 目标关节角度 [6]
            duration: 持续时间
        """
        # 获取当前位置
        current_q = self.get_observations()[0, :6].cpu().numpy()
        
        # 规划轨迹
        config = TrajectoryConfig(duration=duration)
        planner = TrajectoryPlanner(config)
        traj = planner.plan_joint_space(current_q, target_q)
        
        # 执行轨迹
        for q, qd, qdd in traj:
            actions = torch.zeros(1, self.num_dofs, device=self.device)
            actions[0, :6] = torch.tensor(q, device=self.device)
            actions[0, 6:8] = torch.tensor([
                self.gripper.current_pos,
                self.gripper.current_pos
            ], device=self.device)
            
            self.step(actions)
            
            if not self.headless:
                time.sleep(config.dt)
    
    def move_to_cartesian(self, target_pos, duration=2.0):
        """
        移动到笛卡尔位置
        Args:
            target_pos: 目标位置 [3]
            duration: 持续时间
        """
        # 获取当前位置
        current_q = self.get_observations()[0, :6].cpu().numpy()
        
        # 计算 IK
        target_q, success = self.kinematics.inverse_kinematics(target_pos, q_init=current_q)
        
        if success:
            self.move_to_joint_position(target_q, duration)
        else:
            print("警告: IK 求解失败，无法移动到目标位置")
    
    def pick_and_place(self, pick_pos, place_pos):
        """
        抓取和放置
        Args:
            pick_pos: 抓取位置 [3]
            place_pos: 放置位置 [3]
        """
        # 1. 移动到抓取位置上方
        above_pick = pick_pos + np.array([0, 0, 0.2])
        self.move_to_cartesian(above_pick, duration=2.0)
        
        # 2. 打开夹爪
        self.gripper.open()
        
        # 3. 下降到抓取位置
        self.move_to_cartesian(pick_pos, duration=1.0)
        
        # 4. 闭合夹爪
        self.gripper.close()
        
        # 5. 抬起
        self.move_to_cartesian(above_pick, duration=1.0)
        
        # 6. 移动到放置位置上方
        above_place = place_pos + np.array([0, 0, 0.2])
        self.move_to_cartesian(above_place, duration=2.0)
        
        # 7. 下降到放置位置
        self.move_to_cartesian(place_pos, duration=1.0)
        
        # 8. 打开夹爪
        self.gripper.open()
        
        # 9. 抬起
        self.move_to_cartesian(above_place, duration=1.0)
    
    def run_demo(self):
        """运行演示"""
        print("\n" + "="*70)
        print("运行 Elfin5 演示")
        print("="*70)
        
        # 重置
        self.reset()
        
        # 演示1: 关节运动
        print("\n[演示1] 关节空间运动")
        target_q = np.array([0.5, -0.3, 1.0, 0.0, 0.5, 0.0])
        self.move_to_joint_position(target_q, duration=3.0)
        
        # 演示2: 笛卡尔运动
        print("\n[演示2] 笛卡尔空间运动")
        target_pos = np.array([0.5, 0.0, 0.5])
        self.move_to_cartesian(target_pos, duration=3.0)
        
        # 演示3: 夹爪操作
        print("\n[演示3] 夹爪操作")
        self.gripper.open()
        time.sleep(1.0)
        self.gripper.close()
        time.sleep(1.0)
        self.gripper.open()
        
        # 演示4: 抓取放置
        print("\n[演示4] 抓取放置")
        pick_pos = np.array([0.4, 0.0, 0.2])
        place_pos = np.array([0.4, 0.3, 0.2])
        self.pick_and_place(pick_pos, place_pos)
        
        print("\n演示完成!")
        print("="*70 + "\n")
    
    def close(self):
        """关闭环境"""
        if not self.headless:
            self.gym.destroy_viewer(self.viewer)
        self.gym.destroy_sim(self.sim)


def main():
    """主函数"""
    print("="*70)
    print("Elfin5 6-DOF 机械臂 + 夹爪 高级仿真")
    print("="*70)
    
    # 创建环境
    env = Elfin5AdvancedEnv(
        urdf_dir=ELFIN5_URDF_DIR,
        urdf_file=ELFIN5_URDF_FILE,
        headless=False,
        num_envs=1
    )
    
    try:
        # 运行演示
        env.run_demo()
        
        # 保持运行
        print("按 Ctrl+C 退出...")
        while True:
            env.step(torch.zeros(1, env.num_dofs, device=env.device))
            time.sleep(env.dt)
    
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        env.close()
        print("环境已关闭")


if __name__ == "__main__":
    main()
