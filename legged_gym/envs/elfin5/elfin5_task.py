#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elfin5 机械臂 RL 任务
用于训练抓取、装配等操作技能
"""

import numpy as np
import torch
from torch import Tensor
from typing import Tuple

from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_rotate, quat_apply, quat_conjugate

from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.terrain import Terrain
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi


class Elfin5Task(BaseTask):
    """
    Elfin5 机械臂强化学习任务
    
    目标: 控制机械臂末端到达目标位置并执行抓取
    
    观察空间:
        - 关节位置 (6)
        - 关节速度 (6)
        - 末端位置 (3)
        共 15 维
    
    动作空间:
        - 关节位置目标 (6)
        - 夹爪开合 (2)
        共 8 维
    
    奖励:
        - 位置跟踪奖励
        - 姿态跟踪奖励
        - 动作平滑奖励
        - 关节限制惩罚
        - 存活奖励
    """
    
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        self.cfg = cfg
        self.sim_params = sim_params
        self.physics_engine = physics_engine
        self.sim_device = sim_device
        self.headless = headless
        
        # 设备
        self.device = sim_device
        
        # 环境数量
        self.num_envs = cfg.env.num_envs
        
        # 观察/动作维度
        self.num_obs = cfg.env.num_observations
        self.num_privileged_obs = cfg.env.num_privileged_obs
        self.num_actions = cfg.env.num_actions
        
        # 机械臂参数
        self.num_arm_dofs = 6
        self.num_gripper_dofs = 2
        self.num_total_dofs = 8
        
        # 时间参数
        self.dt = self.sim_params.dt
        self.episode_length_s = cfg.env.episode_length_s
        self.max_episode_length = int(self.episode_length_s / self.dt)
        
        # 初始化父类
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        
        # 初始化状态
        self._init_buffers()
        self._prepare_reward_function()
        
        print(f"\nElfin5Task 初始化完成:")
        print(f"  - 环境数: {self.num_envs}")
        print(f"  - 观察维度: {self.num_obs}")
        print(f"  - 动作维度: {self.num_actions}")
        print(f"  - 最大回合长度: {self.max_episode_length}")
    
    def _init_buffers(self):
        """初始化缓冲区"""
        # 关节状态
        self.dof_pos = torch.zeros(self.num_envs, self.num_total_dofs, 
                                   dtype=torch.float, device=self.device)
        self.dof_vel = torch.zeros(self.num_envs, self.num_total_dofs,
                                   dtype=torch.float, device=self.device)
        self.dof_force = torch.zeros(self.num_envs, self.num_total_dofs,
                                     dtype=torch.float, device=self.device)
        
        # 动作
        self.actions = torch.zeros(self.num_envs, self.num_actions,
                                   dtype=torch.float, device=self.device)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions,
                                        dtype=torch.float, device=self.device)
        
        # 末端执行器
        self.ee_pos = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.ee_rot = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device)
        
        # 目标
        self.target_pos = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.target_rot = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device)
        
        # 奖励
        self.rew_buf = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.time_out_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        
        # 默认关节位置
        self.default_dof_pos = torch.zeros(self.num_total_dofs, dtype=torch.float, device=self.device)
        default_angles = self.cfg.init_state.default_joint_angles
        self.default_dof_pos[0] = default_angles['elfin_joint1']
        self.default_dof_pos[1] = default_angles['elfin_joint2']
        self.default_dof_pos[2] = default_angles['elfin_joint3']
        self.default_dof_pos[3] = default_angles['elfin_joint4']
        self.default_dof_pos[4] = default_angles['elfin_joint5']
        self.default_dof_pos[5] = default_angles['elfin_joint6']
        self.default_dof_pos[6] = default_angles['gripper_left_joint']
        self.default_dof_pos[7] = default_angles['gripper_right_joint']
        
        # 关节限制
        self.dof_pos_limits = torch.zeros(self.num_total_dofs, 2, dtype=torch.float, device=self.device)
        self.dof_pos_limits[0] = torch.tensor([-3.14, 3.14])
        self.dof_pos_limits[1] = torch.tensor([-2.35, 2.35])
        self.dof_pos_limits[2] = torch.tensor([-2.61, 2.61])
        self.dof_pos_limits[3] = torch.tensor([-3.14, 3.14])
        self.dof_pos_limits[4] = torch.tensor([-2.56, 2.56])
        self.dof_pos_limits[5] = torch.tensor([-3.14, 3.14])
        self.dof_pos_limits[6] = torch.tensor([0.0, 0.04])
        self.dof_pos_limits[7] = torch.tensor([0.0, 0.04])
        
        # 命令范围
        self.command_ranges = {
            'pos_x': self.cfg.commands.ranges.pos_x,
            'pos_y': self.cfg.commands.ranges.pos_y,
            'pos_z': self.cfg.commands.ranges.pos_z,
        }
    
    def _prepare_reward_function(self):
        """准备奖励函数"""
        from collections import namedtuple
        RewardTerm = namedtuple('RewardTerm', ['name', 'scale', 'func'])
        
        self.reward_terms = [
            RewardTerm('tracking_pos', self.cfg.rewards.scales.tracking_pos, self._reward_tracking_pos),
            RewardTerm('tracking_rot', self.cfg.rewards.scales.tracking_rot, self._reward_tracking_rot),
            RewardTerm('action_rate', self.cfg.rewards.scales.action_rate, self._reward_action_rate),
            RewardTerm('joint_limits', self.cfg.rewards.scales.joint_limits, self._reward_joint_limits),
            RewardTerm('gripper', self.cfg.rewards.scales.gripper, self._reward_gripper),
            RewardTerm('alive', self.cfg.rewards.scales.alive, self._reward_alive),
        ]
    
    def create_sim(self):
        """创建仿真"""
        self.up_axis_idx = 2  # z轴向上
        self.sim = self.gym.create_sim(
            self.sim_device_id, self.graphics_device_id,
            self.physics_engine, self.sim_params
        )
        
        # 创建地面
        self._create_ground_plane()
        
        # 创建环境
        self._create_envs()
    
    def _create_ground_plane(self):
        """创建地面"""
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        self.gym.add_ground(self.sim, plane_params)
    
    def _create_envs(self):
        """创建环境"""
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=self.cfg.asset.root)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)
        
        # 加载资产
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = False
        asset_options.collapse_fixed_joints = False
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        
        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        
        # 获取 DOF 数量
        self.num_dofs = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        
        # 创建环境
        env_spacing = self.cfg.env.env_spacing
        env_lower = gymapi.Vec3(-env_spacing, -env_spacing, 0.0)
        env_upper = gymapi.Vec3(env_spacing, env_spacing, env_spacing)
        
        self.envs = []
        self.actor_handles = []
        
        for i in range(self.num_envs):
            env = self.gym.create_env(self.sim, env_lower, env_upper, 
                                      int(np.sqrt(self.num_envs)))
            
            # 创建机器人
            start_pose = gymapi.Transform()
            start_pose.p = gymapi.Vec3(0.0, 0.0, 0.0)
            start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
            
            actor_handle = self.gym.create_actor(
                env, robot_asset, start_pose, f"elfin5_{i}", i, 1
            )
            
            # 设置 DOF 属性
            dof_props = self.gym.get_actor_dof_properties(env, actor_handle)
            for j in range(self.num_dofs):
                dof_props['driveMode'][j] = gymapi.DOF_MODE_POS
                if j < self.num_arm_dofs:
                    dof_props['stiffness'][j] = self.cfg.control.stiffness['joint']
                    dof_props['damping'][j] = self.cfg.control.damping['joint']
                else:
                    dof_props['stiffness'][j] = self.cfg.control.stiffness['gripper']
                    dof_props['damping'][j] = self.cfg.control.damping['gripper']
            
            self.gym.set_actor_dof_properties(env, actor_handle, dof_props)
            
            self.envs.append(env)
            self.actor_handles.append(actor_handle)
        
        # 创建 viewer
        if not self.headless:
            self.viewer = self.gym.create_viewer(self.sim, gymapi.CameraProperties())
            self.gym.viewer_camera_look_at(
                self.viewer, None,
                gymapi.Vec3(2.0, 2.0, 1.5),
                gymapi.Vec3(0.0, 0.0, 0.5)
            )
    
    def reset_idx(self, env_ids):
        """重置指定环境"""
        if len(env_ids) == 0:
            return
        
        # 重置关节位置
        self.dof_pos[env_ids] = self.default_dof_pos.clone()
        self.dof_vel[env_ids] = 0.0
        
        # 设置新的目标
        self.target_pos[env_ids, 0] = torch.rand(len(env_ids), device=self.device) * \
                                       (self.command_ranges['pos_x'][1] - self.command_ranges['pos_x'][0]) + \
                                       self.command_ranges['pos_x'][0]
        self.target_pos[env_ids, 1] = torch.rand(len(env_ids), device=self.device) * \
                                       (self.command_ranges['pos_y'][1] - self.command_ranges['pos_y'][0]) + \
                                       self.command_ranges['pos_y'][0]
        self.target_pos[env_ids, 2] = torch.rand(len(env_ids), device=self.device) * \
                                       (self.command_ranges['pos_z'][1] - self.command_ranges['pos_z'][0]) + \
                                       self.command_ranges['pos_z'][0]
        
        # 重置回合长度
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = False
    
    def step(self, actions: Tensor) -> Tuple[Tensor, Tensor, Tensor, dict]:
        """
        执行一步仿真
        Args:
            actions: 动作 [num_envs, num_actions]
        Returns:
            obs, rewards, dones, info
        """
        # 保存上一帧动作
        self.last_actions[:] = self.actions[:]
        self.actions[:] = actions.clone()
        
        # 应用动作
        self._apply_actions()
        
        # 仿真步进
        for _ in range(self.cfg.control.decimation):
            self.gym.simulate(self.sim)
        
        self.gym.fetch_results(self.sim, True)
        
        # 刷新状态
        self._refresh_state()
        
        # 计算奖励
        self.rew_buf[:] = 0.0
        for term in self.reward_terms:
            self.rew_buf += term.scale * term.func()
        
        # 检查是否结束
        self.reset_buf[:] = False
        self.time_out_buf[:] = self.episode_length_buf >= self.max_episode_length
        self.reset_buf |= self.time_out_buf
        
        # 检查关节限制
        joint_violation = (self.dof_pos[:, :6] < self.dof_pos_limits[:6, 0]).any(dim=1) | \
                         (self.dof_pos[:, :6] > self.dof_pos_limits[:6, 1]).any(dim=1)
        self.reset_buf |= joint_violation
        
        # 增加回合长度
        self.episode_length_buf += 1
        
        # 重置需要重置的环境
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        
        # 获取观察值
        obs = self.get_observations()
        privileged_obs = self.get_privileged_observations()
        
        return obs, privileged_obs, self.rew_buf, self.reset_buf, self.time_out_buf, {}
    
    def _apply_actions(self):
        """应用动作到仿真"""
        # 动作缩放
        action_scale = self.cfg.control.action_scale
        
        for i in range(self.num_envs):
            env = self.envs[i]
            handle = self.actor_handles[i]
            
            for j in range(self.num_total_dofs):
                if j < self.num_arm_dofs:
                    # 机械臂关节
                    target = self.default_dof_pos[j] + self.actions[i, j] * action_scale
                    target = torch.clamp(target, self.dof_pos_limits[j, 0], 
                                        self.dof_pos_limits[j, 1])
                else:
                    # 夹爪
                    target = self.actions[i, j].item()
                    target = torch.clamp(target, self.dof_pos_limits[j, 0],
                                        self.dof_pos_limits[j, 1])
                
                self.gym.set_actor_dof_position_target(env, handle, j, target)
    
    def _refresh_state(self):
        """刷新状态"""
        for i in range(self.num_envs):
            env = self.envs[i]
            handle = self.actor_handles[i]
            
            # 获取 DOF 状态
            dof_state = self.gym.get_actor_dof_states(env, handle, gymapi.STATE_ALL)
            self.dof_pos[i] = torch.tensor(dof_state['pos'][:self.num_total_dofs], 
                                           device=self.device)
            self.dof_vel[i] = torch.tensor(dof_state['vel'][:self.num_total_dofs],
                                           device=self.device)
            
            # 获取末端位置
            body_states = self.gym.get_actor_rigid_body_states(env, handle, gymapi.STATE_POS)
            if len(body_states) > 0:
                self.ee_pos[i, 0] = body_states[-1]['pose']['p']['x']
                self.ee_pos[i, 1] = body_states[-1]['pose']['p']['y']
                self.ee_pos[i, 2] = body_states[-1]['pose']['p']['z']
    
    def get_observations(self):
        """获取观察值"""
        obs = torch.cat([
            self.dof_pos[:, :self.num_arm_dofs],  # 6
            self.dof_vel[:, :self.num_arm_dofs],  # 6
            self.ee_pos,                           # 3
        ], dim=-1)
        return obs
    
    def get_privileged_observations(self):
        """获取特权观察值"""
        # 计算误差
        pos_error = self.target_pos - self.ee_pos
        
        privileged_obs = torch.cat([
            self.dof_pos[:, :self.num_arm_dofs],
            self.dof_vel[:, :self.num_arm_dofs],
            self.ee_pos,
            self.target_pos,      # 3
            pos_error,            # 3
            self.actions[:, :self.num_arm_dofs],  # 6
        ], dim=-1)
        return privileged_obs
    
    # ==================== 奖励函数 ====================
    
    def _reward_tracking_pos(self):
        """位置跟踪奖励"""
        pos_error = torch.norm(self.target_pos - self.ee_pos, dim=1)
        return torch.exp(-2.0 * pos_error)
    
    def _reward_tracking_rot(self):
        """姿态跟踪奖励 (简化)"""
        return torch.zeros(self.num_envs, device=self.device)
    
    def _reward_action_rate(self):
        """动作变化率惩罚"""
        return torch.sum(torch.square(self.actions - self.last_actions), dim=1)
    
    def _reward_joint_limits(self):
        """关节限制惩罚"""
        violation = torch.zeros(self.num_envs, device=self.device)
        for j in range(self.num_arm_dofs):
            lower_violation = torch.clamp(self.dof_pos[:, j] - self.dof_pos_limits[j, 0], max=0.0)
            upper_violation = torch.clamp(self.dof_pos_limits[j, 1] - self.dof_pos[:, j], max=0.0)
            violation += torch.abs(lower_violation) + torch.abs(upper_violation)
        return -violation
    
    def _reward_gripper(self):
        """夹爪奖励"""
        # 鼓励夹爪在合适位置
        gripper_pos = self.dof_pos[:, 6:8].mean(dim=1)
        return -torch.abs(gripper_pos - 0.02)
    
    def _reward_alive(self):
        """存活奖励"""
        return torch.ones(self.num_envs, device=self.device)
