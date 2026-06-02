from legged_gym import LEGGED_GYM_ROOT_DIR, envs
import time
from warnings import WarningMessage
import numpy as np
import os

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
from torch import Tensor
from typing import Tuple, Dict

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.math import wrap_to_pi
from legged_gym.utils.isaacgym_utils import get_euler_xyz as get_euler_xyz_in_tensor
from legged_gym.utils.helpers import class_to_dict
from .legged_robot_config import LeggedRobotCfg

class LeggedRobot(BaseTask):
    """
    腿式机器人环境基类 - 处理四足/人形机器人的仿真和训练
    
    功能说明:
    -----------
    这个类实现了腿式机器人的核心仿真逻辑，包括:
    - PD 控制器（位置/速度/力矩控制）
    - 观察值计算（本体感知信息）
    - 奖励函数（速度跟踪、姿态、能量等）
    - 域随机化（摩擦、质量、推力扰动）
    - 地形课程学习
    
    观察值组成 (默认 48 维):
    -----------
    - base_lin_vel (3): 基座线速度（本地坐标系）
    - base_ang_vel (3): 基座角速度
    - projected_gravity (3): 投影重力方向
    - commands (3): 速度指令 (vx, vy, yaw_rate)
    - dof_pos (12): 关节位置（相对于默认位置）
    - dof_vel (12): 关节速度
    - actions (12): 上一时刻动作
    
    控制模式:
    -----------
    - 'P': 位置控制（PD控制器，目标位置 = action * scale + default_pos）
    - 'V': 速度控制
    - 'T': 力矩控制
    
    子类可重写的方法:
    -----------
    - _post_physics_step_callback(): 物理步进后的回调
    - _reward_*(): 自定义奖励函数
    - _create_envs(): 自定义环境创建
    """
    
    def __init__(self, cfg: LeggedRobotCfg, sim_params, physics_engine, sim_device, headless):
        """
        初始化腿式机器人环境
        
        参数:
        -----------
        cfg : LeggedRobotCfg
            机器人配置对象
        sim_params : gymapi.SimParams
            仿真参数
        physics_engine : gymapi.SimType
            物理引擎类型
        sim_device : str
            仿真设备
        headless : bool
            是否无头模式
            
        初始化流程:
        -----------
        1. 解析配置
        2. 调用父类初始化（创建仿真）
        3. 设置相机位置
        4. 初始化缓冲区
        5. 准备奖励函数
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = False
        self.init_done = False
        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        self._prepare_reward_function()
        self.init_done = True

    def step(self, actions):
        """
        执行一步仿真（策略步进）
        
        参数:
        -----------
        actions : torch.Tensor
            神经网络输出的动作，形状 (num_envs, num_actions)
            范围通常在 [-1, 1] 之间
            
        处理流程:
        -----------
        1. 裁剪动作到安全范围
        2. 渲染画面
        3. 执行多个物理步进（decimation）
           - 计算力矩（PD控制）
           - 应用力矩到仿真
           - 步进物理仿真
           - 刷新关节状态
        4. 后处理（计算观察值、奖励、终止条件）
        5. 裁剪观察值
        
        返回:
        -----------
        obs_buf : 观察值
        privileged_obs_buf : 特权观察值（可能为 None）
        rew_buf : 奖励
        reset_buf : 重置标志
        extras : 额外信息（如回合统计）
        """
        # 裁剪动作到配置的范围
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        
        # 渲染
        self.render()
        
        # 执行多个物理步进（控制频率 < 仿真频率）
        for _ in range(self.cfg.control.decimation):
            # 计算力矩
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            # 应用力矩到仿真
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            # 步进物理仿真
            self.gym.simulate(self.sim)
            
            # 测试模式：实时同步（用于可视化）
            if self.cfg.env.test:
                elapsed_time = self.gym.get_elapsed_time(self.sim)
                sim_time = self.gym.get_sim_time(self.sim)
                if sim_time-elapsed_time>0:
                    time.sleep(sim_time-elapsed_time)
            
            # CPU 模式需要获取结果
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            # 刷新关节状态张量
            self.gym.refresh_dof_state_tensor(self.sim)
            
        # 后处理：计算观察值、奖励、终止条件
        self.post_physics_step()

        # 裁剪观察值并返回
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def post_physics_step(self):
        """
        物理步进后的处理
        
        处理流程:
        -----------
        1. 刷新状态张量（根状态、接触力）
        2. 增加回合长度计数
        3. 计算各种物理量（位置、速度、重力投影等）
        4. 执行回调
        5. 检查终止条件
        6. 计算奖励
        7. 重置需要重置的环境
        8. 执行推力扰动（域随机化）
        9. 计算观察值
        10. 保存当前状态用于下一时刻
        """
        # 刷新 GPU 状态张量
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        # 增加回合长度计数
        self.episode_length_buf += 1
        self.common_step_counter += 1

        # 准备物理量（从根状态中提取）
        self.base_pos[:] = self.root_states[:, 0:3]           # 基座位置
        self.base_quat[:] = self.root_states[:, 3:7]          # 基座姿态（四元数）
        self.rpy[:] = get_euler_xyz_in_tensor(self.base_quat[:])  # 转换为欧拉角
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])  # 线速度（本地坐标）
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13]) # 角速度（本地坐标）
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)      # 投影重力

        # 执行回调（命令重采样、地形课程等）
        self._post_physics_step_callback()

        # 计算终止条件、奖励、重置
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        
        # 推力扰动（域随机化）
        if self.cfg.domain_rand.push_robots:
            self._push_robots()

        # 计算观察值
        self.compute_observations()

        # 保存当前状态用于下一时刻的差分计算
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

    def check_termination(self):
        """
        检查环境是否需要重置
        
        终止条件:
        -----------
        1. 接触力条件：终止接触部位受到较大力
        2. 姿态条件：俯仰角 > 1.0 rad 或横滚角 > 0.8 rad（机器人摔倒）
        3. 超时条件：回合长度超过最大限制
        """
        # 接触力条件：终止接触部位的力超过阈值
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1., dim=1)
        # 姿态条件：俯仰或横滚角度过大
        self.reset_buf |= torch.logical_or(torch.abs(self.rpy[:,1])>1.0, torch.abs(self.rpy[:,0])>0.8)
        # 超时条件
        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= self.time_out_buf

    def reset_idx(self, env_ids):
        """
        重置指定的环境
        
        参数:
        -----------
        env_ids : torch.Tensor
            需要重置的环境 ID 列表
            
        重置流程:
        -----------
        1. 重置关节状态
        2. 重置根状态（位置和姿态）
        3. 重新采样命令
        4. 重置缓冲区
        5. 记录回合统计信息
        """
        if len(env_ids) == 0:
            return
        
        # 重置机器人状态
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)

        # 重新采样命令
        self._resample_commands(env_ids)

        # 重置缓冲区
        self.actions[env_ids] = 0.
        self.last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        
        # 填充额外信息（回合统计）
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        # 发送超时信息给算法
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
    
    def compute_reward(self):
        """
        计算奖励
        
        处理流程:
        -----------
        1. 遍历所有奖励函数（在 _prepare_reward_function 中准备）
        2. 每个奖励项乘以对应的缩放系数
        3. 累加到总奖励
        4. 记录每个奖励项的累计值（用于统计）
        5. 可选：裁剪负奖励为 0
        6. 添加终止奖励
        """
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        # 如果只允许正奖励，裁剪负值
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)

        # 添加终止奖励（在裁剪后）
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
    
    def compute_observations(self):
        """
        计算观察值
        
        观察值组成:
        -----------
        - 线速度 (3) * 缩放
        - 角速度 (3) * 缩放
        - 投影重力 (3)
        - 命令 (3) * 缩放
        - 关节位置偏差 (num_actions) * 缩放
        - 关节速度 (num_actions) * 缩放
        - 上一时刻动作 (num_actions)
        
        可选:
        - 添加观测噪声
        - 添加地形感知信息
        """
        self.obs_buf = torch.cat((
            self.base_lin_vel * self.obs_scales.lin_vel,
            self.base_ang_vel  * self.obs_scales.ang_vel,
            self.projected_gravity,
            self.commands[:, :3] * self.commands_scale,
            (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
            self.dof_vel * self.obs_scales.dof_vel,
            self.actions
        ), dim=-1)
        
        # 如果需要，添加观测噪声
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

    def create_sim(self):
        """
        创建仿真世界、地形和环境
        
        流程:
        -----------
        1. 创建仿真实例
        2. 创建地面/地形
        3. 创建环境（加载机器人 URDF）
        """
        self.up_axis_idx = 2  # 2 表示 Z 轴向上，1 表示 Y 轴向上
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        self._create_ground_plane()
        self._create_envs()

    def set_camera(self, position, lookat):
        """
        设置相机位置和朝向
        
        参数:
        -----------
        position : list
            相机位置 [x, y, z]
        lookat : list
            相机朝向点 [x, y, z]
        """
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    #------------- 回调函数 --------------
    def _process_rigid_shape_props(self, props, env_id):
        """
        处理刚体形状属性回调（用于域随机化）
        
        参数:
        -----------
        props : List[gymapi.RigidShapeProperties]
            每个形状的属性列表
        env_id : int
            环境 ID
            
        功能:
        -----------
        随机化摩擦系数，为每个环境分配不同的摩擦值
        """
        if self.cfg.domain_rand.randomize_friction:
            if env_id==0:
                # 准备摩擦随机化（使用桶方法）
                friction_range = self.cfg.domain_rand.friction_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                friction_buckets = torch_rand_float(friction_range[0], friction_range[1], (num_buckets,1), device='cpu')
                self.friction_coeffs = friction_buckets[bucket_ids]

            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]
        return props

    def _process_dof_props(self, props, env_id):
        """
        处理自由度属性回调
        
        参数:
        -----------
        props : numpy.array
            每个 DOF 的属性数组
        env_id : int
            环境 ID
            
        功能:
        -----------
        存储位置、速度和力矩限制，并应用软限制
        """
        if env_id==0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()
                # 应用软限制（缩小限制范围以避免边界问题）
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        return props

    def _process_rigid_body_props(self, props, env_id):
        """
        处理刚体属性回调（用于质量随机化）
        
        参数:
        -----------
        props : list
            刚体属性列表
        env_id : int
            环境 ID
            
        功能:
        -----------
        随机化基座质量
        """
        if self.cfg.domain_rand.randomize_base_mass:
            rng = self.cfg.domain_rand.added_mass_range
            props[0].mass += np.random.uniform(rng[0], rng[1])
        return props
    
    def _post_physics_step_callback(self):
        """
        物理步进后的回调函数
        
        功能:
        -----------
        1. 定期重新采样命令
        2. 如果启用了航向命令，计算角速度指令
        """
        # 定期重新采样命令
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt)==0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)
        
        # 航向命令模式：从航向误差计算角速度指令
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 3] - heading), -1., 1.)

    def _resample_commands(self, env_ids):
        """
        随机采样新命令
        
        参数:
        -----------
        env_ids : torch.Tensor
            需要新命令的环境 ID
            
        命令组成:
        -----------
        - commands[:, 0]: X 方向线速度
        - commands[:, 1]: Y 方向线速度
        - commands[:, 2]: 偏航角速度（或航向）
        - commands[:, 3]: 航向（如果启用航向命令）
        """
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)

        # 将小的命令置零（死区）
        self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)

    def _compute_torques(self, actions):
        """
        根据动作计算力矩
        
        参数:
        -----------
        actions : torch.Tensor
            策略输出的动作
            
        控制模式:
        -----------
        - 'P' (位置控制): torque = kp * (target_pos - pos) - kd * vel
        - 'V' (速度控制): torque = kp * (target_vel - vel) - kd * acc
        - 'T' (力矩控制): torque = action * scale
        
        返回:
        -----------
        torques : torch.Tensor
            裁剪后的力矩值
        """
        # 缩放动作
        actions_scaled = actions * self.cfg.control.action_scale
        control_type = self.cfg.control.control_type
        
        if control_type=="P":
            # PD 位置控制
            torques = self.p_gains*(actions_scaled + self.default_dof_pos - self.dof_pos) - self.d_gains*self.dof_vel
        elif control_type=="V":
            # PD 速度控制
            torques = self.p_gains*(actions_scaled - self.dof_vel) - self.d_gains*(self.dof_vel - self.last_dof_vel)/self.sim_params.dt
        elif control_type=="T":
            # 直接力矩控制
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")
            
        # 裁剪到力矩限制
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _reset_dofs(self, env_ids):
        """
        重置指定环境的关节状态
        
        参数:
        -----------
        env_ids : torch.Tensor
            需要重置的环境 ID
            
        重置策略:
        -----------
        - 位置：默认位置的 0.5~1.5 倍（随机）
        - 速度：设为 0
        """
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof), device=self.device)
        self.dof_vel[env_ids] = 0.

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
                                              
    def _reset_root_states(self, env_ids):
        """
        重置指定环境的根状态（基座位置和姿态）
        
        参数:
        -----------
        env_ids : torch.Tensor
            需要重置的环境 ID
            
        重置策略:
        -----------
        - 位置：基于环境原点，XY 方向添加随机偏移
        - 速度：随机 [-0.5, 0.5] m/s 和 rad/s
        """
        # 基座位置
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device)
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            
        # 基座速度
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device)
        
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _push_robots(self):
        """
        随机推力扰动（域随机化）
        
        功能:
        -----------
        定期给机器人施加随机速度扰动，模拟外部干扰
        """
        env_ids = torch.arange(self.num_envs, device=self.device)
        push_env_ids = env_ids[self.episode_length_buf[env_ids] % int(self.cfg.domain_rand.push_interval) == 0]
        if len(push_env_ids) == 0:
            return
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.root_states[:, 7:9] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 2), device=self.device)
        
        env_ids_int32 = push_env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                    gymtorch.unwrap_tensor(self.root_states),
                                                    gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def update_command_curriculum(self, env_ids):
        """
        更新命令课程（逐渐增加难度）
        
        参数:
        -----------
        env_ids : torch.Tensor
            被重置的环境 ID
            
        策略:
        -----------
        如果跟踪奖励超过最大值的 80%，增加命令范围
        """
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["tracking_lin_vel"]:
            self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.5, -self.cfg.commands.max_curriculum, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.5, 0., self.cfg.commands.max_curriculum)

    def _get_noise_scale_vec(self, cfg):
        """
        获取观测噪声缩放向量
        
        参数:
        -----------
        cfg : LeggedRobotCfg
            配置对象
            
        返回:
        -----------
        noise_vec : torch.Tensor
            各观察值维度的噪声缩放
            
        注意:
        -----------
        必须与观察值结构匹配
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        
        noise_vec[:3] = noise_scales.lin_vel * noise_level * self.obs_scales.lin_vel
        noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:12] = 0.  # 命令不添加噪声
        noise_vec[12:12+self.num_actions] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[12+self.num_actions:12+2*self.num_actions] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[12+2*self.num_actions:12+3*self.num_actions] = 0.  # 上一动作不添加噪声

        return noise_vec

    #----------------------------------------
    def _init_buffers(self):
        """
        初始化仿真状态和处理量的 PyTorch 张量
        
        初始化的缓冲区:
        -----------
        - root_states: 根状态（位置、姿态、速度）
        - dof_state: 关节状态（位置、速度）
        - contact_forces: 接触力
        - torques: 力矩
        - actions: 动作
        - commands: 命令
        - 各种中间计算量
        """
        # 获取 Gym GPU 状态张量
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        
        # 刷新张量
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        # 包装张量（创建 PyTorch 视图）
        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]
        self.rpy = get_euler_xyz_in_tensor(self.base_quat)
        self.base_pos = self.root_states[:self.num_envs, 0:3]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3)

        # 初始化后续使用的数据
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False)
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False)
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        # 关节位置偏移和 PD 增益
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            self.default_dof_pos[i] = angle
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

    def _prepare_reward_function(self):
        """
        准备奖励函数列表
        
        处理流程:
        -----------
        1. 移除缩放为 0 的奖励项
        2. 非零奖励乘以 dt（转换为每步奖励）
        3. 收集所有 _reward_* 方法
        4. 初始化回合累计奖励缓冲区
        """
        # 移除零缩放并乘以 dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key) 
            else:
                self.reward_scales[key] *= self.dt
                
        # 准备函数列表
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        # 回合累计奖励
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}

    def _create_ground_plane(self):
        """
        添加地面平面到仿真
        
        设置:
        -----------
        - 法向量（向上）
        - 静摩擦
        - 动摩擦
        - 弹性（restitution）
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)

    def _create_envs(self):
        """
        创建环境
        
        流程:
        -----------
        1. 加载机器人 URDF/MJCF 资源
        2. 对每个环境:
           - 创建环境
           - 调用 DOF 和刚体形状属性回调
           - 创建 Actor 并添加到环境
        3. 存储机器人不同部位的索引
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        # 资源加载选项
        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        # 加载资源
        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # 保存部位名称
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        
        # 识别脚部、惩罚接触部位、终止接触部位
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        # 基座初始状态
        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        # 获取环境原点
        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []
        
        # 创建环境
        for i in range(self.num_envs):
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)
                
            # 处理属性回调
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        # 存储脚部索引
        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        # 存储惩罚接触索引
        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])

        # 存储终止接触索引
        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

    def _get_env_origins(self):
        """
        设置环境原点
        
        在粗糙地形上，原点由地形平台定义
        否则创建一个网格布局
        """
        self.custom_origins = False
        self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
        # 创建机器人网格
        num_cols = np.floor(np.sqrt(self.num_envs))
        num_rows = np.ceil(self.num_envs / num_cols)
        xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
        spacing = self.cfg.env.env_spacing
        self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
        self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
        self.env_origins[:, 2] = 0.

    def _parse_cfg(self, cfg):
        """
        解析配置，计算派生参数
        
        计算的参数:
        -----------
        - dt: 策略时间步长 = decimation * sim_dt
        - obs_scales: 观察值缩放
        - reward_scales: 奖励缩放
        - command_ranges: 命令范围
        - max_episode_length: 最大回合长度（步数）
        - push_interval: 推力间隔（步数）
        """
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)

        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    #------------ 奖励函数 ----------------
    def _reward_lin_vel_z(self):
        """惩罚 Z 轴基座线速度（防止上下跳动）"""
        return torch.square(self.base_lin_vel[:, 2])
    
    def _reward_ang_vel_xy(self):
        """惩罚 XY 轴基座角速度（防止左右摇晃）"""
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)
    
    def _reward_orientation(self):
        """惩罚非水平基座姿态（鼓励保持直立）"""
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self):
        """惩罚基座高度偏离目标值"""
        base_height = self.root_states[:, 2]
        return torch.square(base_height - self.cfg.rewards.base_height_target)
    
    def _reward_torques(self):
        """惩罚力矩大小（能量效率）"""
        return torch.sum(torch.square(self.torques), dim=1)

    def _reward_dof_vel(self):
        """惩罚关节速度（平滑运动）"""
        return torch.sum(torch.square(self.dof_vel), dim=1)
    
    def _reward_dof_acc(self):
        """惩罚关节加速度（平滑运动）"""
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)
    
    def _reward_action_rate(self):
        """惩罚动作变化率（平滑控制）"""
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)
    
    def _reward_collision(self):
        """惩罚选定部位的碰撞"""
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _reward_termination(self):
        """终止奖励/惩罚"""
        return self.reset_buf * ~self.time_out_buf
    
    def _reward_dof_pos_limits(self):
        """惩罚关节位置接近限制"""
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.)  # 下限
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)  # 上限
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        """惩罚关节速度接近限制"""
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        """惩罚力矩接近限制"""
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    def _reward_tracking_lin_vel(self):
        """跟踪线速度命令的奖励（XY轴）"""
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)
    
    def _reward_tracking_ang_vel(self):
        """跟踪角速度命令的奖励（偏航）"""
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error/self.cfg.rewards.tracking_sigma)

    def _reward_feet_air_time(self):
        """
        奖励长时间步态（步态奖励）
        
        需要过滤接触，因为 PhysX 的接触报告在网格上不可靠
        """
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        # 只在第一次接触地面时奖励
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1)
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1  # 零命令时不奖励
        self.feet_air_time *= ~contact_filt
        return rew_airTime
    
    def _reward_stumble(self):
        """惩罚脚部撞击垂直表面"""
        return torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1)
        
    def _reward_stand_still(self):
        """惩罚零命令时的运动"""
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (torch.norm(self.commands[:, :2], dim=1) < 0.1)

    def _reward_feet_contact_forces(self):
        """惩罚高接触力"""
        return torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) - self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)
