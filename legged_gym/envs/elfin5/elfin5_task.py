from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.elfin5.elfin5_config import Elfin5Cfg
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.utils.isaacgym_utils import get_euler_xyz as get_euler_xyz_in_tensor
from legged_gym.utils.helpers import class_to_dict

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil
import torch
import numpy as np
import os


class Elfin5Robot(LeggedRobot):
    """Elfin5 机械臂抓取训练环境

    观察值 (25 维):
    -----------
    - base_ang_vel (3): 基座角速度
    - projected_gravity (3): 投影重力
    - target_ee_pos (3): 目标末端位置 (tx, ty, tz)
    - dof_pos (8): 关节位置偏差（6臂 + 2夹爪）
    - dof_vel (8): 关节速度

    特权观察值 (28 维):
    -----------
    - base_lin_vel (3): 基座线速度
    - 其余同观察值

    奖励:
    -----------
    - tracking_ee_pos: 末端执行器跟踪目标位置
    - gripper_reward: 夹爪接近物体奖励
    - alive: 存活奖励
    - dof_acc: 关节加速度惩罚
    - dof_vel: 关节速度惩罚
    - dof_pos_limits: 关节位置限制惩罚
    - torque: 力矩惩罚
    - action_rate: 动作变化率惩罚
    """

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        self.object_handles = []
        self.object_root_states = None
        self.target_ee_pos = None
        self.object_asset = None
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    def _create_envs(self):
        """重写 _create_envs，在创建每个 env 时同时添加机器人和物体"""
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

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

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)

        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []

        # 创建物体 asset
        object_asset_options = gymapi.AssetOptions()
        object_asset_options.density = 500.0
        self.object_asset = self.gym.create_box(
            self.sim, 0.04, 0.04, 0.04, object_asset_options
        )

        self.object_handles = []
        self.object_origins = []
        for i in range(self.num_envs):
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2, 1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)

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

            # 在同一个 env 中添加物体
            object_pose = gymapi.Transform()
            obj_x = self.env_origins[i, 0].item() + np.random.uniform(0.3, 0.6)
            obj_y = self.env_origins[i, 1].item() + np.random.uniform(-0.2, 0.2)
            obj_z = 0.42 + 0.02
            object_pose.p = gymapi.Vec3(obj_x, obj_y, obj_z)
            object_pose.r = gymapi.Quat(0, 0, 0, 1)
            self.object_origins.append([obj_x, obj_y, obj_z])

            object_handle = self.gym.create_actor(
                env_handle, self.object_asset, object_pose, "target_object", i, 0, 0
            )
            object_shape_props = self.gym.get_actor_rigid_shape_properties(env_handle, object_handle)
            for sp in object_shape_props:
                sp.friction = 1.0
            self.gym.set_actor_rigid_shape_properties(env_handle, object_handle, object_shape_props)
            self.gym.set_rigid_body_color(
                env_handle, object_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(0.8, 0.2, 0.2)
            )
            self.object_handles.append(object_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

    def _init_buffers(self):
        """重写 _init_buffers 以正确处理多 actor（机器人+物体）的 root_states"""
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]

        # 获取机器人的 actor index，用于从 root_states 中正确提取机器人状态
        self.robot_actor_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        for i in range(self.num_envs):
            self.robot_actor_indices[i] = self.gym.get_actor_index(
                self.envs[i], self.actor_handles[i], gymapi.DOMAIN_SIM
            )
        # 确保 tensor 在正确的 GPU 设备上
        self.robot_actor_indices = self.robot_actor_indices.to(self.device)

        # 从 root_states 中提取机器人专属状态
        self.robot_root_states = self.root_states.view(-1, 13)[self.robot_actor_indices]

        self.base_quat = self.robot_root_states[:, 3:7]
        self.rpy = get_euler_xyz_in_tensor(self.base_quat)
        self.base_pos = self.robot_root_states[:, 0:3]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3)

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
        self.last_root_vel = torch.zeros_like(self.robot_root_states[:, 7:13])
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False)
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False)
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.robot_root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.robot_root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)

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

        self._init_ee_and_object_buffers()

    def _init_ee_and_object_buffers(self):
        """初始化末端执行器和物体相关缓冲区"""
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state)

        total_bodies_per_env = self.rigid_body_states.shape[0] // self.num_envs
        self.rigid_body_states_view = self.rigid_body_states.view(self.num_envs, total_bodies_per_env, 13)

        self.ee_body_idx = self.gym.find_actor_rigid_body_handle(
            self.envs[0], self.actor_handles[0], "tcp"
        )
        if self.ee_body_idx == -1:
            body_names = self.gym.get_actor_rigid_body_names(self.envs[0], self.actor_handles[0])
            for idx, name in enumerate(body_names):
                if "gripper" in name.lower() or "link6" in name.lower():
                    self.ee_body_idx = idx
                    break
            if self.ee_body_idx == -1:
                self.ee_body_idx = self.num_bodies - 1

        self.ee_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.ee_quat = torch.zeros(self.num_envs, 4, device=self.device)

        self.target_ee_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._resample_target_pos(torch.arange(self.num_envs, device=self.device))

        self.gripper_dof_indices = []
        for i, name in enumerate(self.dof_names):
            if 'gripper' in name.lower():
                self.gripper_dof_indices.append(i)
        self.gripper_dof_indices = torch.tensor(self.gripper_dof_indices, device=self.device)

        self.object_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._refresh_ee_and_object()

    def _refresh_ee_and_object(self):
        """刷新末端执行器和物体状态"""
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        total_bodies_per_env = self.rigid_body_states.shape[0] // self.num_envs
        self.rigid_body_states_view = self.rigid_body_states.view(self.num_envs, total_bodies_per_env, 13)

        ee_states = self.rigid_body_states_view[:, self.ee_body_idx, :]
        self.ee_pos = ee_states[:, :3].clone()
        self.ee_quat = ee_states[:, 3:7].clone()

        if len(self.object_handles) > 0:
            obj_idx = self.num_bodies
            obj_states = self.rigid_body_states_view[:, obj_idx, :]
            self.object_pos = obj_states[:, :3].clone()

    def _resample_target_pos(self, env_ids):
        """重新采样目标末端位置（在物体附近）"""
        if len(env_ids) == 0:
            return
        for i in env_ids:
            if i.item() < len(self.object_origins):
                ox, oy, oz = self.object_origins[i.item()]
                self.target_ee_pos[i, 0] = ox + np.random.uniform(-0.02, 0.02)
                self.target_ee_pos[i, 1] = oy + np.random.uniform(-0.02, 0.02)
                self.target_ee_pos[i, 2] = oz + np.random.uniform(0.0, 0.05)
            else:
                self.target_ee_pos[i] = torch.tensor([0.4, 0.0, 0.5], device=self.device)

    def post_physics_step(self):
        """重写 post_physics_step，使用 robot_root_states 正确索引多 actor 的 root_states"""
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        # 使用 robot_root_states 而非 root_states（后者包含物体，形状翻倍）
        self.robot_root_states = self.root_states.view(-1, 13)[self.robot_actor_indices]

        self.base_pos[:] = self.robot_root_states[:, 0:3]
        self.base_quat[:] = self.robot_root_states[:, 3:7]
        self.rpy[:] = get_euler_xyz_in_tensor(self.base_quat[:])
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.robot_root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.robot_root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        self._post_physics_step_callback()
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        if self.cfg.domain_rand.push_robots:
            self._push_robots()
        self.compute_observations()
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.robot_root_states[:, 7:13]

    def _post_physics_step_callback(self):
        self._refresh_ee_and_object()
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.robot_root_states = self.root_states.view(-1, 13)[self.robot_actor_indices]
        self.base_pos[:] = self.robot_root_states[:, 0:3]
        self.base_quat[:] = self.robot_root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.robot_root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.robot_root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

    def compute_observations(self):
        """计算观察值: ang_vel(3) + gravity(3) + target(3) + dof_pos(8) + dof_vel(8) = 25"""
        self.obs_buf = torch.cat((
            self.base_ang_vel * self.obs_scales.ang_vel,
            self.projected_gravity,
            self.target_ee_pos * self.obs_scales.ee_pos,
            (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
            self.dof_vel * self.obs_scales.dof_vel,
        ), dim=-1)

        if self.num_privileged_obs is not None:
            self.privileged_obs_buf = torch.cat((
                self.base_lin_vel * self.obs_scales.lin_vel,
                self.obs_buf,
            ), dim=-1)

        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

    def _get_noise_scale_vec(self, cfg):
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[:3] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[3:6] = noise_scales.gravity * noise_level
        noise_vec[6:9] = noise_scales.ee_pos * noise_level * self.obs_scales.ee_pos
        noise_vec[9:9 + self.num_actions] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[9 + self.num_actions:9 + 2 * self.num_actions] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        return noise_vec

    def check_termination(self):
        self.reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= self.time_out_buf

    def _reset_root_states(self, env_ids):
        """重写 _reset_root_states，使用 robot_actor_indices 正确索引多 actor 的 root_states"""
        robot_indices = self.robot_actor_indices[env_ids]
        self.root_states[robot_indices] = self.base_init_state
        self.root_states[robot_indices, :3] += self.env_origins[env_ids]
        env_ids_int32 = robot_indices.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32)
        )

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self._resample_target_pos(env_ids)
        self._reset_objects(env_ids)

    def _reset_objects(self, env_ids):
        """重置物体位置"""
        if len(env_ids) == 0 or len(self.object_handles) == 0:
            return
        for i in env_ids:
            env = self.envs[i.item()]
            handle = self.object_handles[i.item()]
            ox, oy, oz = self.object_origins[i.item()]
            ox += np.random.uniform(-0.05, 0.05)
            oy += np.random.uniform(-0.1, 0.1)
            state = self.gym.get_actor_rigid_body_states(env, handle, gymapi.STATE_ALL)
            state[0]['pose']['p']['x'] = ox
            state[0]['pose']['p']['y'] = oy
            state[0]['pose']['p']['z'] = oz
            state[0]['pose']['r']['x'] = 0.0
            state[0]['pose']['r']['y'] = 0.0
            state[0]['pose']['r']['z'] = 0.0
            state[0]['pose']['r']['w'] = 1.0
            state[0]['vel']['linear']['x'] = 0.0
            state[0]['vel']['linear']['y'] = 0.0
            state[0]['vel']['linear']['z'] = 0.0
            state[0]['vel']['angular']['x'] = 0.0
            state[0]['vel']['angular']['y'] = 0.0
            state[0]['vel']['angular']['z'] = 0.0
            self.gym.set_actor_rigid_body_states(env, handle, state, gymapi.STATE_ALL)

    def _resample_commands(self, env_ids):
        self.commands[env_ids, 0] = self.target_ee_pos[env_ids, 0]
        self.commands[env_ids, 1] = self.target_ee_pos[env_ids, 1]
        self.commands[env_ids, 2] = self.target_ee_pos[env_ids, 2]

    #------------ 奖励函数 ----------------

    def _reward_tracking_ee_pos(self):
        """末端执行器跟踪目标位置奖励"""
        ee_error = torch.sum(torch.square(self.ee_pos - self.target_ee_pos), dim=1)
        return torch.exp(-ee_error / 0.01)

    def _reward_gripper_reward(self):
        """夹爪接近物体奖励"""
        if len(self.gripper_dof_indices) == 0:
            return torch.zeros(self.num_envs, device=self.device)
        gripper_pos = self.dof_pos[:, self.gripper_dof_indices]
        ee_to_obj = torch.norm(self.ee_pos - self.object_pos, dim=1)
        close_reward = torch.exp(-ee_to_obj / 0.02)
        gripper_close = 1.0 - torch.mean(torch.abs(gripper_pos - 0.0), dim=1)
        return close_reward * gripper_close

    def _reward_alive(self):
        """存活奖励"""
        return torch.ones(self.num_envs, device=self.device)

    def _reward_tracking_lin_vel(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _reward_tracking_ang_vel(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _reward_lin_vel_z(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _reward_ang_vel_xy(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _reward_orientation(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _reward_base_height(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _reward_feet_air_time(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _reward_stand_still(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _reward_feet_contact_forces(self):
        return torch.zeros(self.num_envs, device=self.device)
