#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elfin5 6-DOF 机械臂 + 夹爪 Isaac Gym 完整仿真环境
功能：
1. 夹爪控制（打开/关闭/力控）
2. 逆运动学 (IK) - Jacobian 迭代数值解法
3. 轨迹规划（关节/笛卡尔/圆弧/多项式）
4. 可抓取物体（多种形状/材质）
5. 相机传感器（RGB/深度/分割）
6. 力/力矩传感器（六维力传感器）
7. 碰撞检测与接触力监控
8. 域随机化（物体位置/摩擦/质量/光照）
9. 装配任务（多步骤：抓取-搬运-对齐-插入）
10. RL 训练接口
"""

import os
import sys
import time
import math
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import OrderedDict

# Isaac Gym 必须先于 torch 导入
try:
    from isaacgym import gymapi, gymtorch, gymutil
except ImportError as e:
    print(f"错误: 无法导入 Isaac Gym: {e}")
    sys.exit(1)

import torch

LEGGED_GYM_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ELFIN5_URDF_DIR = os.path.join(LEGGED_GYM_ROOT_DIR, "elfin_model-main/urdf")
ELFIN5_URDF_FILE = "elfin5_with_gripper.urdf"


# ==================== 数据结构定义 ====================

class TrajectoryType(Enum):
    LINEAR = "linear"
    JOINT = "joint"
    CIRCULAR = "circular"
    POLYNOMIAL = "poly"


@dataclass
class TrajectoryConfig:
    type: TrajectoryType = TrajectoryType.JOINT
    duration: float = 2.0
    dt: float = 0.02
    max_vel: float = 1.0
    max_acc: float = 2.0


@dataclass
class ObjectConfig:
    name: str = "box"
    shape: str = "box"  # box, sphere, cylinder, capsule
    size: Tuple[float, ...] = (0.05, 0.05, 0.05)
    mass: float = 0.1
    friction: float = 1.0
    restitution: float = 0.0
    color: Tuple[float, ...] = (0.8, 0.2, 0.2, 1.0)
    position: Tuple[float, ...] = (0.4, 0.0, 0.025)
    orientation: Tuple[float, ...] = (0, 0, 0, 1)


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 480
    fov: float = 60.0
    near: float = 0.01
    far: float = 100.0
    position: Tuple[float, ...] = (1.0, 0.5, 1.0)
    target: Tuple[float, ...] = (0.0, 0.0, 0.3)
    enable_depth: bool = True
    enable_segmentation: bool = True


@dataclass
class ForceSensorConfig:
    enable: bool = True
    noise_scale: float = 0.01
    max_force: float = 200.0
    max_torque: float = 50.0


@dataclass
class DomainRandConfig:
    randomize_object_pos: bool = True
    object_pos_range: float = 0.05
    randomize_friction: bool = True
    friction_range: Tuple[float, float] = (0.5, 1.5)
    randomize_mass: bool = True
    mass_range: Tuple[float, float] = (0.05, 0.5)
    randomize_light: bool = True
    light_intensity_range: Tuple[float, float] = (0.5, 1.5)


class AssemblyStep(Enum):
    """装配步骤"""
    APPROACH = 0
    GRASP = 1
    LIFT = 2
    TRANSPORT = 3
    ALIGN = 4
    INSERT = 5
    RELEASE = 6
    RETRACT = 7
    DONE = 8


# ==================== 运动学 ====================

class Elfin5Kinematics:
    """Elfin5 逆运动学 - DH 参数 + Jacobian 迭代"""

    def __init__(self):
        self.dh_params = np.array([
            [0, 0.22, 0, np.pi/2],
            [0, 0, 0.38, 0],
            [0, 0, 0, np.pi/2],
            [0, 0.42, 0, -np.pi/2],
            [0, 0, 0, np.pi/2],
            [0, 0.1565, 0, 0],
        ])
        self.joint_limits = np.array([
            [-3.14, 3.14], [-2.35, 2.35], [-2.61, 2.61],
            [-3.14, 3.14], [-2.56, 2.56], [-3.14, 3.14],
        ])

    def dh_transform(self, theta, d, a, alpha):
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        return np.array([
            [ct, -st*ca, st*sa, a*ct],
            [st, ct*ca, -ct*sa, a*st],
            [0, sa, ca, d],
            [0, 0, 0, 1]
        ])

    def forward_kinematics(self, q):
        T = np.eye(4)
        for i in range(6):
            theta = q[i] + self.dh_params[i, 0]
            T = T @ self.dh_transform(theta, self.dh_params[i, 1],
                                      self.dh_params[i, 2], self.dh_params[i, 3])
        return T

    def compute_jacobian(self, q):
        J = np.zeros((6, 6))
        T = np.eye(4)
        positions = [np.zeros(3)]
        z_axes = [np.array([0, 0, 1])]
        for i in range(6):
            theta = q[i] + self.dh_params[i, 0]
            T = T @ self.dh_transform(theta, self.dh_params[i, 1],
                                      self.dh_params[i, 2], self.dh_params[i, 3])
            positions.append(T[:3, 3])
            z_axes.append(T[:3, 2])
        p_e = positions[-1]
        for i in range(6):
            J[:3, i] = np.cross(z_axes[i], p_e - positions[i])
            J[3:, i] = z_axes[i]
        return J

    def inverse_kinematics(self, target_pos, target_rot=None, q_init=None):
        if q_init is None:
            q_init = np.zeros(6)
        q = q_init.copy()
        for _ in range(100):
            T = self.forward_kinematics(q)
            pos_error = target_pos - T[:3, 3]
            if target_rot is not None:
                R = T[:3, :3]
                rot_error = 0.5 * (np.cross(R[:, 0], target_rot[:, 0]) +
                                   np.cross(R[:, 1], target_rot[:, 1]) +
                                   np.cross(R[:, 2], target_rot[:, 2]))
                error = np.concatenate([pos_error, rot_error])
            else:
                error = pos_error
            if np.linalg.norm(error) < 1e-4:
                return q, True
            J = self.compute_jacobian(q)
            damping = 0.1
            if target_rot is not None:
                J_pinv = J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(6))
            else:
                J3 = J[:3, :]
                J_pinv = J3.T @ np.linalg.inv(J3 @ J3.T + damping**2 * np.eye(3))
                J_pinv_full = np.zeros((6, 3))
                J_pinv_full[:6, :3] = J_pinv
                J_pinv = J_pinv_full
            q += J_pinv @ error * 0.5
            q = np.clip(q, self.joint_limits[:, 0], self.joint_limits[:, 1])
        return q, False


# ==================== 轨迹规划 ====================

class TrajectoryPlanner:
    def __init__(self, config: TrajectoryConfig = None):
        self.config = config or TrajectoryConfig()

    def plan_joint_space(self, q_start, q_end):
        n = int(self.config.duration / self.config.dt)
        traj = []
        for i in range(n + 1):
            s = (i * self.config.dt) / self.config.duration
            sp = 10*s**3 - 15*s**4 + 6*s**5
            sd = (30*s**2 - 60*s**3 + 30*s**4) / self.config.duration
            sdd = (60*s - 180*s**2 + 120*s**3) / self.config.duration**2
            q = q_start + sp * (q_end - q_start)
            qd = sd * (q_end - q_start)
            qdd = sdd * (q_end - q_start)
            traj.append((q, qd, qdd))
        return traj

    def plan_linear_cartesian(self, p_start, p_end, ik_solver, q_init):
        n = int(self.config.duration / self.config.dt)
        traj = []
        q = q_init.copy()
        for i in range(n + 1):
            s = (i * self.config.dt) / self.config.duration
            p = p_start + s * (p_end - p_start)
            q, _ = ik_solver.inverse_kinematics(p, q_init=q)
            traj.append(q)
        return traj

    def plan_circular(self, center, radius, axis, start_angle, end_angle, ik_solver, q_init):
        n = int(self.config.duration / self.config.dt)
        traj = []
        q = q_init.copy()
        axis = axis / np.linalg.norm(axis)
        perp1 = np.cross(axis, [1, 0, 0]) if abs(np.dot(axis, [1, 0, 0])) < 0.9 else np.cross(axis, [0, 1, 0])
        perp1 /= np.linalg.norm(perp1)
        perp2 = np.cross(axis, perp1)
        for i in range(n + 1):
            s = (i * self.config.dt) / self.config.duration
            angle = start_angle + s * (end_angle - start_angle)
            p = center + radius * (np.cos(angle) * perp1 + np.sin(angle) * perp2)
            q, _ = ik_solver.inverse_kinematics(p, q_init=q)
            traj.append(q)
        return traj


# ==================== 夹爪控制器 ====================

class GripperController:
    def __init__(self):
        self.open_pos = 0.04
        self.close_pos = 0.0
        self.current_pos = self.open_pos
        self.max_force = 50.0
        self.current_force = 0.0
        self.is_grasping = False

    def open(self):
        self.current_pos = self.open_pos
        self.is_grasping = False
        self.current_force = 0.0
        return self.current_pos

    def close(self):
        self.current_pos = self.close_pos
        self.is_grasping = True
        self.current_force = self.max_force
        return self.current_pos

    def set_position(self, pos):
        self.current_pos = np.clip(pos, self.close_pos, self.open_pos)
        self.is_grasping = self.current_pos < 0.01
        return self.current_pos

    def force_control(self, target_force):
        self.current_force = np.clip(target_force, 0, self.max_force)
        if self.current_force > 5.0:
            self.is_grasping = True
        return self.current_force

    def get_gripper_command(self):
        return np.array([self.current_pos, self.current_pos])


# ==================== 力传感器 ====================

class ForceSensor:
    """六维力/力矩传感器"""

    def __init__(self, config: ForceSensorConfig = None):
        self.config = config or ForceSensorConfig()
        self.force = np.zeros(3)
        self.torque = np.zeros(3)
        self.contact_normal = np.zeros(3)
        self.is_contact = False

    def update(self, contact_forces, contact_points, num_contacts):
        if num_contacts > 0:
            self.is_contact = True
            self.force = np.sum(contact_forces[:num_contacts], axis=0)
            if len(contact_points) > 0:
                self.contact_normal = contact_points[0] / (np.linalg.norm(contact_points[0]) + 1e-8)
            if self.config.enable:
                noise = np.random.randn(6) * self.config.noise_scale
                self.force += noise[:3]
                self.torque = np.cross(contact_points[0] if len(contact_points) > 0 else np.zeros(3), self.force) + noise[3:]
        else:
            self.is_contact = False
            self.force = np.zeros(3)
            self.torque = np.zeros(3)
            self.contact_normal = np.zeros(3)

    def get_wrench(self):
        return np.concatenate([self.force, self.torque])

    def get_force_magnitude(self):
        return np.linalg.norm(self.force)


# ==================== 相机传感器 ====================

class CameraSensor:
    """RGB-D 相机传感器"""

    def __init__(self, gym, sim, env, config: CameraConfig = None):
        self.config = config or CameraConfig()
        self.gym = gym
        self.sim = sim
        self.env = env

        cam_props = gymapi.CameraProperties()
        cam_props.width = self.config.width
        cam_props.height = self.config.height
        cam_props.horizontal_fov = self.config.fov
        cam_props.near_plane = self.config.near
        cam_props.far_plane = self.config.far

        self.handle = gym.create_camera_sensor(env, cam_props)

        pos = gymapi.Vec3(*self.config.position)
        target = gymapi.Vec3(*self.config.target)
        gym.set_camera_location(self.handle, env, pos, target)

        self.rgb_image = None
        self.depth_image = None
        self.segmentation_image = None

    def capture(self):
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)

        self.rgb_image = self.gym.get_camera_image(
            self.sim, self.env, self.handle, gymapi.IMAGE_COLOR
        )

        if self.config.enable_depth:
            self.depth_image = self.gym.get_camera_image(
                self.sim, self.env, self.handle, gymapi.IMAGE_DEPTH
            )

        if self.config.enable_segmentation:
            self.segmentation_image = self.gym.get_camera_image(
                self.sim, self.env, self.handle, gymapi.IMAGE_SEGMENTATION
            )

        return {
            'rgb': self.rgb_image,
            'depth': self.depth_image,
            'segmentation': self.segmentation_image
        }

    def get_point_cloud(self):
        if self.depth_image is None:
            return None
        h, w = self.config.height, self.config.width
        fx = fy = w / (2 * np.tan(np.radians(self.config.fov / 2)))
        cx, cy = w / 2, h / 2
        u = np.arange(w)
        v = np.arange(h)
        uu, vv = np.meshgrid(u, v)
        z = self.depth_image.reshape(h, w)
        x = (uu - cx) * z / fx
        y = (vv - cy) * z / fy
        points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        valid = points[:, 2] > 0
        return points[valid]

    def save_images(self, path="camera_output"):
        os.makedirs(path, exist_ok=True)
        if self.rgb_image is not None:
            np.save(os.path.join(path, "rgb.npy"), self.rgb_image)
        if self.depth_image is not None:
            np.save(os.path.join(path, "depth.npy"), self.depth_image)
        if self.segmentation_image is not None:
            np.save(os.path.join(path, "seg.npy"), self.segmentation_image)


# ==================== 场景物体 ====================

class SceneObject:
    """场景中的可抓取物体"""

    def __init__(self, gym, sim, env, config: ObjectConfig):
        self.gym = gym
        self.sim = sim
        self.env = env
        self.config = config

        asset_options = gymapi.AssetOptions()
        asset_options.density = config.mass / max(self._compute_volume(), 1e-6)

        if config.shape == "box":
            self.asset = gym.create_box(sim, *config.size, asset_options)
        elif config.shape == "sphere":
            self.asset = gym.create_sphere(sim, config.size[0], asset_options)
        elif config.shape == "cylinder":
            # Isaac Gym Preview 4 没有 create_cylinder，用 box 近似
            r, h = config.size[0], config.size[1]
            self.asset = gym.create_box(sim, 2*r, 2*r, h, asset_options)
        elif config.shape == "capsule":
            r, h = config.size[0], config.size[1]
            self.asset = gym.create_box(sim, 2*r, 2*r, h, asset_options)
        else:
            self.asset = gym.create_box(sim, *config.size, asset_options)

        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*config.position)
        pose.r = gymapi.Quat(*config.orientation)

        self.handle = gym.create_actor(env, self.asset, pose, config.name, 0, 1)

        shape_props = gym.get_actor_rigid_shape_properties(env, self.handle)
        for sp in shape_props:
            sp.friction = config.friction
            sp.restitution = config.restitution
        gym.set_actor_rigid_shape_properties(env, self.handle, shape_props)

        gym.set_rigid_body_color(env, self.handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(*config.color[:3]))

        self.initial_pos = np.array(config.position)
        self.is_grasped = False

    def _compute_volume(self):
        s = self.config.size
        if self.config.shape == "box":
            return s[0] * s[1] * s[2]
        elif self.config.shape == "sphere":
            return 4/3 * np.pi * s[0]**3
        elif self.config.shape == "cylinder":
            return np.pi * s[0]**2 * s[1]
        return 0.001

    def get_position(self):
        state = self.gym.get_actor_rigid_body_states(self.env, self.handle, gymapi.STATE_POS)
        return np.array([state[0]['pose']['p']['x'],
                         state[0]['pose']['p']['y'],
                         state[0]['pose']['p']['z']])

    def get_velocity(self):
        state = self.gym.get_actor_rigid_body_states(self.env, self.handle, gymapi.STATE_VEL)
        return np.array([state[0]['vel']['linear']['x'],
                         state[0]['vel']['linear']['y'],
                         state[0]['vel']['linear']['z']])

    def reset(self, position=None):
        pos = position if position is not None else self.initial_pos
        state = self.gym.get_actor_rigid_body_states(self.env, self.handle, gymapi.STATE_ALL)
        state[0]['pose']['p']['x'] = pos[0]
        state[0]['pose']['p']['y'] = pos[1]
        state[0]['pose']['p']['z'] = pos[2]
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
        self.gym.set_actor_rigid_body_states(self.env, self.handle, state, gymapi.STATE_ALL)
        self.is_grasped = False


# ==================== 域随机化 ====================

class DomainRandomizer:
    """域随机化"""

    def __init__(self, config: DomainRandConfig = None):
        self.config = config or DomainRandConfig()

    def randomize_object(self, obj: SceneObject):
        if self.config.randomize_object_pos:
            offset = np.random.uniform(-self.config.object_pos_range,
                                       self.config.object_pos_range, 3)
            offset[2] = abs(offset[2]) * 0.5
            new_pos = obj.initial_pos + offset
            obj.reset(new_pos)

        if self.config.randomize_friction:
            new_friction = np.random.uniform(*self.config.friction_range)
            shape_props = obj.gym.get_actor_rigid_shape_properties(obj.env, obj.handle)
            for sp in shape_props:
                sp.friction = new_friction
            obj.gym.set_actor_rigid_shape_properties(obj.env, obj.handle, shape_props)

        if self.config.randomize_mass:
            new_mass = np.random.uniform(*self.config.mass_range)
            body_props = obj.gym.get_actor_rigid_body_properties(obj.env, obj.handle)
            for bp in body_props:
                bp.mass = new_mass
            obj.gym.set_actor_rigid_body_properties(obj.env, obj.handle, body_props)

    def randomize_lighting(self, gym, sim):
        if self.config.randomize_light:
            intensity = np.random.uniform(*self.config.light_intensity_range)
            gym.set_light_parameters(sim, 0, gymapi.Vec3(intensity, intensity, intensity),
                                     gymapi.Vec3(0.3, 0.3, 0.3),
                                     gymapi.Vec3(0.5, 0.5, 0.5))


# ==================== 装配任务 ====================

class AssemblyTask:
    """多步骤装配任务"""

    def __init__(self, env):
        self.env = env
        self.current_step = AssemblyStep.APPROACH
        self.step_progress = 0.0
        self.insertion_tolerance = 0.01
        self.alignment_tolerance = 0.02
        self.grasp_force_threshold = 5.0
        self.step_history = []
        self.target_hole_pos = np.array([0.4, 0.3, 0.05])
        self.target_hole_rot = np.eye(3)

    def get_step_name(self):
        return self.current_step.name

    def get_step_index(self):
        return self.current_step.value

    def compute_reward(self, ee_pos, ee_force, gripper_pos, object_pos):
        reward = 0.0
        info = {}

        if self.current_step == AssemblyStep.APPROACH:
            dist = np.linalg.norm(ee_pos - object_pos)
            reward = np.exp(-5.0 * dist)
            info['distance_to_object'] = dist
            if dist < 0.05:
                self._advance_step()

        elif self.current_step == AssemblyStep.GRASP:
            reward = -gripper_pos * 10.0
            if ee_force > self.grasp_force_threshold:
                reward += 1.0
                self._advance_step()

        elif self.current_step == AssemblyStep.LIFT:
            target_z = object_pos[2] + 0.15
            z_error = abs(ee_pos[2] - target_z)
            reward = np.exp(-10.0 * z_error)
            if z_error < 0.02:
                self._advance_step()

        elif self.current_step == AssemblyStep.TRANSPORT:
            dist = np.linalg.norm(ee_pos[:2] - self.target_hole_pos[:2])
            reward = np.exp(-5.0 * dist)
            if dist < 0.05:
                self._advance_step()

        elif self.current_step == AssemblyStep.ALIGN:
            pos_error = np.linalg.norm(ee_pos - self.target_hole_pos)
            reward = np.exp(-10.0 * pos_error)
            if pos_error < self.alignment_tolerance:
                reward += 2.0
                self._advance_step()

        elif self.current_step == AssemblyStep.INSERT:
            pos_error = np.linalg.norm(ee_pos - self.target_hole_pos)
            reward = np.exp(-20.0 * pos_error)
            if pos_error < self.insertion_tolerance:
                reward += 5.0
                self._advance_step()

        elif self.current_step == AssemblyStep.RELEASE:
            reward = gripper_pos * 10.0
            if gripper_pos > 0.03:
                self._advance_step()

        elif self.current_step == AssemblyStep.RETRACT:
            dist = np.linalg.norm(ee_pos - self.target_hole_pos)
            reward = min(dist, 0.3) * 3.0
            if dist > 0.1:
                self._advance_step()

        elif self.current_step == AssemblyStep.DONE:
            reward = 10.0

        return reward, info

    def _advance_step(self):
        self.step_history.append(self.current_step)
        next_val = self.current_step.value + 1
        if next_val < len(AssemblyStep):
            self.current_step = AssemblyStep(next_val)
            self.step_progress = 0.0
            print(f"  装配步骤: {self.current_step.name}")

    def reset(self):
        self.current_step = AssemblyStep.APPROACH
        self.step_progress = 0.0
        self.step_history = []

    def is_complete(self):
        return self.current_step == AssemblyStep.DONE


# ==================== 主环境 ====================

class Elfin5CompleteEnv:
    """Elfin5 完整仿真环境"""

    def __init__(self, urdf_dir=None, urdf_file=None, headless=False,
                 num_envs=1, device="cpu",
                 camera_config: CameraConfig = None,
                 force_sensor_config: ForceSensorConfig = None,
                 domain_rand_config: DomainRandConfig = None):
        self.headless = headless
        self.num_envs = num_envs
        self.device = device
        self.urdf_dir = urdf_dir or ELFIN5_URDF_DIR
        self.urdf_file = urdf_file or ELFIN5_URDF_FILE

        urdf_path = os.path.join(self.urdf_dir, self.urdf_file)
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"URDF 文件不存在: {urdf_path}")

        self.gym = gymapi.acquire_gym()
        self.dt = 1.0 / 60.0
        self.sim_steps = 2
        self.sim = self._create_sim()
        self._create_ground()
        self._create_table()
        self._load_robot()
        self._create_envs()

        self.kinematics = Elfin5Kinematics()
        self.traj_planner = TrajectoryPlanner()
        self.gripper = GripperController()
        self.force_sensor = ForceSensor(force_sensor_config or ForceSensorConfig())
        self.domain_randomizer = DomainRandomizer(domain_rand_config or DomainRandConfig())
        self.assembly_task = AssemblyTask(self)

        self.camera = None
        self.camera_config = camera_config
        self.objects: List[SceneObject] = []
        self.object_configs: List[ObjectConfig] = []

        self._add_default_objects()

        if not headless and camera_config:
            self.camera = CameraSensor(self.gym, self.sim, self.envs[0], camera_config)

        self._print_info()

    def _create_sim(self):
        sim_params = gymapi.SimParams()
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        sim_params.dt = self.dt
        sim_params.substeps = 2
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = 4
        sim_params.physx.num_velocity_iterations = 1
        sim_params.physx.num_threads = 4
        sim_params.physx.use_gpu = False
        return self.gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)

    def _create_ground(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0, 0, 1)
        plane_params.distance = 0
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        self.gym.add_ground(self.sim, plane_params)

    def _create_table(self):
        """创建工作台"""
        table_opts = gymapi.AssetOptions()
        table_opts.fix_base_link = True
        table_asset = self.gym.create_box(self.sim, 1.0, 1.5, 0.05, table_opts)
        self.table_asset = table_asset

    def _load_robot(self):
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = False
        asset_options.collapse_fixed_joints = False
        asset_options.default_dof_drive_mode = int(gymapi.DOF_MODE_POS)
        asset_options.use_mesh_materials = True
        self.robot_asset = self.gym.load_asset(self.sim, self.urdf_dir, self.urdf_file, asset_options)
        self.num_dofs = self.gym.get_asset_dof_count(self.robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(self.robot_asset)
        self.num_arm_dofs = 6
        self.num_gripper_dofs = 2
        dof_names = self.gym.get_asset_dof_names(self.robot_asset)
        print("\n关节列表:")
        for i, name in enumerate(dof_names):
            print(f"  [{i}] {name}")

    def _create_envs(self):
        self.envs = []
        self.robot_handles = []
        self.table_handles = []
        env_spacing = 2.0

        for i in range(self.num_envs):
            env = self.gym.create_env(
                self.sim,
                gymapi.Vec3(-env_spacing, -env_spacing, 0.0),
                gymapi.Vec3(env_spacing, env_spacing, env_spacing),
                int(np.sqrt(self.num_envs))
            )

            # 工作台
            table_pose = gymapi.Transform()
            table_pose.p = gymapi.Vec3(0.5, 0.0, 0.4)
            table_handle = self.gym.create_actor(env, self.table_asset, table_pose, f"table_{i}", i, 1)
            self.gym.set_rigid_body_color(env, table_handle, 0, gymapi.MESH_VISUAL,
                                          gymapi.Vec3(0.6, 0.4, 0.2))
            table_shape_props = self.gym.get_actor_rigid_shape_properties(env, table_handle)
            for sp in table_shape_props:
                sp.friction = 1.0
            self.gym.set_actor_rigid_shape_properties(env, table_handle, table_shape_props)

            # 机械臂
            pose = gymapi.Transform()
            pose.p = gymapi.Vec3(0.0, 0.0, 0.45)
            pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
            robot_handle = self.gym.create_actor(env, self.robot_asset, pose, f"elfin5_{i}", i, 1)

            dof_props = self.gym.get_actor_dof_properties(env, robot_handle)
            for j in range(self.num_dofs):
                dof_props['driveMode'][j] = gymapi.DOF_MODE_POS
                if j < self.num_arm_dofs:
                    dof_props['stiffness'][j] = 400.0
                    dof_props['damping'][j] = 40.0
                    dof_props['effort'][j] = 420.0
                    dof_props['velocity'][j] = 3.0
                else:
                    dof_props['stiffness'][j] = 200.0
                    dof_props['damping'][j] = 20.0
                    dof_props['effort'][j] = 50.0
                    dof_props['velocity'][j] = 0.5
            self.gym.set_actor_dof_properties(env, robot_handle, dof_props)

            self.envs.append(env)
            self.robot_handles.append(robot_handle)
            self.table_handles.append(table_handle)

        if not self.headless:
            self.viewer = self.gym.create_viewer(self.sim, gymapi.CameraProperties())
            self.gym.viewer_camera_look_at(
                self.viewer, None,
                gymapi.Vec3(2.0, 2.0, 1.5),
                gymapi.Vec3(0.0, 0.0, 0.5)
            )

    def _add_default_objects(self):
        """添加默认场景物体"""
        self.add_object(ObjectConfig(
            name="red_box", shape="box",
            size=(0.04, 0.04, 0.06), mass=0.1,
            color=(0.9, 0.1, 0.1, 1.0),
            position=(0.5, 0.0, 0.475)
        ))
        self.add_object(ObjectConfig(
            name="blue_cylinder", shape="cylinder",
            size=(0.02, 0.08), mass=0.15,
            color=(0.1, 0.1, 0.9, 1.0),
            position=(0.5, -0.2, 0.475)
        ))
        self.add_object(ObjectConfig(
            name="green_sphere", shape="sphere",
            size=(0.025,), mass=0.05,
            color=(0.1, 0.9, 0.1, 1.0),
            position=(0.5, 0.2, 0.475)
        ))

    def add_object(self, config: ObjectConfig):
        """添加物体到场景"""
        if len(self.envs) == 0:
            self.object_configs.append(config)
            return
        obj = SceneObject(self.gym, self.sim, self.envs[0], config)
        self.objects.append(obj)
        self.object_configs.append(config)

    def _print_info(self):
        print("\n" + "="*70)
        print("Elfin5 完整仿真环境创建完成!")
        print("="*70)
        print(f"  - 并行环境数: {self.num_envs}")
        print(f"  - 机械臂关节数: {self.num_arm_dofs}")
        print(f"  - 夹爪关节数: {self.num_gripper_dofs}")
        print(f"  - 总关节数: {self.num_dofs}")
        print(f"  - 场景物体数: {len(self.objects)}")
        print(f"  - 力传感器: {'启用' if self.force_sensor.config.enable else '禁用'}")
        print(f"  - 相机传感器: {'启用' if self.camera else '禁用'}")
        print(f"  - 域随机化: 启用")
        print("="*70 + "\n")

    # ==================== 状态获取 ====================

    def get_dof_state(self, env_idx=0):
        env = self.envs[env_idx]
        handle = self.robot_handles[env_idx]
        dof_state = self.gym.get_actor_dof_states(env, handle, gymapi.STATE_ALL)
        pos = np.array(dof_state['pos'][:self.num_dofs])
        vel = np.array(dof_state['vel'][:self.num_dofs])
        force = np.zeros(self.num_dofs)
        return pos, vel, force

    def get_ee_state(self, env_idx=0):
        env = self.envs[env_idx]
        handle = self.robot_handles[env_idx]
        body_states = self.gym.get_actor_rigid_body_states(env, handle, gymapi.STATE_POS)
        ee = body_states[-1]
        pos = np.array([ee['pose']['p']['x'], ee['pose']['p']['y'], ee['pose']['p']['z']])
        rot = np.array([ee['pose']['r']['x'], ee['pose']['r']['y'], ee['pose']['r']['z'], ee['pose']['r']['w']])
        return pos, rot

    def get_contact_forces(self, env_idx=0):
        """获取夹爪接触力"""
        env = self.envs[env_idx]
        handle = self.robot_handles[env_idx]
        try:
            contacts = self.gym.get_actor_contact_forces(env, handle)
            return contacts
        except AttributeError:
            return []

    def get_observations(self):
        obs_list = []
        for i in range(self.num_envs):
            dof_pos, dof_vel, _ = self.get_dof_state(i)
            ee_pos, _ = self.get_ee_state(i)
            wrench = self.force_sensor.get_wrench()
            gripper_pos = dof_pos[6:8].mean()

            obs = np.concatenate([
                dof_pos[:6],
                dof_vel[:6],
                ee_pos,
                wrench,
                [gripper_pos],
            ])
            obs_list.append(torch.tensor(obs, device=self.device))
        return torch.stack(obs_list)

    # ==================== 控制 ====================

    def reset(self, env_ids=None):
        default_pos = np.zeros(self.num_dofs)
        default_pos[1] = -0.5
        default_pos[2] = 1.0
        default_pos[4] = 0.5
        default_pos[6] = 0.02
        default_pos[7] = 0.02

        for i in range(self.num_envs):
            env = self.envs[i]
            handle = self.robot_handles[i]
            dof_state = self.gym.get_actor_dof_states(env, handle, gymapi.STATE_ALL)
            for j in range(self.num_dofs):
                dof_state['pos'][j] = default_pos[j]
                dof_state['vel'][j] = 0.0
            self.gym.set_actor_dof_states(env, handle, dof_state, gymapi.STATE_ALL)

        for obj in self.objects:
            obj.reset()

        self.gripper.open()
        self.assembly_task.reset()

    def step(self, actions):
        for i in range(self.num_envs):
            env = self.envs[i]
            handle = self.robot_handles[i]
            dof_state = self.gym.get_actor_dof_states(env, handle, gymapi.STATE_ALL)
            for j in range(self.num_dofs):
                dof_state['pos'][j] = actions[i, j].item()
            self.gym.set_actor_dof_states(env, handle, dof_state, gymapi.STATE_POS)

        for _ in range(self.sim_steps):
            self.gym.simulate(self.sim)
        self.gym.fetch_results(self.sim, True)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # 更新力传感器
        contacts = self.get_contact_forces(0)
        if len(contacts) > 0:
            forces = np.array([[c['force']['x'], c['force']['y'], c['force']['z']] for c in contacts])
            points = np.array([[c['point']['x'], c['point']['y'], c['point']['z']] for c in contacts])
            self.force_sensor.update(forces, points, len(contacts))
        else:
            self.force_sensor.update(np.zeros((0, 3)), np.zeros((0, 3)), 0)

        obs = self.get_observations()
        rewards = torch.zeros(self.num_envs, device=self.device)
        dones = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        if not self.headless:
            self.gym.step_graphics(self.sim)
            self.gym.draw_viewer(self.viewer, self.sim, False)

        return obs, rewards, dones, {}

    def move_to_joint_position(self, target_q, duration=2.0):
        current_q, _, _ = self.get_dof_state(0)
        config = TrajectoryConfig(duration=duration)
        planner = TrajectoryPlanner(config)
        traj = planner.plan_joint_space(current_q[:6], target_q)
        for q, qd, qdd in traj:
            actions = torch.zeros(1, self.num_dofs, device=self.device)
            actions[0, :6] = torch.tensor(q, device=self.device)
            actions[0, 6:8] = torch.tensor([self.gripper.current_pos]*2, device=self.device)
            self.step(actions)
            if not self.headless:
                time.sleep(config.dt)

    def move_to_cartesian(self, target_pos, duration=2.0):
        current_q, _, _ = self.get_dof_state(0)
        target_q, success = self.kinematics.inverse_kinematics(target_pos, q_init=current_q[:6])
        if success:
            self.move_to_joint_position(target_q, duration)
        else:
            print("警告: IK 求解失败")

    # ==================== 抓取 ====================

    def pick_and_place(self, pick_pos, place_pos):
        above_pick = pick_pos + np.array([0, 0, 0.15])
        above_place = place_pos + np.array([0, 0, 0.15])

        self.move_to_cartesian(above_pick, duration=2.0)
        self.gripper.open()
        self.move_to_cartesian(pick_pos, duration=1.5)
        self.gripper.close()
        time.sleep(0.3)
        self.move_to_cartesian(above_pick, duration=1.0)
        self.move_to_cartesian(above_place, duration=2.0)
        self.move_to_cartesian(place_pos, duration=1.0)
        self.gripper.open()
        time.sleep(0.3)
        self.move_to_cartesian(above_place, duration=1.0)

    # ==================== 装配任务 ====================

    def run_assembly_task(self):
        """运行装配任务"""
        print("\n" + "="*70)
        print("运行装配任务")
        print("="*70)

        self.reset()
        self.domain_randomizer.randomize_lighting(self.gym, self.sim)
        for obj in self.objects:
            self.domain_randomizer.randomize_object(obj)

        object_pos = self.objects[0].get_position()
        hole_pos = self.assembly_task.target_hole_pos

        steps = [
            ("接近物体", object_pos + np.array([0, 0, 0.15])),
            ("下降抓取", object_pos),
            ("抬起", object_pos + np.array([0, 0, 0.2])),
            ("搬运到孔位上方", hole_pos + np.array([0, 0, 0.2])),
            ("对齐", hole_pos + np.array([0, 0, 0.05])),
            ("插入", hole_pos),
            ("松开", hole_pos),
            ("退出", hole_pos + np.array([0, 0, 0.15])),
        ]

        for step_name, target_pos in steps:
            print(f"  步骤: {step_name} -> {target_pos}")
            if "松开" in step_name:
                self.gripper.open()
            elif "抓取" in step_name:
                self.gripper.open()
                self.move_to_cartesian(target_pos, duration=1.5)
                self.gripper.close()
                time.sleep(0.3)
                continue
            self.move_to_cartesian(target_pos, duration=2.0)

        print("\n装配任务完成!")
        print("="*70 + "\n")

    # ==================== 相机 ====================

    def capture_camera(self):
        if self.camera:
            return self.camera.capture()
        return None

    def save_camera_images(self, path="camera_output"):
        if self.camera:
            self.camera.save_images(path)

    # ==================== 演示 ====================

    def run_demo(self):
        print("\n" + "="*70)
        print("Elfin5 完整功能演示")
        print("="*70)

        self.reset()

        # 1. 关节运动
        print("\n[1] 关节空间运动")
        self.move_to_joint_position(np.array([0.5, -0.3, 1.0, 0.0, 0.5, 0.0]), duration=3.0)

        # 2. 笛卡尔运动
        print("\n[2] 笛卡尔空间运动")
        self.move_to_cartesian(np.array([0.5, 0.0, 0.7]), duration=2.0)

        # 3. 夹爪操作
        print("\n[3] 夹爪操作")
        self.gripper.open()
        time.sleep(0.5)
        self.gripper.close()
        time.sleep(0.5)
        self.gripper.open()

        # 4. 力传感器读取
        print("\n[4] 力传感器读取")
        wrench = self.force_sensor.get_wrench()
        print(f"  力: {wrench[:3]}")
        print(f"  力矩: {wrench[3:]}")
        print(f"  接触: {self.force_sensor.is_contact}")

        # 5. 物体位置
        print("\n[5] 场景物体位置")
        for obj in self.objects:
            pos = obj.get_position()
            print(f"  {obj.config.name}: {pos}")

        # 6. 抓取放置
        print("\n[6] 抓取放置演示")
        if len(self.objects) > 0:
            pick_pos = self.objects[0].get_position()
            place_pos = pick_pos + np.array([0, 0.2, 0])
            self.pick_and_place(pick_pos, place_pos)

        # 7. 相机
        print("\n[7] 相机传感器")
        if self.camera:
            images = self.capture_camera()
            print(f"  RGB 图像: {images['rgb'].shape if images['rgb'] is not None else 'N/A'}")
            print(f"  深度图像: {images['depth'].shape if images['depth'] is not None else 'N/A'}")
            self.save_camera_images()

        # 8. 域随机化
        print("\n[8] 域随机化")
        self.domain_randomizer.randomize_lighting(self.gym, self.sim)
        for obj in self.objects:
            self.domain_randomizer.randomize_object(obj)
        print("  已随机化物体位置、摩擦、质量和光照")

        print("\n演示完成!")
        print("="*70 + "\n")

    def close(self):
        if not self.headless:
            self.gym.destroy_viewer(self.viewer)
        self.gym.destroy_sim(self.sim)


def main():
    print("="*70)
    print("Elfin5 6-DOF 机械臂 + 夹爪 完整仿真")
    print("="*70)

    camera_cfg = CameraConfig(
        width=320, height=240,
        position=(1.2, 0.8, 1.0),
        target=(0.4, 0.0, 0.5),
        enable_depth=True,
        enable_segmentation=True,
    )

    env = Elfin5CompleteEnv(
        urdf_dir=ELFIN5_URDF_DIR,
        urdf_file=ELFIN5_URDF_FILE,
        headless=False,
        num_envs=1,
        camera_config=camera_cfg,
    )

    try:
        env.run_demo()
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
