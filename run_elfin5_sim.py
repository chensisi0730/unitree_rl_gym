#!/usr/bin/env python3
"""
Elfin5 6-DOF 机械臂 Isaac Gym 仿真环境

使用方法:
    python run_elfin5_sim.py
"""

import os
import sys
import numpy as np

# 获取项目根目录
LEGGED_GYM_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# 机械臂 URDF 路径
ELFIN5_URDF_DIR = os.path.join(LEGGED_GYM_ROOT_DIR, "elfin_model-main/urdf")
ELFIN5_URDF_FILE = "elfin5_isaacgym.urdf"

# 检查 URDF 文件是否存在
urdf_full_path = os.path.join(ELFIN5_URDF_DIR, ELFIN5_URDF_FILE)
if not os.path.exists(urdf_full_path):
    print(f"错误: URDF 文件不存在: {urdf_full_path}")
    sys.exit(1)

print("="*70)
print("Elfin5 6-DOF 机械臂 Isaac Gym 仿真")
print("="*70)
print(f"URDF 目录: {ELFIN5_URDF_DIR}")
print(f"URDF 文件: {ELFIN5_URDF_FILE}")
print()

# 导入 Isaac Gym
try:
    from isaacgym import gymapi, gymutil, gymtorch
    import torch
except ImportError as e:
    print(f"错误: 无法导入 Isaac Gym: {e}")
    print("请确保 Isaac Gym 已正确安装")
    sys.exit(1)


class Elfin5Env:
    """Elfin5 机械臂仿真环境"""
    
    def __init__(self, urdf_path, headless=False, num_envs=1):
        """
        初始化 Elfin5 机械臂环境
        
        参数:
            urdf_path: 机械臂 URDF 文件路径
            headless: 是否无头模式运行
            num_envs: 并行环境数量
        """
        self.headless = headless
        self.num_envs = num_envs
        
        # 获取 Gym 实例
        self.gym = gymapi.acquire_gym()
        
        # 配置仿真参数
        sim_params = gymapi.SimParams()
        sim_params.dt = 1/60  # 60Hz
        sim_params.substeps = 2
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        
        # PhysX 参数
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = 4
        sim_params.physx.num_velocity_iterations = 1
        sim_params.physx.contact_offset = 0.01
        sim_params.physx.rest_offset = 0.0
        sim_params.physx.bounce_threshold_velocity = 0.5
        sim_params.physx.max_depenetration_velocity = 1.0
        sim_params.physx.default_buffer_size_multiplier = 5.0
        
        # 创建仿真环境
        self.sim = self.gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
        
        if self.sim is None:
            print("错误: 无法创建仿真")
            sys.exit(1)
        
        # 创建查看器
        self.viewer = None
        if not headless:
            self.viewer = self.gym.create_viewer(self.sim, gymapi.CameraProperties())
            if self.viewer is None:
                print("错误: 无法创建查看器")
                sys.exit(1)
            
            # 设置相机位置
            cam_pos = gymapi.Vec3(2.0, 2.0, 2.0)
            cam_target = gymapi.Vec3(0.0, 0.0, 0.5)
            self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)
        
        # 创建地板
        self._create_ground()
        
        # 加载机械臂
        self._load_robot(urdf_path)
        
        print("\n环境创建完成！")
        print(f"  - 并行环境数: {num_envs}")
        print(f"  - 关节数: {self.num_dofs}")
        print(f"  - 控制模式: PD 位置控制")
        
    def _create_ground(self):
        """创建地板"""
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0, 0, 1)
        plane_params.distance = 0
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        
        self.gym.add_ground(self.sim, plane_params)
        
    def _load_robot(self, urdf_path):
        """加载机械臂 URDF"""
        print("\n加载 Elfin5 URDF...")
        
        # 配置 asset 选项
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.flip_visual_attachments = False
        asset_options.collapse_fixed_joints = False
        asset_options.disable_gravity = False
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        
        # 加载 URDF
        # 注意: Isaac Gym 使用第一个参数作为根目录来解析相对路径
        robot_asset = self.gym.load_asset(
            self.sim, 
            ELFIN5_URDF_DIR, 
            ELFIN5_URDF_FILE, 
            asset_options
        )
        
        if robot_asset is None:
            print(f"错误: 无法加载 URDF: {urdf_path}")
            sys.exit(1)
        
        # 获取关节信息
        self.num_joints = self.gym.get_asset_joint_count(robot_asset)
        self.num_dofs = self.gym.get_asset_dof_count(robot_asset)
        
        print(f"  关节数: {self.num_joints}")
        print(f"  自由度: {self.num_dofs}")
        
        # 打印关节信息
        print("\n  关节列表:")
        for i in range(self.num_joints):
            joint_name = self.gym.get_asset_joint_name(robot_asset, i)
            print(f"    - {joint_name}")
        
        # 创建环境
        env_spacing = 3.0
        lower = gymapi.Vec3(-env_spacing, -env_spacing, 0.0)
        upper = gymapi.Vec3(env_spacing, env_spacing, env_spacing)
        
        self.envs = []
        self.robot_handles = []
        
        for i in range(self.num_envs):
            env = self.gym.create_env(self.sim, lower, upper, int(np.sqrt(self.num_envs)))
            
            # 设置机器人初始位置
            pose = gymapi.Transform()
            pose.p = gymapi.Vec3(0.0, 0.0, 0.0)
            pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
            
            # 创建机器人 actor
            robot_handle = self.gym.create_actor(
                env, robot_asset, pose, f"elfin5_{i}", i, 1
            )
            
            # 配置 DOF 属性
            dof_props = self.gym.get_asset_dof_properties(robot_asset)
            
            # 设置所有关节为位置控制
            for j in range(self.num_dofs):
                dof_props['driveMode'][j] = gymapi.DOF_MODE_POS
                dof_props['stiffness'][j] = 400.0   # Kp
                dof_props['damping'][j] = 40.0      # Kd
                dof_props['effort'][j] = 420.0      # 最大力矩
                dof_props['velocity'][j] = 3.0      # 最大速度
            
            self.gym.set_actor_dof_properties(env, robot_handle, dof_props)
            
            self.envs.append(env)
            self.robot_handles.append(robot_handle)
        
        # 获取 DOF 状态和张量
        self.dof_states = self.gym.acquire_dof_state_tensor(self.sim)
        self.dof_state = gymtorch.wrap_tensor(self.dof_states)
        
        # 分离位置和速度
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dofs, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dofs, 2)[..., 1]
        
        print(f"\n成功创建 {self.num_envs} 个环境")
        
    def reset(self):
        """重置环境到默认位置"""
        # Elfin5 默认关节位置（单位：弧度）
        default_pos = np.array([
            0.0,      # joint1: 基座旋转
            -0.5,     # joint2: 肩部
            1.0,      # joint3: 肘部
            0.0,      # joint4: 腕部1
            0.5,      # joint5: 腕部2
            0.0,      # joint6: 腕部旋转
        ])
        
        # 设置所有环境的初始位置
        for i in range(self.num_envs):
            self.dof_pos[i] = torch.tensor(default_pos, device=self.dof_pos.device)
        
        # 更新 DOF 状态
        env_ids = torch.arange(self.num_envs, device=self.dof_pos.device, dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim, 
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids),
            self.num_envs
        )
        
    def step(self, actions):
        """
        执行一步仿真
        
        参数:
            actions: 目标关节位置 [num_envs, num_dofs]
        """
        # 设置目标位置
        self.gym.set_dof_position_target_tensor(
            self.sim, 
            gymtorch.unwrap_tensor(actions)
        )
        
        # 步进仿真
        self.gym.simulate(self.sim)
        self.gym.fetch_results(self.sim, True)
        
        # 刷新状态
        self.gym.refresh_dof_state_tensor(self.sim)
        
    def run(self):
        """运行仿真循环"""
        print("\n" + "="*70)
        print("运行仿真...")
        print("="*70)
        print("按键说明:")
        print("  ESC - 退出")
        print()
        
        # 初始化
        self.reset()
        
        # 仿真循环
        sim_time = 0
        dt = 1/60
        
        # 目标位置
        target_pos = self.dof_pos.clone()
        
        while True:
            # 检查退出
            if not self.headless:
                if self.gym.query_viewer_has_closed(self.viewer):
                    break
                
                self.gym.poll_viewer_events(self.viewer)
            
            # 正弦波运动演示
            freq = 0.3
            t = sim_time * freq * 2 * np.pi
            
            # 各个关节的正弦运动
            target_pos[:, 0] = np.sin(t) * 0.5           # joint1
            target_pos[:, 1] = -0.5 + np.sin(t * 0.7) * 0.3  # joint2
            target_pos[:, 2] = 1.0 + np.sin(t * 0.5) * 0.3   # joint3
            target_pos[:, 3] = np.sin(t * 0.8) * 0.4     # joint4
            target_pos[:, 4] = 0.5 + np.sin(t * 0.6) * 0.3   # joint5
            target_pos[:, 5] = np.sin(t * 1.2) * 0.5     # joint6
            
            # 执行一步
            self.step(target_pos)
            
            # 更新查看器
            if not self.headless:
                self.gym.step_graphics(self.sim)
                self.gym.draw_viewer(self.viewer, self.sim, True)
                self.gym.sync_frame_time(self.sim)
            
            sim_time += dt
            
    def cleanup(self):
        """清理资源"""
        if not self.headless:
            self.gym.destroy_viewer(self.viewer)
        self.gym.destroy_sim(self.sim)
        print("\n环境已清理")


def main():
    """主函数"""
    env = Elfin5Env(urdf_full_path, headless=False, num_envs=1)
    
    try:
        env.run()
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        env.cleanup()


if __name__ == "__main__":
    main()
