#!/usr/bin/env python3
"""
RobotArm (bmirobot) 双臂机械臂仿真环境
使用 Isaac Gym 进行可视化仿真

注意: 此 URDF 使用 package:// 路径引用 mesh，Isaac Gym 无法直接加载。
本脚本使用几何体替代 mesh 进行可视化。
"""

import os
import sys
import numpy as np

# 获取项目根目录
LEGGED_GYM_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# 机械臂 URDF 路径
ROBOTARM_URDF_PATH = os.path.join(
    LEGGED_GYM_ROOT_DIR,
    "resources/robotarm_description.urdf"
)

# 检查 URDF 文件是否存在
if not os.path.exists(ROBOTARM_URDF_PATH):
    print(f"错误: URDF 文件不存在: {ROBOTARM_URDF_PATH}")
    sys.exit(1)

print("="*60)
print("RobotArm (bmirobot) 双臂机械臂仿真环境")
print("="*60)
print(f"URDF 路径: {ROBOTARM_URDF_PATH}")
print()
print("注意: 此 URDF 使用 ROS package:// 路径引用 mesh 文件。")
print("      Isaac Gym 不支持这种格式，需要使用几何体替代或修改 URDF。")
print()

# 导入 Isaac Gym
from isaacgym import gymapi, gymutil, gymtorch


class RobotArmEnv:
    """双臂机械臂仿真环境"""
    
    def __init__(self, urdf_path, headless=False):
        """
        初始化双臂机械臂环境
        
        参数:
            urdf_path: 机械臂 URDF 文件路径
            headless: 是否无头模式运行
        """
        self.headless = headless
        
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
        
        # 创建仿真
        self.sim = self.gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
        
        if self.sim is None:
            print("Failed to create sim")
            sys.exit(1)
        
        # 创建查看器
        self.viewer = None
        if not headless:
            self.viewer = self.gym.create_viewer(self.sim, gymapi.CameraProperties())
            if self.viewer is None:
                print("Failed to create viewer")
                sys.exit(1)
            
            # 设置相机位置
            cam_pos = gymapi.Vec3(2.0, 2.0, 2.0)
            cam_target = gymapi.Vec3(0.0, 0.0, 0.5)
            self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)
        
        # 创建环境
        self._create_ground()
        
        # 由于 URDF 使用 package:// 路径，我们创建简化版机械臂
        print("创建简化版双臂机械臂（使用几何体替代 mesh）...")
        self._create_simple_dual_arm()
        
        print("环境创建完成！")
        
    def _create_ground(self):
        """创建地板"""
        # 地面平面参数
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0, 0, 1)
        plane_params.distance = 0
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        
        # 添加地面
        self.gym.add_ground(self.sim, plane_params)
        
        # 创建环境
        env_spacing = 5.0
        lower = gymapi.Vec3(-env_spacing, -env_spacing, 0.0)
        upper = gymapi.Vec3(env_spacing, env_spacing, env_spacing)
        
        self.env = self.gym.create_env(self.sim, lower, upper, 1)
        
    def _create_simple_dual_arm(self):
        """创建简化版双臂机械臂（使用几何体）"""
        
        # 创建基座
        base_opts = gymapi.AssetOptions()
        base_opts.fix_base_link = True
        base_asset = self.gym.create_box(self.sim, 0.5, 0.3, 0.1, base_opts)
        
        base_pose = gymapi.Transform()
        base_pose.p = gymapi.Vec3(0.0, 0.0, 0.05)
        base_actor = self.gym.create_actor(self.env, base_asset, base_pose, "base", 0, 0)
        
        # 设置基座颜色（灰色）
        base_color = gymapi.Vec3(0.5, 0.5, 0.5)
        self.gym.set_rigid_body_color(self.env, base_actor, 0, gymapi.MESH_VISUAL, base_color)
        
        # 创建右臂（7个圆柱体表示关节）
        self._create_arm("right", gymapi.Vec3(0.22, 0, 0.1))
        
        # 创建左臂（7个圆柱体表示关节）
        self._create_arm("left", gymapi.Vec3(-0.03, 0, 0.1))
        
        print("双臂机械臂创建完成！")
        print("  - 右臂：7个关节")
        print("  - 左臂：7个关节")
        
    def _create_arm(self, name, base_pos):
        """
        创建单臂
        
        参数:
            name: "right" 或 "left"
            base_pos: 基座位置
        """
        # 关节颜色
        colors = [
            gymapi.Vec3(1.0, 0.42, 0.04),  # 橙色
            gymapi.Vec3(0.0, 0.0, 0.0),     # 黑色
            gymapi.Vec3(1.0, 0.42, 0.04),   # 橙色
            gymapi.Vec3(0.0, 0.0, 0.0),     # 黑色
            gymapi.Vec3(1.0, 0.42, 0.04),   # 橙色
            gymapi.Vec3(0.0, 0.0, 0.0),     # 黑色
            gymapi.Vec3(1.0, 0.42, 0.04),   # 橙色
        ]
        
        # 创建关节连杆
        link_length = 0.15
        link_radius = 0.03
        
        for i in range(7):
            link_opts = gymapi.AssetOptions()
            link_opts.fix_base_link = (i == 0)  # 第一个关节固定
            link_asset = self.gym.create_cylinder(self.sim, link_radius, link_length, link_opts)
            
            link_pose = gymapi.Transform()
            link_pose.p = gymapi.Vec3(
                base_pos.x,
                base_pos.y,
                base_pos.z + i * link_length
            )
            link_pose.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(1, 0, 0), 1.5708)
            
            link_actor = self.gym.create_actor(
                self.env, link_asset, link_pose, f"{name}_link{i+1}", 0, 0
            )
            
            # 设置颜色
            self.gym.set_rigid_body_color(
                self.env, link_actor, 0, gymapi.MESH_VISUAL, colors[i]
            )
        
    def run(self):
        """运行仿真循环"""
        print("\n运行仿真...")
        print("按键说明:")
        print("  ESC - 退出")
        
        sim_time = 0
        dt = 1/60
        
        while True:
            # 检查退出
            if not self.headless:
                if self.gym.query_viewer_has_closed(self.viewer):
                    break
                
                self.gym.poll_viewer_events(self.viewer)
            
            # 步进仿真
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            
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
        print("环境已清理")


def main():
    """主函数"""
    env = RobotArmEnv(ROBOTARM_URDF_PATH, headless=False)
    
    try:
        env.run()
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        env.cleanup()


if __name__ == "__main__":
    main()
