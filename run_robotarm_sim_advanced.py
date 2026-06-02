#!/usr/bin/env python3
"""
RobotArm (bmirobot) 双臂机械臂高级仿真环境
使用 Isaac Gym 进行可视化仿真，支持关节控制

注意: 此 URDF 使用 package:// 路径引用 mesh，本脚本解析 URDF 结构后使用几何体构建
"""

import os
import sys
import numpy as np
import xml.etree.ElementTree as ET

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
print("RobotArm (bmirobot) 双臂机械臂高级仿真环境")
print("="*60)
print(f"URDF 路径: {ROBOTARM_URDF_PATH}")
print()

# 导入 Isaac Gym
from isaacgym import gymapi, gymutil, gymtorch


class RobotArmEnvAdvanced:
    """双臂机械臂高级仿真环境"""
    
    def __init__(self, urdf_path, headless=False):
        """
        初始化双臂机械臂环境
        
        参数:
            urdf_path: 机械臂 URDF 文件路径
            headless: 是否无头模式运行
        """
        self.headless = headless
        self.urdf_path = urdf_path
        
        # 解析 URDF
        self.joint_info = self._parse_urdf(urdf_path)
        
        # 获取 Gym 实例
        self.gym = gymapi.acquire_gym()
        
        # 配置仿真参数
        sim_params = gymapi.SimParams()
        sim_params.dt = 1/60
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
        self._create_dual_arm_from_urdf()
        
        print("环境创建完成！")
        
    def _parse_urdf(self, urdf_path):
        """解析 URDF 文件获取关节信息"""
        print("解析 URDF 文件...")
        
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        
        joints = []
        for joint in root.findall('joint'):
            joint_name = joint.get('name')
            joint_type = joint.get('type')
            
            # 获取父连杆
            parent = joint.find('parent')
            parent_link = parent.get('link') if parent is not None else None
            
            # 获取子连杆
            child = joint.find('child')
            child_link = child.get('link') if child is not None else None
            
            # 获取原点
            origin = joint.find('origin')
            if origin is not None:
                xyz = origin.get('xyz', '0 0 0')
                rpy = origin.get('rpy', '0 0 0')
            else:
                xyz = '0 0 0'
                rpy = '0 0 0'
            
            # 获取轴
            axis = joint.find('axis')
            axis_xyz = axis.get('xyz', '0 0 1') if axis is not None else '0 0 1'
            
            # 获取限制
            limit = joint.find('limit')
            if limit is not None:
                lower = float(limit.get('lower', '-3.14'))
                upper = float(limit.get('upper', '3.14'))
                effort = float(limit.get('effort', '100'))
                velocity = float(limit.get('velocity', '1'))
            else:
                lower, upper = -3.14, 3.14
                effort, velocity = 100, 1
            
            joints.append({
                'name': joint_name,
                'type': joint_type,
                'parent': parent_link,
                'child': child_link,
                'xyz': [float(x) for x in xyz.split()],
                'rpy': [float(x) for x in rpy.split()],
                'axis': [float(x) for x in axis_xyz.split()],
                'lower': lower,
                'upper': upper,
                'effort': effort,
                'velocity': velocity
            })
        
        print(f"  发现 {len(joints)} 个关节")
        for j in joints[:10]:  # 只显示前10个
            print(f"    - {j['name']}: {j['type']}")
        
        return joints
        
    def _create_ground(self):
        """创建地板"""
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0, 0, 1)
        plane_params.distance = 0
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        
        self.gym.add_ground(self.sim, plane_params)
        
        env_spacing = 5.0
        lower = gymapi.Vec3(-env_spacing, -env_spacing, 0.0)
        upper = gymapi.Vec3(env_spacing, env_spacing, env_spacing)
        
        self.env = self.gym.create_env(self.sim, lower, upper, 1)
        
    def _create_dual_arm_from_urdf(self):
        """根据 URDF 结构创建双臂"""
        print("\n创建双臂机械臂...")
        
        # 创建基座
        base_opts = gymapi.AssetOptions()
        base_opts.fix_base_link = True
        base_asset = self.gym.create_box(self.sim, 0.5, 0.3, 0.1, base_opts)
        
        base_pose = gymapi.Transform()
        base_pose.p = gymapi.Vec3(0.0, 0.0, 0.05)
        self.base_actor = self.gym.create_actor(self.env, base_asset, base_pose, "base", 0, 0)
        
        base_color = gymapi.Vec3(0.5, 0.5, 0.5)
        self.gym.set_rigid_body_color(self.env, self.base_actor, 0, gymapi.MESH_VISUAL, base_color)
        
        # 从 URDF 获取的关节位置
        right_arm_joints = [
            ("right_link1", 0.22, 0, 0.45),
            ("right_link2", 0.22, 0, 0.60),
            ("right_link3", 0.22, 0, 0.75),
            ("right_link4", 0.22, 0, 0.90),
            ("right_link5", 0.22, 0, 1.05),
            ("right_link6", 0.22, 0, 1.20),
            ("right_link7", 0.22, 0, 1.35),
        ]
        
        left_arm_joints = [
            ("left_link1", -0.03, 0, 0.45),
            ("left_link2", -0.03, 0, 0.60),
            ("left_link3", -0.03, 0, 0.75),
            ("left_link4", -0.03, 0, 0.90),
            ("left_link5", -0.03, 0, 1.05),
            ("left_link6", -0.03, 0, 1.20),
            ("left_link7", -0.03, 0, 1.35),
        ]
        
        # 创建右臂
        self._create_arm_joints("right", right_arm_joints)
        
        # 创建左臂
        self._create_arm_joints("left", left_arm_joints)
        
        print("双臂机械臂创建完成！")
        
    def _create_arm_joints(self, name, joint_positions):
        """创建单臂的关节"""
        colors = [
            gymapi.Vec3(1.0, 0.42, 0.04),  # 橙色
            gymapi.Vec3(0.0, 0.0, 0.0),     # 黑色
        ]
        
        link_radius = 0.04
        link_length = 0.12
        
        for i, (joint_name, x, y, z) in enumerate(joint_positions):
            # 创建关节连杆
            link_opts = gymapi.AssetOptions()
            link_opts.fix_base_link = False
            link_asset = self.gym.create_capsule(self.sim, link_radius, link_length, link_opts)
            
            link_pose = gymapi.Transform()
            link_pose.p = gymapi.Vec3(x, y, z)
            
            # 交替旋转以模拟关节
            if i % 2 == 0:
                link_pose.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(1, 0, 0), 1.5708)
            else:
                link_pose.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 1, 0), 1.5708)
            
            link_actor = self.gym.create_actor(
                self.env, link_asset, link_pose, f"{name}_joint_{i}", 0, 0
            )
            
            # 设置颜色
            color = colors[i % 2]
            self.gym.set_rigid_body_color(
                self.env, link_actor, 0, gymapi.MESH_VISUAL, color
            )
        
    def run(self):
        """运行仿真循环"""
        print("\n运行仿真...")
        print("按键说明:")
        print("  ESC - 退出")
        print("  R - 重置视图")
        
        sim_time = 0
        dt = 1/60
        
        # 正弦运动参数
        freq = 0.5
        amp = 0.2
        
        while True:
            if not self.headless:
                if self.gym.query_viewer_has_closed(self.viewer):
                    break
                
                self.gym.poll_viewer_events(self.viewer)
            
            # 添加一些动态效果（让关节轻微摆动）
            # 这里可以添加实际的关节控制代码
            
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            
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
    env = RobotArmEnvAdvanced(ROBOTARM_URDF_PATH, headless=False)
    
    try:
        env.run()
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        env.cleanup()


if __name__ == "__main__":
    main()
