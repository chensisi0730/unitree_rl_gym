"""
简单的机械臂仿真环境
包含：地板 + 机械臂
可用于测试和验证机械臂URDF
"""

import sys
import numpy as np
from isaacgym import gymapi, gymutil, gymtorch
import torch

class SimpleArmEnv:
    def __init__(self, urdf_path, headless=False):
        """
        初始化简单机械臂环境
        
        参数:
            urdf_path: 机械臂URDF文件路径
            headless: 是否无头模式运行
        """
        self.headless = headless
        
        # 获取Gym实例
        self.gym = gymapi.acquire_gym()
        
        # 配置仿真参数
        sim_params = gymapi.SimParams()
        sim_params.dt = 1/60  # 60Hz
        sim_params.substeps = 2
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        
        # PhysX参数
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
            sys.exit()
        
        # 创建查看器
        self.viewer = None
        if not headless:
            self.viewer = self.gym.create_viewer(self.sim, gymapi.CameraProperties())
            if self.viewer is None:
                print("Failed to create viewer")
                sys.exit()
            
            # 设置相机位置
            cam_pos = gymapi.Vec3(2.0, 2.0, 2.0)
            cam_target = gymapi.Vec3(0.0, 0.0, 0.5)
            self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)
        
        # 创建环境
        self._create_ground()
        self._load_arm(urdf_path)
        
        print(f"环境创建完成！加载的机械臂: {urdf_path}")
        
    def _create_ground(self):
        """创建地板"""
        # 地面平面参数
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0, 0, 1)  # Z轴向上
        plane_params.distance = 0
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        
        # 添加地面
        self.gym.add_ground(self.sim, plane_params)
        
        # 创建地面纹理（可选）
        self._create_ground_visual()
        
    def _create_ground_visual(self):
        """创建地板视觉（网格）"""
        # 创建环境
        env_spacing = 5.0
        lower = gymapi.Vec3(-env_spacing, -env_spacing, 0.0)
        upper = gymapi.Vec3(env_spacing, env_spacing, env_spacing)
        
        self.env = self.gym.create_env(self.sim, lower, upper, 1)
        
    def _load_arm(self, urdf_path):
        """加载机械臂"""
        # 配置资源加载选项
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True  # 固定基座
        asset_options.flip_visual_attachments = False
        asset_options.collapse_fixed_joints = False
        asset_options.disable_gravity = False
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_POS  # 位置控制
        
        # 加载URDF
        import os
        asset_root = os.path.dirname(urdf_path)
        asset_file = os.path.basename(urdf_path)
        
        print(f"Loading URDF from: {asset_root}/{asset_file}")
        
        self.arm_asset = self.gym.load_asset(
            self.sim, 
            asset_root, 
            asset_file, 
            asset_options
        )
        
        if self.arm_asset is None:
            print(f"Failed to load arm from {urdf_path}")
            sys.exit()
        
        # 获取关节信息
        self.num_dof = self.gym.get_asset_dof_count(self.arm_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(self.arm_asset)
        
        print(f"机械臂加载成功!")
        print(f"  - 关节数量: {self.num_dof}")
        print(f"  - 刚体数量: {self.num_bodies}")
        
        # 获取关节名称
        dof_names = self.gym.get_asset_dof_names(self.arm_asset)
        print(f"  - 关节名称: {dof_names}")
        
        # 放置机械臂
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(0.0, 0.0, 0.0)  # 放在地面上
        start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
        
        self.arm_actor = self.gym.create_actor(
            self.env,
            self.arm_asset,
            start_pose,
            "arm",
            0,
            1
        )
        
        # 设置关节属性
        dof_props = self.gym.get_actor_dof_properties(self.env, self.arm_actor)
        
        # 配置PD控制
        for i in range(self.num_dof):
            dof_props['driveMode'][i] = gymapi.DOF_MODE_POS
            dof_props['stiffness'][i] = 100.0  # P增益
            dof_props['damping'][i] = 10.0     # D增益
            
        self.gym.set_actor_dof_properties(self.env, self.arm_actor, dof_props)
        
        # 初始化关节位置为0
        self.default_dof_pos = np.zeros(self.num_dof, dtype=np.float32)
        self.gym.set_actor_dof_position_targets(self.env, self.arm_actor, self.default_dof_pos)
        
    def run(self):
        """运行仿真循环"""
        print("\n运行仿真...")
        print("按键说明:")
        print("  ESC - 退出")
        print("  R - 重置关节位置")
        print("  1-9 - 设置对应关节位置")
        
        # 仿真时间
        sim_time = 0
        dt = 1/60
        
        # 关节目标位置
        target_pos = np.zeros(self.num_dof, dtype=np.float32)
        
        while True:
            # 检查退出
            if not self.headless:
                if self.gym.query_viewer_has_closed(self.viewer):
                    break
                
                # 处理键盘事件
                for evt in self.gym.query_viewer_action_events(self.viewer):
                    if evt.action == "QUIT" and evt.value > 0:
                        return
                
                # 检查按键
                self.gym.poll_viewer_events(self.viewer)
            
            # 简单的正弦运动演示
            if sim_time > 1.0:  # 1秒后开始运动
                for i in range(self.num_dof):
                    target_pos[i] = 0.3 * np.sin(2 * np.pi * 0.5 * sim_time + i * 0.5)
                
                self.gym.set_actor_dof_position_targets(self.env, self.arm_actor, target_pos)
            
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
    # 默认使用G1的URDF作为示例（你可以替换为任何机械臂URDF）
    import os
    
    # 获取项目根目录
    legged_gym_root = os.path.dirname(os.path.abspath(__file__))
    
    # 机械臂URDF路径 - 这里使用G1的23dof版本作为示例
    # 你可以替换为华研机械臂的URDF路径
    urdf_path = os.path.join(
        legged_gym_root,
        "resources/robots/g1_description/g1_23dof.urdf"
    )
    
    # 或者使用命令行参数指定URDF
    if len(sys.argv) > 1:
        urdf_path = sys.argv[1]
    
    print(f"="*50)
    print(f"简单机械臂仿真环境")
    print(f"="*50)
    print(f"URDF路径: {urdf_path}")
    
    # 创建环境
    env = SimpleArmEnv(urdf_path, headless=False)
    
    try:
        # 运行仿真
        env.run()
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        env.cleanup()


if __name__ == "__main__":
    main()
