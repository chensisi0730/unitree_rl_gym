#!/usr/bin/env python3
"""
XBot-Arm 机械臂仿真运行脚本
使用Isaac Gym进行可视化仿真
"""

import os
import sys

# 获取项目根目录
LEGGED_GYM_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# XArm URDF路径
XARM_URDF_PATH = os.path.join(
    LEGGED_GYM_ROOT_DIR,
    "resources/robots/xarm_description/xarm_isaacgym.urdf"
)

def main():
    print("="*60)
    print("XBot-Arm 机械臂仿真环境")
    print("="*60)
    print(f"URDF路径: {XARM_URDF_PATH}")
    print()
    
    # 检查URDF文件是否存在
    if not os.path.exists(XARM_URDF_PATH):
        print(f"错误: URDF文件不存在: {XARM_URDF_PATH}")
        print("请确保已下载机械臂模型")
        sys.exit(1)
    
    # 导入并运行环境
    from simple_arm_env import SimpleArmEnv
    
    # 创建环境
    env = SimpleArmEnv(XARM_URDF_PATH, headless=False)
    
    try:
        # 运行仿真
        env.run()
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        env.cleanup()

if __name__ == "__main__":
    main()
