import sys
from isaacgym import gymapi
from isaacgym import gymutil
import numpy as np
import torch

# 强化学习任务的基类
class BaseTask():
    """
    RL 任务基类 - 所有机器人仿真任务的抽象基类
    
    功能说明:
    -----------
    这个类封装了 Isaac Gym 仿真的基础功能，包括:
    - 仿真世界的创建和管理
    - GPU/CPU 设备配置
    - 观察值、奖励、重置缓冲区的分配
    - 可视化查看器的设置
    
    子类需要实现的方法:
    -----------
    - reset_idx(): 重置指定环境
    - step(): 执行一步仿真
    - create_sim(): 创建仿真世界
    
    属性说明:
    -----------
    - obs_buf: 观察值缓冲区 (num_envs, num_obs)
    - rew_buf: 奖励缓冲区 (num_envs,)
    - reset_buf: 重置标志缓冲区 (num_envs,)
    - episode_length_buf: 回合长度计数器 (num_envs,)
    - privileged_obs_buf: 特权观察值（用于非对称 Actor-Critic）
    """

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        """
        初始化基类任务
        
        参数:
        -----------
        cfg : object
            配置对象，包含 env.num_envs, env.num_observations 等
        sim_params : gymapi.SimParams
            仿真参数（时间步长、重力等）
        physics_engine : gymapi.SimType
            物理引擎类型（必须是 PhysX）
        sim_device : str
            仿真设备，如 'cuda:0' 或 'cpu'
        headless : bool
            是否无头模式（不显示可视化窗口）
        """
        # 获取 Isaac Gym 实例
        self.gym = gymapi.acquire_gym()

        self.sim_params = sim_params
        self.physics_engine = physics_engine
        self.sim_device = sim_device
        # 解析设备字符串，获取设备类型和 ID
        sim_device_type, self.sim_device_id = gymutil.parse_device_str(self.sim_device)
        self.headless = headless

        # 环境设备配置规则:
        # 只有当仿真在 GPU 上且 use_gpu_pipeline=True 时，环境设备才使用 GPU
        # 否则 PhysX 会将张量复制到 CPU
        if sim_device_type=='cuda' and sim_params.use_gpu_pipeline:
            self.device = self.sim_device
        else:
            self.device = 'cpu'

        # 图形设备用于渲染，-1 表示不渲染
        self.graphics_device_id = self.sim_device_id
        if self.headless == True:
            self.graphics_device_id = -1

        # 从配置中读取环境参数
        self.num_envs = cfg.env.num_envs
        self.num_obs = cfg.env.num_observations
        self.num_privileged_obs = cfg.env.num_privileged_obs
        self.num_actions = cfg.env.num_actions

        # 禁用 PyTorch JIT 的性能分析模式（优化标志）
        torch._C._jit_set_profiling_mode(False)
        torch._C._jit_set_profiling_executor(False)

        # 分配缓冲区（张量）
        # 观察值缓冲区: (环境数量, 观察维度)
        self.obs_buf = torch.zeros(self.num_envs, self.num_obs, device=self.device, dtype=torch.float)
        # 奖励缓冲区: (环境数量,)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        # 重置标志缓冲区: 1 表示需要重置
        self.reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        # 回合长度计数器
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        # 超时标志缓冲区
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        
        # 特权观察值缓冲区（用于非对称训练，Critic 可以看到更多信息）
        if self.num_privileged_obs is not None:
            self.privileged_obs_buf = torch.zeros(self.num_envs, self.num_privileged_obs, device=self.device, dtype=torch.float)
        else: 
            self.privileged_obs_buf = None

        # 额外信息字典，用于记录训练统计信息
        self.extras = {}

        # 创建环境、仿真世界和查看器
        self.create_sim()
        self.gym.prepare_sim(self.sim)

        # 查看器同步标志（控制是否每帧都渲染）
        self.enable_viewer_sync = True
        self.viewer = None

        # 如果不是无头模式，设置键盘快捷键和相机
        if self.headless == False:
            # 创建查看器
            self.viewer = self.gym.create_viewer(
                self.sim, gymapi.CameraProperties())
            # 订阅键盘事件：ESC 退出
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_ESCAPE, "QUIT")
            # 订阅键盘事件：V 键切换查看器同步
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_V, "toggle_viewer_sync")

    def get_observations(self):
        """获取当前观察值"""
        return self.obs_buf
    
    def get_privileged_observations(self):
        """获取特权观察值（Critic 使用）"""
        return self.privileged_obs_buf

    def reset_idx(self, env_ids):
        """
        重置指定的环境
        
        参数:
        -----------
        env_ids : torch.Tensor
            需要重置的环境 ID 列表
            
        注意:
        -----------
        子类必须实现此方法
        """
        raise NotImplementedError

    def reset(self):
        """
        重置所有环境
        
        返回:
        -----------
        obs : torch.Tensor
            重置后的观察值
        privileged_obs : torch.Tensor
            重置后的特权观察值
        """
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        obs, privileged_obs, _, _, _ = self.step(torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False))
        return obs, privileged_obs

    def step(self, actions):
        """
        执行一步仿真
        
        参数:
        -----------
        actions : torch.Tensor
            动作张量，形状为 (num_envs, num_actions)
            
        返回:
        -----------
        通常返回 (obs, privileged_obs, reward, done, info)
        
        注意:
        -----------
        子类必须实现此方法
        """
        raise NotImplementedError

    def render(self, sync_frame_time=True):
        """
        渲染仿真画面
        
        参数:
        -----------
        sync_frame_time : bool
            是否同步帧时间（控制渲染速度）
        """
        if self.viewer:
            # 检查窗口是否被关闭
            if self.gym.query_viewer_has_closed(self.viewer):
                sys.exit()

            # 检查键盘事件
            for evt in self.gym.query_viewer_action_events(self.viewer):
                if evt.action == "QUIT" and evt.value > 0:
                    sys.exit()
                elif evt.action == "toggle_viewer_sync" and evt.value > 0:
                    # V 键切换同步模式
                    self.enable_viewer_sync = not self.enable_viewer_sync

            # 获取仿真结果
            if self.device != 'cpu':
                self.gym.fetch_results(self.sim, True)

            # 执行图形渲染
            if self.enable_viewer_sync:
                # 同步模式：正常渲染
                self.gym.step_graphics(self.sim)
                self.gym.draw_viewer(self.viewer, self.sim, True)
                if sync_frame_time:
                    self.gym.sync_frame_time(self.sim)
            else:
                # 非同步模式：只处理查看器事件，不渲染
                self.gym.poll_viewer_events(self.viewer)
