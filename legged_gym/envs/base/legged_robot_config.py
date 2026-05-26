from .base_config import BaseConfig

class LeggedRobotCfg(BaseConfig):
    """
    腿式机器人配置类 - 定义仿真、训练和控制的所有参数
    
    配置结构:
    -----------
    - env: 环境参数（并行环境数、观察维度等）
    - terrain: 地形参数（类型、摩擦、课程学习等）
    - commands: 速度命令参数（范围、重采样时间等）
    - init_state: 初始状态（位置、姿态、关节角度等）
    - control: 控制参数（PD增益、控制类型、decimation等）
    - asset: 机器人资源参数（URDF路径、碰撞设置等）
    - domain_rand: 域随机化参数（摩擦、质量、推力等）
    - rewards: 奖励函数参数（各项奖励的缩放系数）
    - normalization: 归一化参数（观察值和动作的裁剪范围）
    - noise: 观测噪声参数
    - viewer: 查看器相机参数
    - sim: 仿真参数（时间步长、物理引擎设置等）
    """
    
    class env:
        """环境配置"""
        num_envs = 4096              # 并行环境数量（影响训练速度和内存使用）
        num_observations = 48        # 观察值维度（Actor输入）
        num_privileged_obs = None    # 特权观察值维度（Critic输入，None表示对称训练）
        num_actions = 12             # 动作维度（关节数）
        env_spacing = 3.             # 环境间距（米），用于网格布局
        send_timeouts = True         # 是否发送超时信息给算法
        episode_length_s = 20        # 回合长度（秒）
        test = False                 # 测试模式（启用实时同步用于可视化）

    class terrain:
        """地形配置"""
        mesh_type = 'plane'          # 地形类型: 'none', 'plane', 'heightfield', 'trimesh'
        horizontal_scale = 0.1       # 水平缩放（米）
        vertical_scale = 0.005       # 垂直缩放（米）
        border_size = 25             # 边界大小（米）
        curriculum = True            # 是否启用地形课程学习
        static_friction = 1.0        # 静摩擦系数
        dynamic_friction = 1.0       # 动摩擦系数
        restitution = 0.             # 弹性系数（反弹）
        
        # 粗糙地形专用参数
        measure_heights = True       # 是否测量地形高度（用于感知）
        # 测量点 X 坐标（相对于机器人，单位：米）
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        # 测量点 Y 坐标
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        selected = False             # 是否选择唯一地形类型
        terrain_kwargs = None        # 地形参数字典
        max_init_terrain_level = 5   # 初始地形等级上限
        terrain_length = 8.          # 地形块长度（米）
        terrain_width = 8.           # 地形块宽度（米）
        num_rows = 10                # 地形行数（课程等级）
        num_cols = 20                # 地形列数（地形类型）
        # 地形类型比例: [平滑斜坡, 粗糙斜坡, 上楼梯, 下楼梯, 离散地形]
        terrain_proportions = [0.1, 0.1, 0.35, 0.25, 0.2]
        
        # 三角网格专用参数
        slope_treshold = 0.75        # 超过此阈值的斜坡将被修正为垂直面

    class commands:
        """速度命令配置"""
        curriculum = False           # 是否启用命令课程学习
        max_curriculum = 1.          # 命令课程最大难度
        num_commands = 4             # 命令维度: [vx, vy, yaw_rate, heading]
        resampling_time = 10.        # 命令重采样间隔（秒）
        heading_command = True       # 是否使用航向命令（否则直接使用角速度）
        
        class ranges:
            """命令范围 [最小值, 最大值]"""
            lin_vel_x = [-1.0, 1.0]   # X方向线速度（m/s）
            lin_vel_y = [-1.0, 1.0]   # Y方向线速度（m/s）
            ang_vel_yaw = [-1, 1]     # 偏航角速度（rad/s）
            heading = [-3.14, 3.14]   # 航向角（rad）

    class init_state:
        """初始状态配置"""
        pos = [0.0, 0.0, 1.]         # 初始位置 [x, y, z]（米）
        rot = [0.0, 0.0, 0.0, 1.0]   # 初始姿态四元数 [x, y, z, w]
        lin_vel = [0.0, 0.0, 0.0]    # 初始线速度 [x, y, z]（m/s）
        ang_vel = [0.0, 0.0, 0.0]    # 初始角速度 [x, y, z]（rad/s）
        default_joint_angles = {     # 默认关节角度（动作=0时的目标角度）
            "joint_a": 0., 
            "joint_b": 0.}

    class control:
        """控制配置"""
        control_type = 'P'           # 控制类型: 'P'=位置, 'V'=速度, 'T'=力矩
        
        # PD 控制器参数
        stiffness = {'joint_a': 10.0, 'joint_b': 15.}  # P增益（N*m/rad）
        damping = {'joint_a': 1.0, 'joint_b': 1.5}     # D增益（N*m*s/rad）
        
        # 动作缩放: 目标角度 = actionScale * action + defaultAngle
        action_scale = 0.5
        
        # Decimation: 每个策略步进包含的物理步进数
        # 控制频率 = 1/(dt * decimation)
        decimation = 4

    class asset:
        """机器人资源配置"""
        file = ""                    # URDF/ MJCF 文件路径
        name = "legged_robot"        # Actor 名称
        foot_name = "None"           # 脚部刚体名称（用于接触检测）
        penalize_contacts_on = []    # 需要惩罚碰撞的部位名称列表
        terminate_after_contacts_on = []  # 接触后终止回合的部位名称列表
        disable_gravity = False      # 是否禁用重力
        collapse_fixed_joints = True # 合并固定关节连接的刚体
        fix_base_link = False        # 是否固定基座
        default_dof_drive_mode = 3   # 默认驱动模式: 3=力/力矩控制
        self_collisions = 0          # 自碰撞: 0=启用, 1=禁用（位掩码）
        replace_cylinder_with_capsule = True  # 用胶囊体替代圆柱体（更快更稳定）
        flip_visual_attachments = True        # 翻转视觉附件（Y-up 到 Z-up）
        
        # 物理属性
        density = 0.001              # 密度
        angular_damping = 0.         # 角阻尼
        linear_damping = 0.          # 线阻尼
        max_angular_velocity = 1000. # 最大角速度
        max_linear_velocity = 1000.  # 最大线速度
        armature = 0.                # 电枢（电机惯量）
        thickness = 0.01             # 碰撞形状厚度

    class domain_rand:
        """域随机化配置（提高仿真到现实的迁移能力）"""
        randomize_friction = True    # 随机化摩擦
        friction_range = [0.5, 1.25] # 摩擦系数范围
        randomize_base_mass = False  # 随机化基座质量
        added_mass_range = [-1., 1.] # 质量增减范围（kg）
        push_robots = True           # 启用随机推力扰动
        push_interval_s = 15         # 推力间隔（秒）
        max_push_vel_xy = 1.         # 最大推力速度（m/s）

    class rewards:
        """奖励函数配置"""
        class scales:
            """各项奖励的缩放系数（0表示禁用）"""
            termination = -0.0         # 终止惩罚
            tracking_lin_vel = 1.0     # 线速度跟踪奖励
            tracking_ang_vel = 0.5     # 角速度跟踪奖励
            lin_vel_z = -2.0           # Z轴速度惩罚（防止跳动）
            ang_vel_xy = -0.05         # XY轴角速度惩罚（防止摇晃）
            orientation = -0.          # 姿态偏离水平惩罚
            torques = -0.00001         # 力矩惩罚（能量效率）
            dof_vel = -0.              # 关节速度惩罚
            dof_acc = -2.5e-7          # 关节加速度惩罚
            base_height = -0.          # 基座高度偏离惩罚
            feet_air_time = 1.0        # 脚部悬空时间奖励（步态）
            collision = -1.            # 碰撞惩罚
            feet_stumble = -0.0        # 脚部绊倒惩罚
            action_rate = -0.01        # 动作变化率惩罚
            stand_still = -0.          # 零命令时运动惩罚

        only_positive_rewards = True  # 是否只保留正奖励（裁剪负值）
        tracking_sigma = 0.25         # 跟踪奖励的高斯宽度
        soft_dof_pos_limit = 1.       # 软关节位置限制（相对于URDF限制的百分比）
        soft_dof_vel_limit = 1.       # 软关节速度限制
        soft_torque_limit = 1.        # 软力矩限制
        base_height_target = 1.       # 目标基座高度（米）
        max_contact_force = 100.      # 最大接触力（超过则惩罚）

    class normalization:
        """归一化配置"""
        class obs_scales:
            """观察值缩放系数（用于归一化）"""
            lin_vel = 2.0              # 线速度缩放
            ang_vel = 0.25             # 角速度缩放
            dof_pos = 1.0              # 关节位置缩放
            dof_vel = 0.05             # 关节速度缩放
            height_measurements = 5.0  # 高度测量缩放
        
        clip_observations = 100.      # 观察值裁剪范围
        clip_actions = 100.           # 动作裁剪范围

    class noise:
        """观测噪声配置（模拟传感器噪声）"""
        add_noise = True              # 是否添加噪声
        noise_level = 1.0             # 噪声等级（缩放其他值）
        
        class noise_scales:
            """各项观察值的噪声标准差"""
            dof_pos = 0.01             # 关节位置噪声（rad）
            dof_vel = 1.5              # 关节速度噪声（rad/s）
            lin_vel = 0.1              # 线速度噪声（m/s）
            ang_vel = 0.2              # 角速度噪声（rad/s）
            gravity = 0.05             # 重力方向噪声
            height_measurements = 0.1  # 高度测量噪声

    class viewer:
        """查看器相机配置"""
        ref_env = 0                   # 参考环境ID
        pos = [10, 0, 6]              # 相机位置 [x, y, z]（米）
        lookat = [11., 5, 3.]         # 相机朝向点 [x, y, z]（米）

    class sim:
        """仿真参数配置"""
        dt = 0.005                    # 仿真时间步长（秒）
        substeps = 1                  # 子步数
        gravity = [0., 0., -9.81]     # 重力加速度 [x, y, z]（m/s^2）
        up_axis = 1                   # 上轴: 0=Y-up, 1=Z-up

        class physx:
            """PhysX物理引擎参数"""
            num_threads = 10              # 物理计算线程数
            solver_type = 1               # 求解器类型: 0=PGS, 1=TGS
            num_position_iterations = 4   # 位置迭代次数
            num_velocity_iterations = 0   # 速度迭代次数
            contact_offset = 0.01         # 接触偏移（米）
            rest_offset = 0.0             # 静止偏移（米）
            bounce_threshold_velocity = 0.5  # 反弹阈值速度（m/s）
            max_depenetration_velocity = 1.0 # 最大穿透恢复速度
            max_gpu_contact_pairs = 2**23    # 最大GPU接触对数
            default_buffer_size_multiplier = 5  # 缓冲区大小乘数
            contact_collection = 2        # 接触收集: 0=从不, 1=最后子步, 2=所有子步

class LeggedRobotCfgPPO(BaseConfig):
    """
    PPO 训练算法配置
    
    配置结构:
    -----------
    - policy: 策略网络架构（Actor和Critic的隐藏层）
    - algorithm: PPO算法参数（学习率、裁剪参数等）
    """
    
    seed = 1                          # 随机种子
    runner_class_name = 'OnPolicyRunner'  # 训练器类名

    class runner:
        algorithm_class_name = 'PPO' # PPO算法类名
        num_steps_per_env = 24
        save_interval = 50
        resume = False
    
    class policy:
        """策略网络配置"""
        init_noise_std = 1.0          # 初始动作噪声标准差
        actor_hidden_dims = [512, 256, 128]   # Actor隐藏层维度
        critic_hidden_dims = [512, 256, 128]  # Critic隐藏层维度
        activation = 'elu'            # 激活函数: elu, relu, selu, lrelu, tanh, sigmoid
        
        # 仅用于 ActorCriticRecurrent（LSTM）
        # rnn_type = 'lstm'
        # rnn_hidden_size = 512
        # rnn_num_layers = 1
        
    class algorithm:
        """PPO算法参数"""
        # 训练参数
        value_loss_coef = 1.0         # 价值损失系数
        use_clipped_value_loss = True # 是否使用裁剪的价值损失
        clip_param = 0.2              # PPO裁剪参数 epsilon
        entropy_coef = 0.01           # 熵奖励系数（鼓励探索）
        num_learning_epochs = 5       # 每次更新的学习轮数
        num_mini_batches = 4          # mini-batch数量
        learning_rate = 1.e-3         # 学习率
        schedule = 'adaptive'         # 学习率调度: 'adaptive' 或 'fixed'
        gamma = 0.99                  # 折扣因子
        lam = 0.95                    # GAE lambda
        desired_kl = 0.01             # 目标KL散度（用于自适应学习率）
        max_grad_norm = 1.            # 梯度裁剪范数
