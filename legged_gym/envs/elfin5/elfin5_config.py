from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class Elfin5Cfg(LeggedRobotCfg):
    """Elfin5 机械臂 + 夹爪训练配置"""

    class env(LeggedRobotCfg.env):
        num_envs = 4096
        num_observations = 25
        num_privileged_obs = 28
        num_actions = 8
        env_spacing = 2.0
        episode_length_s = 10.0

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = 'plane'
        measure_heights = False

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.45]
        default_joint_angles = {
            'elfin_joint1': 0.0,
            'elfin_joint2': -0.5,
            'elfin_joint3': 1.0,
            'elfin_joint4': 0.0,
            'elfin_joint5': 0.5,
            'elfin_joint6': 0.0,
            'gripper_left_joint': 0.02,
            'gripper_right_joint': 0.02,
        }

    class control(LeggedRobotCfg.control):
        control_type = 'P'
        stiffness = {
            'elfin_joint1': 400, 'elfin_joint2': 400, 'elfin_joint3': 400,
            'elfin_joint4': 400, 'elfin_joint5': 400, 'elfin_joint6': 400,
            'gripper_left_joint': 200, 'gripper_right_joint': 200,
        }
        damping = {
            'elfin_joint1': 40, 'elfin_joint2': 40, 'elfin_joint3': 40,
            'elfin_joint4': 40, 'elfin_joint5': 40, 'elfin_joint6': 40,
            'gripper_left_joint': 20, 'gripper_right_joint': 20,
        }
        action_scale = 0.5
        decimation = 4

    class asset(LeggedRobotCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/elfin_model-main/urdf/elfin5_with_gripper.urdf'
        name = "elfin5"
        foot_name = "tcp"
        penalize_contacts_on = []
        terminate_after_contacts_on = []
        self_collisions = 1
        flip_visual_attachments = False

    class commands(LeggedRobotCfg.commands):
        curriculum = False
        max_curriculum = 1.0
        num_commands = 3
        resampling_time = 5.0
        class ranges:
            lin_vel_x = [-0.5, 0.5]
            lin_vel_y = [-0.5, 0.5]
            ang_vel_yaw = [-0.3, 0.3]

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.5, 1.5]
        randomize_base_mass = True
        added_mass_range = [-0.2, 0.2]
        push_robots = False

    class rewards(LeggedRobotCfg.rewards):
        class scales(LeggedRobotCfg.rewards.scales):
            tracking_lin_vel = 0.0
            tracking_ang_vel = 0.0
            lin_vel_z = 0.0
            ang_vel_xy = 0.0
            orientation = 0.0
            base_height = 0.0
            torques = -1e-2
            dof_vel = -1e-3
            dof_acc = -2.5e-7
            dof_pos_limits = -10.0
            action_rate = -0.01
            collision = 0.0
            feet_air_time = 0.0
            feet_stumble = 0.0
            stand_still = 0.0
            termination = 0.0
            tracking_ee_pos = 2.0
            gripper_reward = 0.5
            alive = 0.1

    class normalization(LeggedRobotCfg.normalization):
        class obs_scales(LeggedRobotCfg.normalization.obs_scales):
            lin_vel = 1.0
            ang_vel = 1.0
            dof_pos = 1.0
            dof_vel = 0.05
            ee_pos = 1.0
        clip_observations = 100.
        clip_actions = 1.0

    class noise(LeggedRobotCfg.noise):
        add_noise = True
        noise_level = 1.0
        class noise_scales:
            dof_pos = 0.01
            dof_vel = 0.1
            ee_pos = 0.01
            lin_vel = 0.1
            ang_vel = 0.1
            gravity = 0.05


class Elfin5CfgPPO(LeggedRobotCfgPPO):
    class runner(LeggedRobotCfgPPO.runner):
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'PPO'
        num_steps_per_env = 24
        max_iterations = 3000
        save_interval = 200
        experiment_name = 'elfin5'
        run_name = ''
        load_run = -1
        resume = False

    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 1.0
        actor_hidden_dims = [256, 256, 128]
        critic_hidden_dims = [256, 256, 128]
        activation = 'elu'

    class algorithm(LeggedRobotCfgPPO.algorithm):
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 1.e-3
        schedule = 'adaptive'
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.0
