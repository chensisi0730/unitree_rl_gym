#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elfin5 机械臂训练配置
"""

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class Elfin5Cfg(LeggedRobotCfg):
    """Elfin5 机械臂配置"""
    
    class env:
        num_envs = 4096
        num_observations = 15  # 6(joint_pos) + 6(joint_vel) + 3(ee_pos)
        num_privileged_obs = 18  # 额外: 3(target_pos) + 3(ee_force) + 6(prev_action) + 6(error)
        num_actions = 8  # 6(arm) + 2(gripper)
        env_spacing = 2.0
        send_timeouts = True
        episode_length_s = 10.0
    
    class terrain:
        mesh_type = 'plane'
        measure_heights = False
    
    class init_state:
        pos = [0.0, 0.0, 0.0]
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
    
    class control:
        control_type = 'P'
        stiffness = {'joint': 400.0, 'gripper': 200.0}
        damping = {'joint': 40.0, 'gripper': 20.0}
        action_scale = 0.5
        decimation = 2
    
    class asset:
        file = '{LEGGED_GYM_ROOT_DIR}/elfin_model-main/urdf/elfin5_with_gripper.urdf'
        name = "elfin5"
        foot_name = "tcp"
        penalize_contacts_on = []
        terminate_after_contacts_on = []
        self_collisions = 1
        flip_visual_attachments = False
    
    class rewards:
        class scales:
            tracking_pos = 1.0
            tracking_rot = 0.5
            action_rate = -0.01
            joint_limits = -1.0
            gripper = 0.1
            alive = 0.1
        only_positive_rewards = False
    
    class domain_rand:
        randomize_friction = True
        friction_range = [0.5, 1.25]
        randomize_base_mass = True
        added_mass_range = [-0.5, 0.5]
        push_robots = False
    
    class noise:
        add_noise = True
        noise_level = 1.0
        class noise_scales:
            dof_pos = 0.01
            dof_vel = 0.1
            ee_pos = 0.01
    
    class commands:
        curriculum = False
        max_curriculum = 1.0
        num_commands = 3  # x, y, z
        resampling_time = 5.0
        class ranges:
            pos_x = [-0.5, 0.5]
            pos_y = [-0.5, 0.5]
            pos_z = [0.2, 0.8]


class Elfin5CfgPPO(LeggedRobotCfgPPO):
    """Elfin5 PPO 训练配置"""
    
    class runner:
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'PPO'
        num_steps_per_env = 24
        max_iterations = 1500
        save_interval = 100
        experiment_name = 'elfin5'
        run_name = ''
        load_run = -1
        resume = False
        teacher_student = False
    
    class policy:
        init_noise_std = 1.0
        actor_hidden_dims = [256, 256, 128]
        critic_hidden_dims = [256, 256, 128]
        activation = 'elu'
    
    class algorithm:
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 1e-3
        schedule = 'adaptive'
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.0
