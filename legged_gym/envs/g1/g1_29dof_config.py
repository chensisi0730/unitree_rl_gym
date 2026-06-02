from legged_gym.envs.g1.g1_config import G1RoughCfg, G1RoughCfgPPO

class G1_29dofRoughCfg( G1RoughCfg ):
    class env(G1RoughCfg.env):
        num_actions = 29
        num_observations = 98
        num_privileged_obs = 101

    class asset( G1RoughCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/g1_description/g1_29dof.urdf'
    
    class init_state( G1RoughCfg.init_state ):
        default_joint_angles = {
           'left_hip_yaw_joint' : 0. ,   
           'left_hip_roll_joint' : 0,               
           'left_hip_pitch_joint' : -0.1,         
           'left_knee_joint' : 0.3,       
           'left_ankle_pitch_joint' : -0.2,     
           'left_ankle_roll_joint' : 0,     
           'right_hip_yaw_joint' : 0., 
           'right_hip_roll_joint' : 0, 
           'right_hip_pitch_joint' : -0.1,                                       
           'right_knee_joint' : 0.3,                                             
           'right_ankle_pitch_joint': -0.2,                              
           'right_ankle_roll_joint' : 0,       
           'waist_yaw_joint' : 0.,
           'waist_roll_joint' : 0.,
           'waist_pitch_joint' : 0.,
           'left_shoulder_pitch_joint' : 0.,
           'left_shoulder_roll_joint' : 0.1,
           'left_shoulder_yaw_joint' : 0.,
           'left_elbow_joint' : 0.3,
           'left_wrist_roll_joint' : 0.,
           'left_wrist_pitch_joint' : 0.,
           'left_wrist_yaw_joint' : 0.,
           'right_shoulder_pitch_joint' : 0.,
           'right_shoulder_roll_joint' : -0.1,
           'right_shoulder_yaw_joint' : 0.,
           'right_elbow_joint' : 0.3,
           'right_wrist_roll_joint' : 0.,
           'right_wrist_pitch_joint' : 0.,
           'right_wrist_yaw_joint' : 0.,
        }

    class control( G1RoughCfg.control ):
        stiffness = {
            'hip_yaw': 100,
            'hip_roll': 100,
            'hip_pitch': 100,
            'knee': 150,
            'ankle': 40,
            'waist': 100,
            'shoulder': 40,
            'elbow': 40,
            'wrist': 10,
        }
        damping = {
            'hip_yaw': 2,
            'hip_roll': 2,
            'hip_pitch': 2,
            'knee': 4,
            'ankle': 2,
            'waist': 2,
            'shoulder': 2,
            'elbow': 2,
            'wrist': 1,
        }

    class rewards( G1RoughCfg.rewards ):
        only_positive_rewards = False

class G1_29dofRoughCfgPPO( G1RoughCfgPPO ):
    class runner( G1RoughCfgPPO.runner ):
        run_name = ''
        experiment_name = 'g1_29dof'
