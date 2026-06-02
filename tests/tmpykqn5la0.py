import sys, os
os.chdir('/home/css/work/robot/unitree_rl_gym')
sys.path.insert(0, '/home/css/work/robot/unitree_rl_gym')
import isaacgym
from isaacgym import gymapi
from legged_gym.envs import *
from legged_gym.utils import task_registry, export_policy_as_jit
import torch
import numpy as np

class A:
    task='g1'; num_envs=4; headless=True; sim_device='cpu'; rl_device='cpu'
    physics_engine=gymapi.SIM_PHYSX; use_gpu=False; use_gpu_pipeline=False
    seed=42; resume=False; experiment_name=None; run_name=None
    load_run=None; checkpoint=None; max_iterations=3; horovod=False
    num_threads=0; subscenes=0; device='cpu'; compute_device_id=0
    sim_device_type='cpu'; sim_device_id=0; graphics_device_id=-1

env, cfg = task_registry.make_env(name="g1", args=A())
runner, cfg2 = task_registry.make_alg_runner(env=env, name="g1", args=A())
runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)
print("PASS")
