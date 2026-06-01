#!/usr/bin/env python3
"""
G1 机器人训练与推理单元测试
==============================
每次修改代码后运行:
    conda run -n unitree-rl-PY38 python tests/test_g1.py

每个测试在独立子进程中运行，避免 Isaac Gym 资源泄漏。
"""

import os, sys, subprocess, tempfile, textwrap

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# -------- 测试定义 --------
# 每个测试 = (name, 完整 Python 代码)
# 注意: isaacgym 必须在任何 PyTorch import 之前

ROOT = repr(project_root)
HEADER = '''import sys, os
os.chdir(%s)
sys.path.insert(0, %s)''' % (ROOT, ROOT) + '''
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
'''

TESTS = [
("1_env_creation", HEADER + '''
env, cfg = task_registry.make_env(name="g1", args=A())
assert env.num_envs == 4, "num_envs=%d" % env.num_envs
assert env.num_obs == 47, "num_obs=%d" % env.num_obs
assert env.num_actions == 12, "num_actions=%d" % env.num_actions
assert env.num_privileged_obs == 50, "num_priv_obs=%d" % env.num_privileged_obs
print("PASS")
'''),

("2_env_reset", HEADER + '''
env, cfg = task_registry.make_env(name="g1", args=A())
obs, priv = env.reset()
assert obs.shape == (4, 47), "obs.shape=%s" % str(obs.shape)
assert priv.shape == (4, 50), "priv.shape=%s" % str(priv.shape)
print("PASS")
'''),

("3_step_zero", HEADER + '''
env, cfg = task_registry.make_env(name="g1", args=A())
env.reset()
a = torch.zeros(4, 12, device="cpu")
obs, priv, rew, dones, info = env.step(a)
assert not torch.isnan(obs).any(), "obs has NaN"
assert rew.shape == (4,) or rew.shape == (4, 1), "rew.shape=%s" % str(rew.shape)
assert dones.shape == (4,) or dones.shape == (4, 1), "dones.shape=%s" % str(dones.shape)
print("PASS")
'''),

("4_multistep", HEADER + '''
env, cfg = task_registry.make_env(name="g1", args=A())
env.reset()
a = torch.zeros(4, 12, device="cpu")
for i in range(50):
    o, _, r, _, _ = env.step(a)
    assert not torch.isnan(o).any(), "step %d obs NaN" % i
    assert not torch.isnan(r).any(), "step %d reward NaN" % i
print("PASS")
'''),

("5_random_actions", HEADER + '''
env, cfg = task_registry.make_env(name="g1", args=A())
env.reset()
for i in range(20):
    a = torch.randn(4, 12, device="cpu")
    o, _, _, _, _ = env.step(a)
    assert not torch.isnan(o).any(), "step %d obs NaN" % i
print("PASS")
'''),

("6_alg_creation", HEADER + '''
env, cfg = task_registry.make_env(name="g1", args=A())
runner, cfg2 = task_registry.make_alg_runner(env=env, name="g1", args=A())
ac = runner.alg.actor_critic
assert hasattr(ac, "memory_a"), "must have memory_a (LSTM)"
assert hasattr(ac, "memory_c"), "must have memory_c (LSTM)"
print("PASS")
'''),

("7_training", HEADER + '''
env, cfg = task_registry.make_env(name="g1", args=A())
runner, cfg2 = task_registry.make_alg_runner(env=env, name="g1", args=A())
runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)
print("PASS")
'''),

("8_policy_export", HEADER + '''
import os
env, cfg = task_registry.make_env(name="g1", args=A())
runner, cfg2 = task_registry.make_alg_runner(env=env, name="g1", args=A())
runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)
path = os.path.join(".", "logs", cfg2.runner.experiment_name, "exported", "policies")
export_policy_as_jit(runner.alg.actor_critic, path)
assert os.path.isdir(path), "export dir not found: " + path
files = [f for f in os.listdir(path) if f.endswith(".pt")]
assert len(files) > 0, "no .pt in " + path
for f in files:
    sz = os.path.getsize(os.path.join(path, f)) / 1024
    print("  %s (%.0f KB)" % (f, sz))
print("PASS")
'''),

("9_inference", HEADER + '''
env, cfg = task_registry.make_env(name="g1", args=A())
runner, cfg2 = task_registry.make_alg_runner(env=env, name="g1", args=A())
runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)
policy = runner.get_inference_policy(device="cpu")
obs = env.get_observations()
for i in range(30):
    with torch.no_grad():
        a = policy(obs)
        obs, _, _, _, _ = env.step(a)
    assert not torch.isnan(obs).any(), "inference step %d obs NaN" % i
print("PASS")
'''),
]


def run_test(code, timeout=180):
    """把代码写入临时文件后运行"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, dir='tests') as f:
        f.write(code)
        tmppath = f.name

    try:
        proc = subprocess.run(
            ['conda', 'run', '-n', 'unitree-rl-PY38', 'python', tmppath],
            capture_output=True, text=True, timeout=timeout, cwd=project_root
        )
    finally:
        os.unlink(tmppath)

    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()

    # 过滤已知的无害 stderr
    noise_keywords = [
        'libtinfo.so.6', 'InsecureRequestWarning', 'UserWarning',
        'ninja:', 'Building', 'Emitting', 'Allowing', 'Loading',
        'Setting GYM_USD', 'PyTorch version', 'Device count',
        'Not connected', 'Physics Engine', 'Physics Device',
        'GPU Pipeline', "Can't use GPU", 'Importing module',
        'Setting seed', 'media/css', 'cache/torch',
        'WARNING: Forcing CPU', 'Failed to create',
        'Gym cuda error: out of memory',
        'Failed to allocate', 'Failed to create primary',
        'CUDA context validation failed',
        'warning : CUDA context',
        '[Warning]', '[Error]',
    ]
    filtered = []
    for line in stderr.split('\n'):
        if not line.strip():
            continue
        if any(kw in line for kw in noise_keywords):
            continue
        filtered.append(line)

    success = (proc.returncode == 0) and ('PASS' in stdout)
    if success:
        detail = stdout
    else:
        # 显示关键错误
        err_lines = []
        for line in stdout.split('\n') + stderr.split('\n'):
            if any(kw in line for kw in ['Traceback', 'Error:', 'assert',
                                          'RuntimeError', 'AttributeError',
                                          'IndexError', 'KeyError',
                                          'TypeError', 'ValueError',
                                          'ModuleNotFoundError',
                                          'ImportError', 'raise',
                                          'conda.cli.main_run']):
                err_lines.append(line.strip())
        if not err_lines:
            err_lines = filtered[-5:] if filtered else stdout.split('\n')[-3:]
        detail = '\n'.join(err_lines)

    return success, detail


def main():
    passed = 0
    failed = 0
    results = []

    print("\n" + "=" * 60)
    print("  G1 单元测试集 (%d 项)" % len(TESTS))
    print("=" * 60)
    print("  环境: unitree-rl-PY38 | sim_device=cpu | num_envs=4")
    print()

    for name, code in TESTS:
        label = name.split('_', 1)[1] if '_' in name else name
        print("  [%s] %s..." % (name, label), end=' ', flush=True)
        ok, detail = run_test(code)
        if ok:
            print("\u2705")
            passed += 1
        else:
            print("\u274c")
            failed += 1
            for line in detail.split('\n')[:10]:
                if line.strip():
                    print("    " + line.strip())

        results.append((name, ok))

    print("\n" + "=" * 60)
    print("  结果: %d/%d 通过, %d 失败" % (passed, len(TESTS), failed))
    print("=" * 60)
    for name, ok in results:
        print("  %s %s" % ("\u2705" if ok else "\u274c", name))

    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
