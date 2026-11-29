"""Roll a checkpoint out in Isaac Lab and record every body's world pose (for pose checks and Cycles renders).

    hls-venv python scripts/probe_isaac_pose.py <task> <checkpoint> <out.npz> [num_envs=8] [steps=300] [vx=0.0]

Writes body names, per-step positions [T, E, B, 3] and quaternions wxyz [T, E, B, 4] at the policy rate (50 Hz),
plus a printed summary per env: final pelvis height, torso uprightness, lowest knee height. vx fixes the
forward command for every env (the loophole video uses a 0.8 m/s 'walk' command).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from humanoid_loco.isaac.runner import _launch, _make_env  # noqa: E402

task, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
num_envs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 300
vx = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0

app = _launch(True)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

env, env_cfg, agent_cfg = _make_env(task, num_envs, "cuda:0")
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(ckpt)
policy = runner.get_inference_policy(device=env.unwrapped.device)
u = env.unwrapped
robot = u.scene["robot"]
cmd = u.command_manager.get_term("base_velocity")
names = list(robot.body_names)
P, Q = [], []
obs = env.get_observations()
with torch.inference_mode():
    # The first episode after the env is built can start from a bad state (2026-11-29: under Moon gravity some
    # envs spun ~10 rad/s from frame 0; tip-over terminations hide it by resetting at once, the *_FALL tasks
    # don't). Warm up a few steps, then reset every env through the same path a termination uses.
    for _ in range(5):
        env.step(torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device))
    u._reset_idx(torch.arange(u.num_envs, device=u.device))
    u.scene.write_data_to_sim()
    u.sim.forward()
    obs = env.get_observations()
    for _ in range(steps):
        cmd.vel_command_b[:] = torch.tensor([vx, 0.0, 0.0], device=u.device)
        obs, *_ = env.step(policy(obs))
        P.append((robot.data.body_pos_w - u.scene.env_origins[:, None, :]).cpu().numpy())
        Q.append(robot.data.body_quat_w.cpu().numpy())
P, Q = np.stack(P), np.stack(Q)
np.savez_compressed(out, names=np.array(names), pos=P, quat=Q, dt=u.step_dt)
pel, tor = names.index("pelvis"), names.index("torso_link")
knees = [names.index(n) for n in ("left_knee_link", "right_knee_link")]
w, x, y, z = (Q[-1, :, tor, i] for i in range(4))
up = 1 - 2 * (x * x + y * y)
for e in range(num_envs):
    print(f"env {e}: pelvis {P[-1, e, pel, 2]:.2f} m, torso_up {up[e]:.2f}, knee {P[-1, e, knees, 2].min():.2f} m")
print("WROTE", out)
env.close()
app.close()
