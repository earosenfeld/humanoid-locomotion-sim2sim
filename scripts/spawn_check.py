"""Step a task with zero actions and print how the robot holds its spawn pose (debugging resets).

    hls-venv python scripts/spawn_check.py <task> <out.txt> [steps=25]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from humanoid_loco.isaac.runner import _launch, _make_env  # noqa: E402

task, out = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 25
app = _launch(True)
import torch  # noqa: E402

env, env_cfg, _ = _make_env(task, 4, "cuda:0")
u = env.unwrapped
robot = u.scene["robot"]
lines = [f"joints {len(robot.joint_names)} actions {u.action_manager.total_action_dim}"]
q0 = robot.data.default_joint_pos[0]
lines.append("default " + " ".join(f"{n}={v:.2f}" for n, v in zip(robot.joint_names, q0.tolist()) if abs(v) > 1e-3))
u.reset()
with torch.inference_mode():
    for k in range(steps):
        _, _, term, trunc, _ = u.step(torch.zeros(4, u.action_manager.total_action_dim, device=u.device))
        g = robot.data.projected_gravity_b[0].tolist()
        z = robot.data.root_pos_w[0, 2].item()
        err = (robot.data.joint_pos[0] - q0).abs()
        j = int(err.argmax())
        lines.append(f"step {k}: z {z:.3f} grav {g[0]:+.2f} {g[1]:+.2f} {g[2]:+.2f} worst joint {robot.joint_names[j]} "
                     f"off {err[j]:.2f} done {bool(term[0])}")
Path(out).write_text("\n".join(lines))
env.close()
app.close()
