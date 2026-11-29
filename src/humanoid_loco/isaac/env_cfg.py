"""Deployable 12-DOF G1 velocity task: stock Isaac Lab G1 flat task, three changes.

1. Robot is the 29-DOF G1 (joint names identical to MuJoCo Menagerie), legs commanded
   by the policy, waist/arms parked under their stiff implicit PD at the default pose.
2. Policy observations drop ``base_lin_vel`` (not measurable on hardware); an asymmetric
   ``critic`` group keeps it, noise-free.
3. Rewards that reference joints the policy no longer commands are removed.
4. Kneeling is not a solution: the stock task terminates only on torso contact, and with the
   29-DOF model's softer leg gains PPO found a stable knee-fall (base at 0.15 m, zero speed)
   that never terminates. Low base height and bad orientation now terminate, and a base-height
   reward keeps the gait upright.
5. Actions reach the PD with a per-env transport delay of 0-2 policy steps (0-40 ms), resampled
   at reset, so the policy tolerates real inference-to-actuator latency.
6. Velocity commands resample every 2-6 s instead of every 10 s. The delay-trained policy passed
   every skill in isolation but fell on an abrupt 1.0 m/s forward -> 0.5 m/s lateral switch;
   training on frequent switches is the fix.
"""

from __future__ import annotations

import copy

import isaaclab.envs.mdp as mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import G1_29DOF_CFG
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import (
    G1FlatEnvCfg,
    G1FlatEnvCfg_PLAY,
)

from humanoid_loco.isaac.actions import DelayedJointPositionActionCfg

STAND_HEIGHT = 0.74  # pelvis height of the 29-DOF G1 in its default (slightly crouched) pose

LEG_JOINTS = [
    ".*_hip_yaw_joint",
    ".*_hip_roll_joint",
    ".*_hip_pitch_joint",
    ".*_knee_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
]


def _to_12dof(cfg: G1FlatEnvCfg) -> None:
    cfg.scene.robot = G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.scene.robot.spawn.activate_contact_sensors = True  # feet / torso contact rewards

    cfg.actions.joint_pos = DelayedJointPositionActionCfg(
        asset_name="robot", joint_names=LEG_JOINTS, scale=0.5, use_default_offset=True, max_delay=2
    )

    policy = cfg.observations.policy
    critic = copy.deepcopy(policy)  # privileged copy: keeps base_lin_vel, no noise
    critic.enable_corruption = False
    policy.base_lin_vel = None
    for term in (policy.joint_pos, policy.joint_vel, critic.joint_pos, critic.joint_vel):
        term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=LEG_JOINTS)  # one per term
    cfg.observations.critic = critic

    cfg.rewards.joint_deviation_arms = None
    cfg.rewards.joint_deviation_fingers = None
    cfg.rewards.joint_deviation_torso = None

    cfg.commands.base_velocity.resampling_time_range = (2.0, 6.0)

    cfg.terminations.base_height = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": 0.5}
    )
    cfg.terminations.bad_orientation = DoneTerm(
        func=mdp.bad_orientation, params={"limit_angle": 0.8}
    )
    cfg.rewards.base_height = RewTerm(
        func=mdp.base_height_l2, weight=-1.0, params={"target_height": STAND_HEIGHT}
    )


@configclass
class G1Flat12DofEnvCfg(G1FlatEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _to_12dof(self)


@configclass
class G1Flat12DofEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _to_12dof(self)


@configclass
class G1Flat12DofEnvCfg_EVAL(G1Flat12DofEnvCfg_PLAY):
    """Deterministic resets, so an Isaac run and a MuJoCo seed start from the same clean stance."""

    def __post_init__(self) -> None:
        super().__post_init__()
        zero = (0.0, 0.0)
        self.events.reset_base.params = {
            "pose_range": {"x": zero, "y": zero, "yaw": zero},
            "velocity_range": {k: zero for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        }
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.episode_length_s = 120.0  # longer than any schedule; a time-out is not a fall
        # the schedule drives all three command channels; no heading controller overriding yaw
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_standing_envs = 0.0  # no envs with commands forced to zero
        self.actions.joint_pos.max_delay = 4  # buffer depth; the evaluator fixes the lag explicitly
        self.commands.base_velocity.resampling_time_range = (1e3, 1e3)


def _loophole(cfg: G1FlatEnvCfg) -> None:
    """The run-1 loophole, recreated for the 'how robots learn' video (2026-11-28).

    Same 12-DOF task, but practice only stops if the torso touches the floor (stock) or the body tips
    past ~46 degrees. No minimum-height termination and no base-height reward: whatever low pose
    PPO settles into without tipping is the loophole it finds. Not for deployment.
    """
    _to_12dof(cfg)
    cfg.terminations.base_height = None
    cfg.rewards.base_height = None


@configclass
class G1LoopholeEnvCfg(G1FlatEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _loophole(self)


@configclass
class G1LoopholeEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _loophole(self)


def _kneel_loophole(cfg: G1FlatEnvCfg) -> None:
    """Loophole variant with a low hip floor (2026-11-28, guide video v2).

    The plain loophole settles into a hip-slump (pelvis 0.14 m, thighs flat) that reads as lying down,
    not kneeling. Here practice also stops if the pelvis drops below 0.25 m: the slump and sitting
    back on the heels terminate, an upright kneel (knees down, pelvis ~0.35 m) does not. The deployed
    task raises this floor to 0.5 m, which closes the loophole. Not for deployment.
    """
    _loophole(cfg)
    cfg.terminations.base_height = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": 0.25}
    )
    # Result (2026-11-28, 1000 its): no loophole at all, every env walks upright. A 0.25 m floor
    # already closes it; the hip-slump is the only low pose PPO finds. Kept for the record.


def _hip_score_loophole(cfg: G1FlatEnvCfg) -> None:
    """Loophole with the deployed base-height reward kept, only the low-hip termination removed.

    Practice still only stops on torso contact or tipping (the stock run-1 rules), but low hips now cost
    points every step, so a slump (0.14 m) pays more than an upright kneel (~0.35 m). Not for deployment.
    """
    _to_12dof(cfg)
    cfg.terminations.base_height = None


@configclass
class G1HipScoreLoopholeEnvCfg(G1FlatEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _hip_score_loophole(self)


@configclass
class G1HipScoreLoopholeEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _hip_score_loophole(self)


@configclass
class G1KneelLoopholeEnvCfg(G1FlatEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _kneel_loophole(self)


@configclass
class G1KneelLoopholeEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _kneel_loophole(self)
