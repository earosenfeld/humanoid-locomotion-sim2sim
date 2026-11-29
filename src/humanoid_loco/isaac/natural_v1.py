"""Whole-body walk, v1 (home-made gait terms on the stock G1 flat task), 2026-11-28.

History: run 2026-11-28_21-28-44 (this config with gait weight 0.18, air-time 0.75, action-rate -0.005)
moved at 0.94 m/s after 900 its but shuffled (~6 landings/s, 2-4 cm lift). Unitree's full recipe
(natural.py) only learned to stand on this card. This file reproduces that run's observations and actions
exactly, so it can be fine-tuned from its checkpoint (HLS_RESUME) with stronger gait shaping:
gait rhythm 0.18 -> 0.6, air time 0.75 -> 2.0, action rate -0.005 -> -0.02.

Policy drives legs, waist yaw, shoulders, elbows (wrists/fingers parked). Arm/waist PD lowered to near the
real G1's (Isaac's asset locks them at kp 3000+, which let arm flailing tip the robot). A gait clock
(0.8 s, legs half a period apart) is observed; contact matching it is rewarded; swing feet are pulled to
~9 cm clearance; shoulders are rewarded for swinging opposite their own hip.
"""

from __future__ import annotations

import copy
import math

import isaaclab.envs.mdp as mdp
import torch
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import G1_29DOF_CFG
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import (
    G1FlatEnvCfg,
    G1FlatEnvCfg_PLAY,
)

PERIOD = 0.8
STANCE = 0.55
SWING_Z = 0.12  # ankle_roll_link height mid-swing (~0.033 m standing)
STAND_HEIGHT = 0.74

LEG_JOINTS = [".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint",
              ".*_ankle_pitch_joint", ".*_ankle_roll_joint"]
UPPER_JOINTS = ["waist_yaw_joint", ".*_shoulder_pitch_joint", ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint", ".*_elbow_joint"]
ACT_JOINTS = LEG_JOINTS + UPPER_JOINTS
FEET = ".*_ankle_roll_link"


def _phase(env) -> torch.Tensor:
    return torch.remainder(env.episode_length_buf.float() * env.step_dt / PERIOD, 1.0)


def gait_clock(env) -> torch.Tensor:
    p = _phase(env) * 2 * math.pi
    return torch.stack((torch.sin(p), torch.cos(p)), dim=-1)


def gait_contact(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    p = _phase(env)
    stance = torch.stack((p, torch.remainder(p + 0.5, 1.0)), dim=-1) < STANCE
    contact = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0
    return (~(contact ^ stance)).float().sum(dim=-1)


def swing_height(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    contact = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0
    z = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2]
    return (torch.square(z - SWING_Z) * (~contact).float()).sum(dim=-1)


def arm_swing(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    names = robot.joint_names
    q, q0 = robot.data.joint_pos, robot.data.default_joint_pos
    err = 0.0
    for side in ("left", "right"):
        s, h = names.index(f"{side}_shoulder_pitch_joint"), names.index(f"{side}_hip_pitch_joint")
        err = err + torch.square((q[:, s] - q0[:, s]) + 0.7 * (q[:, h] - q0[:, h]))
    return torch.exp(-err / 0.04)


def _natural_v1(cfg: G1FlatEnvCfg) -> None:
    robot = G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot.spawn.activate_contact_sensors = True
    robot.init_state.joint_pos = {
        ".*_hip_pitch_joint": -0.10, ".*_knee_joint": 0.30, ".*_ankle_pitch_joint": -0.20,
        "left_shoulder_roll_joint": 0.18, "right_shoulder_roll_joint": -0.18,
        ".*_shoulder_pitch_joint": 0.15, ".*_elbow_joint": 0.9,
    }
    arms = robot.actuators["arms"]
    arms.stiffness, arms.damping = 60.0, 3.0
    waist = robot.actuators["waist"]
    waist.stiffness, waist.damping = 300.0, 5.0
    cfg.scene.robot = robot

    cfg.actions.joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=ACT_JOINTS, use_default_offset=True,
        scale={".*_hip_.*": 0.5, ".*_knee_joint": 0.5, ".*_ankle_.*": 0.5, "waist_yaw_joint": 0.15,
               ".*_shoulder_.*": 0.25, ".*_elbow_joint": 0.25},
    )

    policy = cfg.observations.policy
    for term in (policy.joint_pos, policy.joint_vel):
        term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=ACT_JOINTS)
    policy.gait_clock = ObsTerm(func=gait_clock)
    critic = copy.deepcopy(policy)
    critic.enable_corruption = False
    policy.base_lin_vel = None
    for term in (critic.joint_pos, critic.joint_vel):
        term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=ACT_JOINTS)
    cfg.observations.critic = critic

    r = cfg.rewards
    r.joint_deviation_arms = RewTerm(func=mdp.joint_deviation_l1, weight=-0.1, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_roll_joint", ".*_shoulder_yaw_joint",
                                                          ".*_elbow_joint"])})
    r.joint_deviation_fingers = None
    r.joint_deviation_torso = RewTerm(func=mdp.joint_deviation_l1, weight=-0.2,
                                      params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist_yaw_joint"])})
    r.gait_contact = RewTerm(func=gait_contact, weight=0.6,
                             params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    r.swing_height = RewTerm(func=swing_height, weight=-20.0, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
        "asset_cfg": SceneEntityCfg("robot", body_names=FEET)})
    r.arm_swing = RewTerm(func=arm_swing, weight=0.3)
    r.base_height = RewTerm(func=mdp.base_height_l2, weight=-1.0, params={"target_height": STAND_HEIGHT})
    r.feet_air_time.weight = 2.0
    r.action_rate_l2.weight = -0.02

    cfg.commands.base_velocity.resampling_time_range = (4.0, 8.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 1.2)
    cfg.terminations.base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.5})
    cfg.terminations.bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class G1NaturalV1EnvCfg(G1FlatEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _natural_v1(self)


@configclass
class G1NaturalV1EnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _natural_v1(self)


@configclass
class G1NaturalV1PPORunnerCfg(G1FlatPPORunnerCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.experiment_name = "g1_natural"
        self.max_iterations = 2000
        self.save_interval = 50
        self.obs_groups = {"policy": ["policy"], "critic": ["critic"]}


@configclass
class G1NaturalV1EnvCfg_FALL(G1NaturalV1EnvCfg_PLAY):
    """Playback with no fall terminations, so an untrained policy is filmed falling all the way to the floor."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.terminations.base_height = None
        self.terminations.bad_orientation = None
        self.terminations.base_contact = None
        self.episode_length_s = 60.0


MOON_G = 1.62  # m/s^2


@configclass
class G1NaturalV1MoonEnvCfg(G1NaturalV1EnvCfg):
    """The same walker task under lunar gravity (part 2: can it walk on the Moon?)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.gravity = (0.0, 0.0, -MOON_G)


@configclass
class G1NaturalV1MoonEnvCfg_PLAY(G1NaturalV1EnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.gravity = (0.0, 0.0, -MOON_G)


@configclass
class G1NaturalV1MoonEnvCfg_FALL(G1NaturalV1EnvCfg_FALL):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.gravity = (0.0, 0.0, -MOON_G)


@configclass
class G1NaturalV1MoonPPORunnerCfg(G1NaturalV1PPORunnerCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.experiment_name = "g1_moon"


@configclass
class G1NaturalV1MoonEvenEnvCfg(G1NaturalV1MoonEnvCfg):
    """Moon fine-tune, round 2: the first Moon policy kept speed but one foot did most of the lifting, so the
    rhythm and air-time rewards are raised to push both feet into an even stride."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.gait_contact.weight = 1.2
        self.rewards.feet_air_time.weight = 3.0
