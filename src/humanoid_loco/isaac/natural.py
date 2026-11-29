"""Whole-body 'natural walk' G1 task for videos, ported from Unitree's own recipe (2026-11-28).

The deployable 12-DOF task walks, but on camera it is a shuffle (motion_report: ~4 cm foot lift, feet often
landing together, arms parked straight out). A first home-made whole-body variant (gait clock + swing
height + arm swing on top of the stock rewards) still shuffled at iteration 900: ~6 landings/s, ~15 cm
forward per landing, 2-4 cm lift. Stock rewards weight speed tracking far above gait quality.

This version ports Unitree's G1-29dof velocity task (github.com/unitreerobotics/unitree_rl_lab,
tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py, BSD-3) onto Isaac Lab's Nucleus G1 USD (same
29 joints): Unitree's actuator gains (arms kp 40, not Isaac's 3000), all joints driven at action scale
0.25, 5-step observation history, action-rate penalty 10x stock, gait-phase contact reward (0.8 s,
legs half a period apart), foot-clearance reward (10 cm), upright/height terms, and a command
curriculum that widens the speed range as tracking improves. Flat ground only. Isaac Lab only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as vel_mdp
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_assets.robots.unitree import G1_29DOF_CFG
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg

FEET = ".*ankle_roll.*"
BODY_JOINTS = [".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "waist_.*", ".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_.*"]

# Unitree's real G1 actuator groups and PD gains (unitree_rl_lab assets/robots/unitree.py)
ROBOT = G1_29DOF_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    init_state=G1_29DOF_CFG.init_state.replace(
        pos=(0.0, 0.0, 0.8),
        joint_pos={
            ".*_hip_pitch_joint": -0.1, ".*_knee_joint": 0.3, ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.3, "left_shoulder_roll_joint": 0.25, "right_shoulder_roll_joint": -0.25,
            ".*_elbow_joint": 0.97, "left_wrist_roll_joint": 0.15, "right_wrist_roll_joint": -0.15,
        },
    ),
    actuators={
        "N7520-14.3": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch_.*", ".*_hip_yaw_.*", "waist_yaw_joint"],
            effort_limit_sim=88, velocity_limit_sim=32.0,
            stiffness={".*_hip_.*": 100.0, "waist_yaw_joint": 200.0},
            damping={".*_hip_.*": 2.0, "waist_yaw_joint": 5.0}, armature=0.01,
        ),
        "N7520-22.5": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_roll_.*", ".*_knee_.*"],
            effort_limit_sim=139, velocity_limit_sim=20.0,
            stiffness={".*_hip_roll_.*": 100.0, ".*_knee_.*": 150.0},
            damping={".*_hip_roll_.*": 2.0, ".*_knee_.*": 4.0}, armature=0.01,
        ),
        "N5020-16": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_roll.*", ".*_ankle_.*",
                              "waist_roll_joint", "waist_pitch_joint"],
            effort_limit_sim=25, velocity_limit_sim=37, stiffness=40.0,
            damping={".*_shoulder_.*": 1.0, ".*_elbow_.*": 1.0, ".*_wrist_roll.*": 1.0, ".*_ankle_.*": 2.0,
                     "waist_.*_joint": 5.0},
            armature=0.01,
        ),
        "W4010-25": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_pitch.*", ".*_wrist_yaw.*"],
            effort_limit_sim=5, velocity_limit_sim=22, stiffness=40.0, damping=1.0, armature=0.01,
        ),
        # Isaac's Nucleus G1 also has 14 finger joints (Unitree's 29-dof model has none): parked, not driven
        "hands": G1_29DOF_CFG.actuators["hands"],
    },
)


# ---- Unitree reward / curriculum functions (unitree_rl_lab tasks/locomotion/mdp) ----

def feet_gait(env, period: float, offset: list[float], sensor_cfg: SceneEntityCfg, threshold: float = 0.5,
              command_name=None) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    is_contact = sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    leg_phase = torch.cat([(global_phase + o) % 1.0 for o in offset], dim=-1)
    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(len(sensor_cfg.body_ids)):
        reward += ~((leg_phase[:, i] < threshold) ^ is_contact[:, i])
    if command_name is not None:
        reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    return reward


def foot_clearance_reward(env, asset_cfg: SceneEntityCfg, target_height: float, std: float,
                          tanh_mult: float) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    err = torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height)
    vel = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = torch.exp(-torch.sum(err * vel, dim=1) / std)
    # Unitree's term pays full marks when the feet don't move, so standing collects it (2026-11-28: a policy
    # trained 1150 its stood still at a 0.8 m/s command). Pay it only while commanded to move and a foot swings.
    moving = torch.norm(env.command_manager.get_command("base_velocity")[:, :2], dim=1) > 0.1
    swinging = torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2).max(dim=1).values > 0.2
    return reward * moving * swinging


def energy(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    j = asset_cfg.joint_ids
    return torch.sum(torch.abs(asset.data.joint_vel[:, j]) * torch.abs(asset.data.applied_torque[:, j]), dim=-1)


def lin_vel_cmd_levels(env, env_ids: Sequence[int], reward_term_name: str = "track_lin_vel_xy") -> torch.Tensor:
    term = env.command_manager.get_term("base_velocity")
    ranges, limits = term.cfg.ranges, term.cfg.limit_ranges
    weight = env.reward_manager.get_term_cfg(reward_term_name).weight
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s
    if env.common_step_counter % env.max_episode_length == 0 and reward > weight * 0.8:
        d = torch.tensor([-0.1, 0.1], device=env.device)
        ranges.lin_vel_x = torch.clamp(torch.tensor(ranges.lin_vel_x, device=env.device) + d, *limits.lin_vel_x).tolist()
        ranges.lin_vel_y = torch.clamp(torch.tensor(ranges.lin_vel_y, device=env.device) + d, *limits.lin_vel_y).tolist()
    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


@configclass
class LevelVelocityCommandCfg(UniformVelocityCommandCfg):
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING


_BODY = {"asset_cfg": SceneEntityCfg("robot", joint_names=BODY_JOINTS)}


@configclass
class Rewards:
    track_lin_vel_xy = RewTerm(func=mdp.track_lin_vel_xy_exp, weight=1.0,
                               params={"command_name": "base_velocity", "std": math.sqrt(0.25)})
    track_ang_vel_z = RewTerm(func=mdp.track_ang_vel_z_exp, weight=0.5,
                              params={"command_name": "base_velocity", "std": math.sqrt(0.25)})
    alive = RewTerm(func=mdp.is_alive, weight=0.15)
    # not in Unitree's list: without it the early smoothness penalties outweigh staying up and PPO learns to
    # tip over in 0.1 s (2026-11-28, episode length 42 -> 9 by iteration 50). Isaac Lab's stock G1 value.
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001, params=_BODY)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params=_BODY)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)  # Unitree -0.05: biggest cost early, it stood
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0, params=_BODY)
    energy = RewTerm(func=energy, weight=-2e-5, params=_BODY)
    joint_deviation_arms = RewTerm(func=mdp.joint_deviation_l1, weight=-0.1, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*"])})
    joint_deviation_waists = RewTerm(func=mdp.joint_deviation_l1, weight=-1.0,
                                     params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist.*"])})
    joint_deviation_legs = RewTerm(func=mdp.joint_deviation_l1, weight=-1.0, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])})
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    base_height = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.78})
    gait = RewTerm(func=feet_gait, weight=0.5, params={
        "period": 0.8, "offset": [0.0, 0.5], "threshold": 0.55, "command_name": "base_velocity",
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    # Isaac Lab stock G1 flat term: pays air time per step (threshold 0.4 s), only when commanded to move
    feet_air_time = RewTerm(func=vel_mdp.feet_air_time_positive_biped, weight=0.75, params={
        "command_name": "base_velocity", "threshold": 0.4,
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    feet_slide = RewTerm(func=vel_mdp.feet_slide, weight=-0.2, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    feet_clearance = RewTerm(func=foot_clearance_reward, weight=1.0, params={
        "std": 0.05, "tanh_mult": 2.0, "target_height": 0.1, "asset_cfg": SceneEntityCfg("robot", body_names=FEET)})
    undesired_contacts = RewTerm(func=mdp.undesired_contacts, weight=-1.0, params={
        "threshold": 1, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"])})




@configclass
class Observations:
    @configclass
    class Policy(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), params=_BODY)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5), params=_BODY)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class Critic(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, params=_BODY)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, params=_BODY)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.history_length = 5

    policy: Policy = Policy()
    critic: Critic = Critic()


def _natural(cfg: G1FlatEnvCfg) -> None:
    cfg.scene.robot = ROBOT
    cfg.scene.robot.spawn.activate_contact_sensors = True
    cfg.scene.contact_forces.history_length = 3
    cfg.scene.contact_forces.track_air_time = True
    cfg.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply", restitution_combine_mode="multiply",
        static_friction=1.0, dynamic_friction=1.0)
    cfg.sim.physics_material = cfg.scene.terrain.physics_material
    cfg.actions.joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=BODY_JOINTS, scale=0.25,
                                                       use_default_offset=True)
    cfg.observations = Observations()
    cfg.rewards = Rewards()
    cfg.commands.base_velocity = LevelVelocityCommandCfg(
        asset_name="robot", resampling_time_range=(10.0, 10.0), rel_standing_envs=0.02, rel_heading_envs=1.0,
        heading_command=False, debug_vis=False,
        # Unitree starts at +-0.1 m/s and widens via lin_vel_cmd_levels; on this card that stayed at 0.1 for
        # 850 iterations and the policy learned to stand (gait reward is off below 0.1 m/s). Full range from
        # the start, as in Isaac Lab's stock G1 task (2026-11-28).
        ranges=LevelVelocityCommandCfg.Ranges(lin_vel_x=(0.0, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.5, 0.5)),
        limit_ranges=LevelVelocityCommandCfg.Ranges(lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3),
                                                    ang_vel_z=(-0.2, 0.2)),
    )
    cfg.curriculum.terrain_levels = None
    cfg.curriculum.lin_vel_cmd_levels = None
    cfg.terminations.base_contact = None
    cfg.terminations.base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.2})
    cfg.terminations.bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
    ev = cfg.events
    ev.add_base_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
        "mass_distribution_params": (-1.0, 3.0), "operation": "add"})
    ev.reset_robot_joints.params = {"position_range": (1.0, 1.0), "velocity_range": (-1.0, 1.0)}
    ev.push_robot = EventTerm(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(5.0, 5.0),
                              params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}})
    cfg.episode_length_s = 20.0


@configclass
class G1NaturalEnvCfg(G1FlatEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _natural(self)


@configclass
class G1NaturalEnvCfg_PLAY(G1NaturalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        self.curriculum.lin_vel_cmd_levels = None
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


@configclass
class G1NaturalPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 50
    experiment_name = "g1_natural"
    empirical_normalization = False
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(init_noise_std=1.0, actor_hidden_dims=[512, 256, 128],
                                    critic_hidden_dims=[512, 256, 128], activation="elu")
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.01,
        num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
        gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)
