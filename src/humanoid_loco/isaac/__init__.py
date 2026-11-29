"""Isaac Lab task registration. Import only under Isaac Sim's Python, after ``AppLauncher``."""

import gymnasium as gym

TASK = "HLS-G1-Flat-v0"
TASK_PLAY = "HLS-G1-Flat-Play-v0"
TASK_EVAL = "HLS-G1-Flat-Eval-v0"  # deterministic resets for schedule evaluation
TASK_LOOPHOLE = "HLS-G1-Loophole-v0"  # run-1 loophole recreated for the guide video (env_cfg._loophole)

for task_id, cfg in (
    (TASK, "G1Flat12DofEnvCfg"),
    (TASK_PLAY, "G1Flat12DofEnvCfg_PLAY"),
    (TASK_EVAL, "G1Flat12DofEnvCfg_EVAL"),
    (TASK_LOOPHOLE, "G1LoopholeEnvCfg"),
    ("HLS-G1-Loophole-Play-v0", "G1LoopholeEnvCfg_PLAY"),
    ("HLS-G1-KneelLoophole-v0", "G1KneelLoopholeEnvCfg"),
    ("HLS-G1-KneelLoophole-Play-v0", "G1KneelLoopholeEnvCfg_PLAY"),
    ("HLS-G1-HipLoophole-v0", "G1HipScoreLoopholeEnvCfg"),
    ("HLS-G1-HipLoophole-Play-v0", "G1HipScoreLoopholeEnvCfg_PLAY"),
):
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:G1Flat12DofPPORunnerCfg",
        },
    )

for task_id, cfg in (("HLS-G1-Natural-v0", "G1NaturalEnvCfg"), ("HLS-G1-Natural-Play-v0", "G1NaturalEnvCfg_PLAY")):
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.natural:{cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.natural:G1NaturalPPORunnerCfg",
        },
    )

for task_id, cfg in (("HLS-G1-NaturalV1-v0", "G1NaturalV1EnvCfg"), ("HLS-G1-NaturalV1-Play-v0", "G1NaturalV1EnvCfg_PLAY")):
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.natural_v1:{cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.natural_v1:G1NaturalV1PPORunnerCfg",
        },
    )

gym.register(
    id="HLS-G1-NaturalV1-Fall-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.natural_v1:G1NaturalV1EnvCfg_FALL",
        "rsl_rl_cfg_entry_point": f"{__name__}.natural_v1:G1NaturalV1PPORunnerCfg",
    },
)

for task_id, cfg in (("HLS-G1-Moon-v0", "G1NaturalV1MoonEnvCfg"), ("HLS-G1-Moon-Play-v0", "G1NaturalV1MoonEnvCfg_PLAY"),
                     ("HLS-G1-Moon-Fall-v0", "G1NaturalV1MoonEnvCfg_FALL")):
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.natural_v1:{cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.natural_v1:G1NaturalV1MoonPPORunnerCfg",
        },
    )

gym.register(
    id="HLS-G1-MoonEven-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.natural_v1:G1NaturalV1MoonEvenEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.natural_v1:G1NaturalV1MoonPPORunnerCfg",
    },
)
