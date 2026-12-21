"""Drawer Open with per-episode physical variation and continuous visual disturbances."""

from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import metaworld
import mujoco
import numpy as np

from .drawer_variations import (
    snapshot_model,
    BACKGROUND_FIELDS,
    DYNAMICS_FIELDS,
    BackgroundDynamics,
    ContinuousBackground,
    apply_continuous_background,
    sample_background_dynamics,
    sample_continuous_background,
    PHYSICAL_FIELDS,
    PhysicalVariation,
    sample_physical_variation,
)


class DrawerOpenEnv(gym.Env):
    """Apply recorded drawer, controller and visual settings on each reset."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        render_mode: str = "rgb_array",
        width: int = 224,
        height: int = 224,
        camera_name: str = "corner3",
        benchmark_seed: int = 8701,
    ):
        self.render_mode = render_mode
        self.width = width
        self.height = height
        self.camera_name = camera_name
        self.benchmark_seed = benchmark_seed
        self.benchmark = metaworld.MT1("drawer-open-v3", seed=benchmark_seed)
        env_cls = self.benchmark.train_classes["drawer-open-v3"]
        self._env = env_cls(
            render_mode="rgb_array",
            camera_name=camera_name,
            width=width,
            height=height,
        )
        self._baseline = snapshot_model(self._env.model)
        self.action_space = self._env.action_space
        self._drawer_dof = int(self.model.joint("goal_slidey").dofadr[0])
        self._baseline_drawer_damping = float(self.model.dof_damping[self._drawer_dof])
        self._baseline_hand_init = np.asarray(self._env.hand_init_pos, dtype=np.float64).copy()
        self.observation_space = spaces.Dict(
            {
                "proprio": spaces.Box(-np.inf, np.inf, shape=(18,), dtype=np.float32),
                "state": spaces.Box(-np.inf, np.inf, shape=(39,), dtype=np.float32),
                "qpos": spaces.Box(-np.inf, np.inf, shape=(self.model.nq,), dtype=np.float64),
                "qvel": spaces.Box(-np.inf, np.inf, shape=(self.model.nv,), dtype=np.float64),
                "task_index": spaces.Box(
                    0, len(self.benchmark.train_tasks) - 1, shape=(1,), dtype=np.int32
                ),
                "background_base": spaces.Box(
                    -np.inf, np.inf, shape=(len(BACKGROUND_FIELDS),), dtype=np.float32
                ),
                "background_dynamics": spaces.Box(
                    -np.inf, np.inf, shape=(len(DYNAMICS_FIELDS),), dtype=np.float32
                ),
                "background_current": spaces.Box(
                    -np.inf, np.inf, shape=(len(BACKGROUND_FIELDS),), dtype=np.float32
                ),
                "physical": spaces.Box(
                    -np.inf, np.inf, shape=(len(PHYSICAL_FIELDS),), dtype=np.float32
                ),
                "background_seed": spaces.Box(
                    0, np.iinfo(np.int64).max, shape=(1,), dtype=np.int64
                ),
                "dynamics_seed": spaces.Box(
                    0, np.iinfo(np.int64).max, shape=(1,), dtype=np.int64
                ),
                "physical_seed": spaces.Box(
                    0, np.iinfo(np.int64).max, shape=(1,), dtype=np.int64
                ),
                "freeze_background": spaces.Box(0, 1, shape=(1,), dtype=np.int8),
                "seed": spaces.Box(
                    0, np.iinfo(np.int64).max, shape=(1,), dtype=np.int64
                ),
            }
        )
        self._base = sample_continuous_background(self.benchmark_seed + 1009)
        self._dynamics = sample_background_dynamics(self.benchmark_seed + 2003)
        self._physical = sample_physical_variation(self.benchmark_seed + 3001)
        self._background_seed = self.benchmark_seed + 1009
        self._dynamics_seed = self.benchmark_seed + 2003
        self._physical_seed = self.benchmark_seed + 3001
        self._freeze = False
        self._current = self._base.vector()

        self._step = 0
        self._task_index = 0
        self._seed_value = benchmark_seed

    @property
    def model(self):
        return self._env.model

    @property
    def data(self):
        return self._env.data

    def _observation(self, obs=None) -> dict[str, np.ndarray]:
        if obs is None:
            obs = self._env._get_obs()
        full_state = np.asarray(obs, dtype=np.float32).reshape(-1)
        if full_state.shape != (39,):
            raise ValueError(f"unexpected Drawer Open observation shape: {full_state.shape}")
        return {
            "proprio": full_state[:18].copy(),
            "state": full_state.copy(),
            "qpos": np.asarray(self.data.qpos, dtype=np.float64).copy(),
            "qvel": np.asarray(self.data.qvel, dtype=np.float64).copy(),
            "task_index": np.asarray([self._task_index], dtype=np.int32),
            "background_base": self._base.vector(),
            "background_dynamics": self._dynamics.vector(),
            "background_current": np.asarray(self._current, dtype=np.float32).copy(),
            "physical": self._physical.vector(),
            "background_seed": np.asarray([self._background_seed], dtype=np.int64),
            "dynamics_seed": np.asarray([self._dynamics_seed], dtype=np.int64),
            "physical_seed": np.asarray([self._physical_seed], dtype=np.int64),
            "freeze_background": np.asarray([self._freeze], dtype=np.int8),
            "seed": np.asarray([self._seed_value], dtype=np.int64),
        }

    def _apply_physical_configuration(self) -> None:
        cfg = self._physical
        self._env.hand_init_pos = np.asarray(
            [cfg.hand_x, cfg.hand_y, cfg.hand_z], dtype=np.float64
        )
        # reset_model() consumes this frozen task vector and consistently
        # updates drawer body, target site, reward target, and observation.
        self._env._last_rand_vec = np.asarray(
            [cfg.drawer_x, cfg.drawer_y, cfg.drawer_z], dtype=np.float64
        )
        self.model.dof_damping[self._drawer_dof] = cfg.drawer_damping

    def reset(self, *, seed=None, options=None):
        options = options or {}
        super().reset(seed=seed)
        self._seed_value = int(seed if seed is not None else self.benchmark_seed)
        self._task_index = int(np.asarray(options.get("task_index", 0)).reshape(-1)[0])
        self._env.set_task(self.benchmark.train_tasks[self._task_index])

        self._physical_seed = int(
            np.asarray(options.get("physical_seed", self._seed_value + 3001)).reshape(-1)[0]
        )
        self._physical = (
            PhysicalVariation.from_vector(options["physical"])
            if "physical" in options
            else sample_physical_variation(self._physical_seed)
        )
        self._apply_physical_configuration()
        obs, info = self._env.reset(seed=self._seed_value)

        self._background_seed = int(
            np.asarray(options.get("background_seed", self._seed_value + 1009)).reshape(-1)[0]
        )
        self._dynamics_seed = int(
            np.asarray(options.get("dynamics_seed", self._seed_value + 2003)).reshape(-1)[0]
        )
        self._base = (
            ContinuousBackground.from_vector(options["background_base"])
            if "background_base" in options
            else sample_continuous_background(self._background_seed)
        )
        self._dynamics = (
            BackgroundDynamics.from_vector(options["background_dynamics"])
            if "background_dynamics" in options
            else sample_background_dynamics(self._dynamics_seed)
        )
        self._freeze = bool(options.get("freeze_background", False))
        self._step = 0
        self._current = apply_continuous_background(
            self.model, self.data, self._baseline,
            self._base, self._dynamics, self._dynamics_seed,
            camera_name=self.camera_name, step=0, freeze=self._freeze,
        )
        if "qpos" in options and "qvel" in options:
            self._env.set_state(
                np.asarray(options["qpos"], dtype=np.float64),
                np.asarray(options["qvel"], dtype=np.float64),
            )
            mujoco.mj_forward(self.model, self.data)
            obs = self._env._get_obs()
        return self._observation(obs), info

    def step(self, action):
        effective = np.asarray(action, dtype=np.float32).copy()
        effective[:3] *= self._physical.action_xyz_scale
        effective = np.clip(effective, self.action_space.low, self.action_space.high)
        obs, reward, terminated, truncated, info = self._env.step(effective)
        self._step += 1
        self._current = apply_continuous_background(
            self.model, self.data, self._baseline,
            self._base, self._dynamics, self._dynamics_seed,
            camera_name=self.camera_name, step=self._step, freeze=self._freeze,
        )
        success = bool(info.get("success", False))
        info = dict(info)
        info["action_xyz_scale"] = self._physical.action_xyz_scale
        return self._observation(obs), reward, terminated or success, truncated, info

    def reset_options_from_dataset(self, init_row):
        return {
            "task_index": np.asarray(init_row["task_index"]).copy(),
            "background_base": np.asarray(init_row["background_base"]).copy(),
            "background_dynamics": np.asarray(init_row["background_dynamics"]).copy(),
            "physical": np.asarray(init_row["physical"]).copy(),
            "background_seed": np.asarray(init_row["background_seed"]).copy(),
            "dynamics_seed": np.asarray(init_row["dynamics_seed"]).copy(),
            "physical_seed": np.asarray(init_row["physical_seed"]).copy(),
            "freeze_background": bool(
                np.asarray(init_row.get("freeze_background", [0])).reshape(-1)[0]
            ),
            "qpos": np.asarray(init_row["qpos"]).copy(),
            "qvel": np.asarray(init_row["qvel"]).copy(),
        }

    def render(self):
        return np.asarray(self._env.render(), dtype=np.uint8)

    def close(self):
        self._env.hand_init_pos = self._baseline_hand_init.copy()
        self.model.dof_damping[self._drawer_dof] = self._baseline_drawer_damping
        self._env.close()
