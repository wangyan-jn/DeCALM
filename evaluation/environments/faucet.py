"""Faucet Open with time-varying background, camera and illumination."""

import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer
import mujoco
import numpy as np
from PIL import Image, ImageFilter

from .metaworld_v2.sawyer_faucet_open_v2 import SawyerFaucetOpenEnvV2


CAMERA = dict(distance=1.5, azimuth=22.5, elevation=-20.0, lookat=[0.0, 0.5, 0.0])
CONDITIONS = ("clean", "background", "view", "light", "joint")
IMAGE_SIZE = (224, 224)


class FaucetRenderer:
    """Render the original 480px scene, then composite only background pixels."""

    def __init__(self, env, seed):
        self.model = env.model
        self.renderer = MujocoRenderer(
            env.model, env.data, {**CAMERA, "lookat": np.array(CAMERA["lookat"])}
        )
        self.renderer.width = self.renderer.height = 480
        self.viewer = self.renderer._get_viewer("rgb_array")
        self.base_light = {
            field: getattr(self.model, field).copy()
            for field in ("light_ambient", "light_diffuse", "light_specular")
        }
        self.head_diffuse = self.model.vis.headlight.diffuse.copy()
        self.head_ambient = self.model.vis.headlight.ambient.copy()
        self.background_geoms = [
            i for i in range(self.model.ngeom)
            if self.model.body(int(self.model.geom_bodyid[i])).name
            in ("world", "tablelink", "RetainingWall")
        ]
        rng = np.random.default_rng(seed)
        self.phase = rng.uniform(0, 2 * np.pi, 6)
        self.period = float(rng.uniform(80, 160))
        self.color = rng.uniform(0.2, 0.8, 3)
        self.yy, self.xx = np.mgrid[0:224, 0:224].astype(np.float32) / 224

    def _camera(self, azimuth=0.0, elevation=0.0):
        camera = self.viewer.cam
        camera.distance = CAMERA["distance"]
        camera.azimuth = CAMERA["azimuth"] + azimuth
        camera.elevation = CAMERA["elevation"] + elevation
        camera.lookat[:] = CAMERA["lookat"]

    def _restore_light(self):
        for field, value in self.base_light.items():
            getattr(self.model, field)[:] = value
        self.model.vis.headlight.diffuse[:] = self.head_diffuse
        self.model.vis.headlight.ambient[:] = self.head_ambient

    def _foreground(self):
        segmentation = self.viewer.render("rgb_array", camera_id=-1, segmentation=True)
        kind, index = segmentation[..., 0], segmentation[..., 1]
        background = (kind == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(
            index, self.background_geoms
        )
        background |= kind == -1
        # Preserve pixels near foreground boundaries during bicubic resampling.
        mask = Image.fromarray((~background).astype(np.uint8) * 255)
        mask = mask.filter(ImageFilter.MaxFilter(7)).resize(IMAGE_SIZE, Image.Resampling.BOX)
        return np.asarray(mask.filter(ImageFilter.MaxFilter(3))) > 0

    def _background(self, rgb, angle):
        tint = np.clip(self.color + 0.22 * np.sin(angle + self.phase[:3]), 0.1, 0.9)
        wave = 0.5 + 0.5 * np.sin(
            2 * np.pi * (2 * self.xx + self.yy) - angle * 2 + self.phase[3]
        )
        luminance = rgb.astype(np.float32).mean(-1) / 255
        texture = (0.35 + 0.65 * luminance) * (0.8 + 0.2 * wave)
        colored = np.clip(texture[..., None] * tint * 300, 0, 255).astype(np.uint8)
        return np.where(self._foreground()[..., None], rgb, colored)

    def render(self, step, condition):
        self.viewer.make_context_current()
        self._restore_light()
        self._camera()
        angle = 2 * np.pi * step / self.period
        try:
            if condition in ("view", "joint"):
                self._camera(
                    8 * np.sin(angle + self.phase[4]),
                    3 * np.sin(angle * 0.8 + self.phase[5]),
                )
            if condition in ("light", "joint"):
                scale = 1 + 0.35 * np.sin(angle + self.phase[1])
                temperature = 0.08 * np.sin(angle * 0.7 + self.phase[2])
                color = np.array([1 + temperature, 1.0, 1 - temperature])
                for field, value in self.base_light.items():
                    getattr(self.model, field)[:] = value * scale * color
                self.model.vis.headlight.diffuse[:] = self.head_diffuse * scale * color
                self.model.vis.headlight.ambient[:] = self.head_ambient * scale * color
            raw = self.viewer.render("rgb_array", camera_id=-1).copy()
            rgb = np.asarray(Image.fromarray(raw).resize(IMAGE_SIZE))
            if condition in ("background", "joint"):
                return self._background(rgb, angle)
            return rgb
        finally:
            self._restore_light()
            self._camera()

    def close(self):
        self.renderer.close()


class FaucetOpenEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, render_mode="rgb_array", width=224, height=224, condition="joint"):
        if (width, height) != IMAGE_SIZE or condition not in CONDITIONS:
            raise ValueError(f"Faucet Open requires 224x224 images and one of {CONDITIONS}.")
        self.render_mode = render_mode
        self.condition = condition
        self._env = SawyerFaucetOpenEnvV2(render_mode="rgb_array")
        self._env._set_task_called = True
        self._env._freeze_rand_vec = False
        self.action_space = self._env.action_space
        self.observation_space = spaces.Dict({
            "proprio": spaces.Box(-np.inf, np.inf, (18,), np.float32),
            "state": spaces.Box(-np.inf, np.inf, (39,), np.float32),
            "seed": spaces.Box(0, np.iinfo(np.int64).max, (1,), np.int64),
            "visual_seed": spaces.Box(0, np.iinfo(np.int64).max, (1,), np.int64),
        })
        self.renderer = None
        self._pixel = None
        self.t = 0

    def _obs(self, state):
        return {
            "proprio": np.asarray(state[:18], np.float32),
            "state": np.asarray(state, np.float32),
            "seed": np.asarray([self.seed_value], np.int64),
            "visual_seed": np.asarray([self.visual_seed], np.int64),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.seed_value = int(options.get("seed", seed if seed is not None else 300000))
        self.visual_seed = int(options.get("visual_seed", self.seed_value + 1000000))
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        # The v2 task uses global NumPy draws. Keep them local to dataset reset.
        rng_state = np.random.get_state()
        try:
            np.random.seed(self.seed_value)
            self._env._freeze_rand_vec = False
            self._env.seed(self.seed_value)
            state, info = self._env.reset()
        finally:
            np.random.set_state(rng_state)
        self.t = 0
        self._pixel = None
        if "expected_state" in options:
            np.testing.assert_array_equal(
                np.asarray(state, np.float32), np.asarray(options["expected_state"], np.float32)
            )
        self.renderer = FaucetRenderer(self._env, self.visual_seed)
        return self._obs(state), info

    def step(self, action):
        state, reward, terminated, truncated, info = self._env.step(np.asarray(action, np.float32))
        success = bool(info["success"])
        if terminated and not success:
            raise RuntimeError("Native termination without task success.")
        self.t += 1
        self._pixel = None
        return self._obs(state), reward, success, truncated, info

    def render(self):
        if self._pixel is None:
            self._pixel = self.renderer.render(self.t, self.condition)
        return self._pixel.copy()

    def reset_options_from_dataset(self, init_row):
        return {
            "seed": int(np.asarray(init_row["seed"]).reshape(-1)[0]),
            "visual_seed": int(np.asarray(init_row["visual_seed"]).reshape(-1)[0]),
            "expected_state": init_row["state"],
        }

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self._env.close()
