"""Deterministic surface, camera and lighting perturbations for Drawer Open."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import colorsys
import math

import mujoco
import numpy as np

MODEL_FIELDS = (
    "mat_rgba",
    "mat_texid",
    "mat_specular",
    "mat_shininess",
    "light_ambient",
    "light_diffuse",
    "light_specular",
    "light_pos",
    "cam_pos",
    "cam_quat",
    "cam_fovy",
)


def snapshot_model(model) -> dict[str, np.ndarray]:
    return {name: np.array(getattr(model, name), copy=True) for name in MODEL_FIELDS}


def restore_model(model, snapshot: dict[str, np.ndarray]) -> None:
    for name, value in snapshot.items():
        getattr(model, name)[:] = value


BACKGROUND_FIELDS = (
    "floor_r", "floor_g", "floor_b",
    "wall_r", "wall_g", "wall_b",
    "table_r", "table_g", "table_b",
    "light_scale", "light_warmth",
    "azimuth_delta", "elevation_delta", "distance_scale",
)
DYNAMICS_FIELDS = (
    "azimuth_amplitude", "elevation_amplitude", "distance_amplitude",
    "light_amplitude", "warmth_amplitude", "knot_period",
)


@dataclass(frozen=True)
class ContinuousBackground:
    floor_r: float
    floor_g: float
    floor_b: float
    wall_r: float
    wall_g: float
    wall_b: float
    table_r: float
    table_g: float
    table_b: float
    light_scale: float
    light_warmth: float
    azimuth_delta: float
    elevation_delta: float
    distance_scale: float

    def vector(self) -> np.ndarray:
        return np.asarray(list(asdict(self).values()), dtype=np.float32)

    @classmethod
    def from_vector(cls, value) -> "ContinuousBackground":
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
        if vector.shape != (len(BACKGROUND_FIELDS),):
            raise ValueError(f"expected {len(BACKGROUND_FIELDS)} background values, got {vector.shape}")
        return cls(*map(float, vector))


@dataclass(frozen=True)
class BackgroundDynamics:
    azimuth_amplitude: float
    elevation_amplitude: float
    distance_amplitude: float
    light_amplitude: float
    warmth_amplitude: float
    knot_period: float

    def vector(self) -> np.ndarray:
        return np.asarray(list(asdict(self).values()), dtype=np.float32)

    @classmethod
    def from_vector(cls, value) -> "BackgroundDynamics":
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
        if vector.shape != (len(DYNAMICS_FIELDS),):
            raise ValueError(f"expected {len(DYNAMICS_FIELDS)} dynamics values, got {vector.shape}")
        return cls(*map(float, vector))


def _muted_rgb(rng: np.random.Generator, saturation, value) -> tuple[float, float, float]:
    hue = float(rng.uniform(0.0, 1.0))
    sat = float(rng.uniform(*saturation))
    val = float(rng.uniform(*value))
    return tuple(map(float, colorsys.hsv_to_rgb(hue, sat, val)))


def sample_continuous_background(seed: int) -> ContinuousBackground:
    """Draw one base room appearance from a single continuous distribution."""
    rng = np.random.default_rng(int(seed))
    floor = _muted_rgb(rng, (0.12, 0.42), (0.25, 0.58))
    wall = _muted_rgb(rng, (0.06, 0.30), (0.38, 0.72))
    table = _muted_rgb(rng, (0.16, 0.50), (0.24, 0.62))
    return ContinuousBackground(
        *floor,
        *wall,
        *table,
        light_scale=float(rng.uniform(0.68, 1.18)),
        light_warmth=float(rng.uniform(-0.60, 0.60)),
        azimuth_delta=float(rng.uniform(-10.0, 10.0)),
        elevation_delta=float(rng.uniform(-3.5, 3.5)),
        distance_scale=float(rng.uniform(0.96, 1.04)),
    )


def sample_background_dynamics(seed: int) -> BackgroundDynamics:
    """Every episode moves, but amplitude is continuously sampled."""
    rng = np.random.default_rng(int(seed))
    return BackgroundDynamics(
        azimuth_amplitude=float(rng.uniform(4.0, 8.0)),
        elevation_amplitude=float(rng.uniform(1.0, 3.0)),
        distance_amplitude=float(rng.uniform(0.010, 0.035)),
        light_amplitude=float(rng.uniform(0.08, 0.22)),
        warmth_amplitude=float(rng.uniform(0.08, 0.25)),
        knot_period=float(rng.uniform(16.0, 28.0)),
    )


def _smooth_noise(seed: int, channel: int, step: int, period: float) -> float:
    position = max(0.0, float(step)) / float(period)
    left = int(math.floor(position))
    fraction = position - left
    weight = fraction * fraction * (3.0 - 2.0 * fraction)

    def knot(index: int) -> float:
        sequence = np.random.SeedSequence([int(seed), int(channel), int(index)])
        return float(np.random.default_rng(sequence).uniform(-1.0, 1.0))

    return (1.0 - weight) * knot(left) + weight * knot(left + 1)


def _quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    matrix = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _set_camera(model, camera_name: str, azimuth: float, elevation: float,
                distance_scale: float) -> None:
    camera_id = model.camera(camera_name).id
    rotation = _quat_to_matrix(np.asarray(model.cam_quat[camera_id]))
    eye = np.array(model.cam_pos[camera_id], copy=True)
    forward = -rotation[:, 2]
    target = eye + 1.25 * forward

    az = math.radians(float(azimuth))
    el = math.radians(float(elevation))
    rotate_z = np.asarray(
        [[math.cos(az), -math.sin(az), 0.0],
         [math.sin(az), math.cos(az), 0.0],
         [0.0, 0.0, 1.0]], dtype=np.float64,
    )
    right = rotation[:, 0]
    x, y, z = right
    c, s = math.cos(el), math.sin(el)
    rotate_right = np.asarray(
        [[c + x*x*(1-c), x*y*(1-c)-z*s, x*z*(1-c)+y*s],
         [y*x*(1-c)+z*s, c + y*y*(1-c), y*z*(1-c)-x*s],
         [z*x*(1-c)-y*s, z*y*(1-c)+x*s, c + z*z*(1-c)]],
        dtype=np.float64,
    )
    transform = rotate_right @ rotate_z
    new_rotation = transform @ rotation
    model.cam_pos[camera_id] = target + float(distance_scale) * transform @ (eye - target)
    new_quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(new_quat, new_rotation.reshape(-1))
    model.cam_quat[camera_id] = new_quat


def _material_id(model, name: str) -> int | None:
    try:
        return model.material(name).id
    except KeyError:
        return None


def apply_continuous_background(
    model,
    data,
    snapshot: dict[str, np.ndarray],
    base: ContinuousBackground,
    dynamics: BackgroundDynamics,
    dynamics_seed: int,
    *,
    camera_name: str = "corner3",
    step: int = 0,
    freeze: bool = False,
) -> np.ndarray:
    """Apply rendering-only nuisance state and return the current 14-D vector."""
    restore_model(model, snapshot)
    colors = {
        "basic_floor": np.asarray((base.floor_r, base.floor_g, base.floor_b)),
        "wall_metal": np.asarray((base.wall_r, base.wall_g, base.wall_b)),
        "table_wood": np.asarray((base.table_r, base.table_g, base.table_b)),
        "table_col": np.asarray((base.table_r, base.table_g, base.table_b)),
    }
    for name, color in colors.items():
        material_id = _material_id(model, name)
        if material_id is None:
            continue
        model.mat_texid[material_id, :] = -1
        model.mat_rgba[material_id] = (*np.clip(color, 0.05, 0.78).tolist(), 1.0)
        model.mat_specular[material_id] = 0.12
        model.mat_shininess[material_id] = 0.18

    noise = np.zeros(5, dtype=np.float64) if freeze else np.asarray(
        [_smooth_noise(dynamics_seed, channel, step, dynamics.knot_period)
         for channel in range(5)], dtype=np.float64,
    )
    azimuth = base.azimuth_delta + dynamics.azimuth_amplitude * noise[0]
    elevation = base.elevation_delta + dynamics.elevation_amplitude * noise[1]
    distance = base.distance_scale * (1.0 + dynamics.distance_amplitude * noise[2])
    light = base.light_scale * (1.0 + dynamics.light_amplitude * noise[3])
    warmth = np.clip(
        base.light_warmth + dynamics.warmth_amplitude * noise[4], -1.0, 1.0
    )
    tint = np.asarray([1.0 + 0.12 * warmth, 1.0, 1.0 - 0.12 * warmth])
    for field in ("light_ambient", "light_diffuse", "light_specular"):
        getattr(model, field)[:] = snapshot[field] * light * tint
    _set_camera(model, camera_name, azimuth, elevation, distance)
    mujoco.mj_forward(model, data)
    current = base.vector().copy()
    current[9] = light
    current[10] = warmth
    current[11] = azimuth
    current[12] = elevation
    current[13] = distance
    return current


PHYSICAL_FIELDS = (
    "drawer_x", "drawer_y", "drawer_z",
    "hand_x", "hand_y", "hand_z",
    "action_xyz_scale", "drawer_damping",
)


@dataclass(frozen=True)
class PhysicalVariation:
    drawer_x: float
    drawer_y: float
    drawer_z: float
    hand_x: float
    hand_y: float
    hand_z: float
    action_xyz_scale: float
    drawer_damping: float

    def vector(self) -> np.ndarray:
        return np.asarray(list(asdict(self).values()), dtype=np.float32)

    @classmethod
    def from_vector(cls, value) -> "PhysicalVariation":
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
        if vector.shape != (len(PHYSICAL_FIELDS),):
            raise ValueError(
                f"expected {len(PHYSICAL_FIELDS)} physical values, got {vector.shape}"
            )
        return cls(*map(float, vector))


def sample_physical_variation(seed: int) -> PhysicalVariation:
    """Sample one recoverable physical configuration from one distribution.

    Ranges are deliberately conservative for the MetaWorld Drawer Open expert.
    They are wider than the official task only in dimensions that the expert
    observes and reacts to.  The controller gain and joint damping force action
    consequences to vary even for similar-looking initial poses.
    """
    rng = np.random.default_rng(int(seed))
    return PhysicalVariation(
        drawer_x=float(rng.uniform(-0.14, 0.14)),
        drawer_y=float(rng.uniform(0.84, 0.96)),
        drawer_z=float(rng.uniform(0.00, 0.045)),
        hand_x=float(rng.uniform(-0.14, 0.14)),
        hand_y=float(rng.uniform(0.52, 0.68)),
        hand_z=float(rng.uniform(0.17, 0.29)),
        action_xyz_scale=float(rng.uniform(0.72, 1.28)),
        drawer_damping=float(rng.uniform(0.8, 4.5)),
    )
