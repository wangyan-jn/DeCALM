"""Restore the released state, goal and visual conditions before each rollout."""
import json

import gymnasium as gym
import numpy as np
from torchvision.transforms import v2

from .runtime.cube_policy import OGBCUBE_PROPRIO_KEYS, OGBCubeWorldModelPolicy, processor_from_stats
from .runtime.planning.evaluator import ChunkedCostEvaluator
from .runtime.planning.solver.temporal_cem import TemporalBasisCEMSolver
from .runtime.policy import PlanConfig, WorldModelPolicy
from .runtime.world.env_pool import EnvPool
from .runtime.wrapper.default import MegaWrapper
import torch


TASKS = {
    'cube': ('swm/OGBCube-v0', dict(env_type='single', ob_type='states',
             multiview=False, visualize_info=False, terminate_at_goal=True)),
    'drawer': ('swm/MetaWorldDrawerContinuousDynamicPhysical-v0',
               dict(camera_name='corner3', benchmark_seed=8701)),
    'faucet': ('swm/FaucetOpenVisual-v0', dict(condition='joint')),
}


def settings(task):
    cube = task == 'cube'
    name, options = TASKS[task]
    return dict(
        env=name, options=dict(render_mode='rgb_array', width=224, height=224, **options),
        goal_offset=25 if cube else 160, budget=50 if cube else 160,
        plan=dict(horizon=5 if cube else 24, receding_horizon=5 if cube else 4,
                  action_block=5 if cube else 4, history_len=3),
        solver=dict(batch_size=1, num_samples=300, var_scale=1.0 if cube else 0.30,
                    n_steps=30 if cube else 1, topk=30, n_knots=25 if cube else 12,
                    conditioned_bank_topk=32, n_elite_keep=0 if cube else 5,
                    return_best=not cube, device='cuda'),
        chunk_size=50, image_size=196,
    )


def cases(directory, seed):
    case_dir = directory / 'cases'
    if directory.name == 'cube':
        return json.loads((case_dir / f'{seed}.json').read_text())
    return [case for i in range(8)
            for case in json.loads((case_dir / f'shard{i:02}.json').read_text())]


# The planner only receives the current observation, the specified goal and
# its own action history. Never pass through raw simulator dictionaries.
POLICY_KEYS = frozenset({
    "pixels", "proprio", "action", "goal", "goal_proprio",
    "terminated", "_needs_flush", "id", "step_idx", *OGBCUBE_PROPRIO_KEYS,
})


def policy_inputs(info):
    return {key: value for key, value in info.items() if key in POLICY_KEYS}


class Dataset:
    """An evaluation pair contains no demonstration actions or intermediate frames."""

    def __init__(self, directory):
        self.directory = directory
        self.cube = directory.name == 'cube'
        if self.cube:
            if 'swm/OGBCube-v0' not in gym.registry:
                gym.register('swm/OGBCube-v0', disable_env_checker=True,
                             entry_point='evaluation.runtime.envs.ogbench.cube_env:CubeEnv')
        else:
            from .environments import register_mw
            register_mw()

    def pair(self, episode, start, offset):
        if offset != (25 if self.cube else 160):
            raise ValueError('Goal offset differs from the supplied evaluation pairs.')
        reset_keys = {
            'cube': ('qpos', 'qvel', 'variation_floor_color', 'variation_camera_angle_delta',
                     'variation_light_intensity'),
            'drawer': ('seed', 'task_index', 'background_base', 'background_dynamics',
                       'physical', 'background_seed', 'dynamics_seed', 'physical_seed',
                       'qpos', 'qvel', 'freeze_background'),
            'faucet': ('seed', 'visual_seed', 'state'),
        }[self.directory.name]
        expected = {'pixels', 'proprio', 'goal_pixels', 'goal_proprio', *reset_keys}
        if self.cube:
            expected.update(('target_pos', 'target_quat'))
        path = self.directory / 'samples' / f'{episode}-{start}.npz'
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != expected or len(f.files) != len(expected):
                raise ValueError(f'Unexpected fields in {path.name}')
            initial = {k: f[k] for k in ('pixels', 'proprio', *reset_keys)}
            goal = {'pixels': f['goal_pixels'], 'proprio': f['goal_proprio']}
            if self.cube:
                # Used only to configure the simulator's goal and stopping test.
                goal.update(target_pos=f['target_pos'], target_quat=f['target_quat'])
        return initial, goal


def policy(model, directory, cfg, seed):
    cube = directory.name == 'cube'
    action, proprio = [
        processor_from_stats(*(getattr(model, f'normalization_{key}_{stat}').cpu().numpy()
                               for stat in ('mean', 'std'))) for key in ('raw_action', 'proprio')
    ]
    transform = v2.Compose([
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Resize(cfg['image_size']),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    solver = TemporalBasisCEMSolver(
        cost=ChunkedCostEvaluator(model, cfg['chunk_size']), seed=seed, **cfg['solver'],
        native_action_prior_path=None if cube else str(directory / 'prior.npz'),
        native_action_conditioned_bank_path=str(directory / 'bank.npz'))
    cls = OGBCubeWorldModelPolicy if cube else WorldModelPolicy
    return cls(solver=solver, config=PlanConfig(**cfg['plan']),
               process=dict(action=action, proprio=proprio, goal_proprio=proprio),
               transform=dict(pixels=transform, goal=transform), history_keys=('pixels', 'proprio'))


def rollout(model, directory, cfg, initial, target, streams, generator):
    """Advance one case by one replan at a time, preserving its simulator state."""
    def make():
        env = gym.make(cfg['env'], max_episode_steps=2 * cfg['budget'], **cfg['options'])
        return MegaWrapper(env, image_shape=(224, 224))

    model.clear_cache()
    pool = EnvPool([make])
    env = pool.envs[0]
    try:
        raw = env.unwrapped
        env.action_space.seed(streams['env'])
        pool.action_space.seed(streams['env'])
        cube = directory.name == 'cube'
        if cube:
            options = {'variation_values': {
                'floor.color': initial['variation_floor_color'].reshape(2, 3),
                'camera.angle_delta': initial['variation_camera_angle_delta'][:2].reshape(1, 2),
                'light.intensity': initial['variation_light_intensity'],
            }}
        else:
            options = raw.reset_options_from_dataset(initial)
        # Replay the stored physical task and disturbances, including its reset seed.
        reset = int(initial["seed"][0]) if "seed" in initial else streams["env"]
        _, info = pool.reset(seed=[reset], options=[options])
        if cube:
            raw.set_state(qpos=initial['qpos'], qvel=initial['qvel'])
            raw.set_target_pos(cube_id=0, target_pos=target['target_pos'],
                               target_quat=target['target_quat'])
        # Use the released pair for the first observation and the fixed goal.
        for key in ('pixels', 'proprio'):
            info[key] = initial[key][None, None].copy()
        goal = {'goal': target['pixels'][None, None], 'goal_proprio': target['proprio'][None, None]}
        planner = policy(model, directory, cfg, streams['planner'])
        planner.solver.torch_gen = generator
        planner.set_env(pool)
        actions = []
        for _ in range(cfg['budget']):
            if len(actions) % planner.flatten_receding_horizon == 0:
                if actions:
                    yield
                model.clear_cache()
            info.update({k: v.copy() for k, v in goal.items()})
            command = planner.get_action(policy_inputs(info))
            _, _, done, truncated, info = pool.step(command)
            actions.append(np.array(command[0], copy=True))
            if done[0] or truncated[0]:
                break
        return np.stack(actions), bool(done[0])
    finally:
        env.close()
