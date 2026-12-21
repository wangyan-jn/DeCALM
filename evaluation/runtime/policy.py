from collections import deque
from dataclasses import dataclass
from typing import Any
from collections.abc import Callable

import numpy as np
import torch
from torchvision import tv_tensors

from evaluation.runtime.buffer import HistoryBuffer
from evaluation.runtime.planning.solver import Solver
from evaluation.runtime.protocols import Actionable, Transformable

# info-dict key under which WorldModelPolicy supplies the executed past
# action blocks (solver space, shape (B, history_len - 1, blocked_dim))
ACTION_HISTORY_KEY = 'action_history'


@dataclass(frozen=True)
class PlanConfig:
    """Configuration for the MPC planning loop.

    Attributes:
        horizon: Planning horizon in number of steps.
        receding_horizon: Number of steps to execute before re-planning.
        history_len: Number of observation frames (in ``action_block``
            timesteps, including the current frame) supplied to the world
            model at planning time. Values above 1 additionally supply the
            ``history_len - 1`` executed action blocks between those frames
            via ``info['action_history']``, and require a rollout-based
            ``Dynamics`` model (LeWM/PLDM/PreJEPA); Markovian ``Costable``
            models (TD-MPC2) only support the default of 1. **Warm-up
            behavior**: during the first ``(history_len - 1) *
            action_block`` env steps of each episode the context is
            simply shorter — it grows from 1 frame at the first plan up
            to ``history_len``, containing only real frames. Synthetic
            padding (copies of an env's oldest frame, with zero action
            blocks — as if the env had been stationary) is used only
            when a replan batch mixes envs at different fill levels
            (e.g. a freshly auto-reset env planning alongside envs with
            full histories), since their histories must stack into one
            tensor.
        history_max_len: Capacity (in env steps) of the per-env history
            buffer. ``None`` means derive
            ``(history_len - 1) * action_block + 1`` — the smallest size
            that yields ``history_len`` strided frames with a full action
            block between each consecutive pair. Set higher to retain
            more raw history than you sample.
        action_block: Number of times each action is repeated (frameskip).
        warm_start: Whether to use the previous plan to initialize the next one.
    """

    horizon: int
    receding_horizon: int
    history_len: int = 1
    history_max_len: int | None = None
    action_block: int = 1
    warm_start: bool = True

    def __post_init__(self) -> None:
        if self.history_len < 1:
            raise ValueError(
                f'history_len must be >= 1, got {self.history_len}'
            )

    @property
    def plan_len(self) -> int:
        """Total plan length in environment steps."""
        return self.horizon * self.action_block


class BasePolicy:
    """Base class for agent policies.

    Attributes:
        env: The environment the policy is associated with.
        type: A string identifier for the policy type.
    """

    env: Any
    type: str

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the base policy.

        Args:
            **kwargs: Additional configuration parameters.
        """
        self.env = None
        self.type = 'base'
        for arg, value in kwargs.items():
            setattr(self, arg, value)

    def get_action(self, obs: Any, **kwargs: Any) -> np.ndarray:
        """Get action from the policy given the observation.

        Args:
            obs: The current observation from the environment.
            **kwargs: Additional parameters for action selection.

        Returns:
            Selected action as a numpy array.

        Raises:
            NotImplementedError: If not implemented by a subclass.
        """
        raise NotImplementedError

    def set_env(self, env: Any) -> None:
        """Associate this policy with an environment.

        Args:
            env: The environment to associate.
        """
        self.env = env

    def _prepare_info(self, info_dict: dict) -> dict[str, torch.Tensor]:
        """Pre-process and transform observations.

        Applies preprocessing (via `self.process`) and transformations (via `self.transform`)
        to observation data. Used by subclasses like FeedForwardPolicy and WorldModelPolicy.
        Returns a new dict; the input is not mutated.

        Args:
            info_dict: Raw observation dictionary from the environment.

        Returns:
            A dictionary of processed tensors.

        Raises:
            ValueError: If an expected numpy array is missing for processing.
        """
        out = {}
        for k, v in info_dict.items():
            is_numpy = isinstance(v, (np.ndarray | np.generic))

            if hasattr(self, 'process') and k in self.process:
                if not is_numpy:
                    raise ValueError(
                        f"Expected numpy array for key '{k}' in process, got {type(v)}"
                    )

                # flatten extra dimensions if needed
                shape = v.shape
                if len(shape) > 2:
                    v = v.reshape(-1, *shape[2:])

                # process and reshape back
                v = self.process[k].transform(v)
                v = v.reshape(shape)

            # collapse env and time dimensions for transform (e, t, ...) -> (e * t, ...)
            # then restore after transform
            if hasattr(self, 'transform') and k in self.transform:
                shape = None
                if is_numpy or torch.is_tensor(v):
                    if v.ndim > 2:
                        shape = v.shape
                        v = v.reshape(-1, *shape[2:])
                if k.startswith('pixels') or k.startswith('goal'):
                    # permute channel first for transform
                    if is_numpy:
                        v = np.transpose(v, (0, 3, 1, 2))
                    else:
                        v = v.permute(0, 3, 1, 2)
                v = torch.stack(
                    [self.transform[k](tv_tensors.Image(x)) for x in v]
                )
                is_numpy = isinstance(v, (np.ndarray | np.generic))

                if shape is not None:
                    v = v.reshape(*shape[:2], *v.shape[1:])

            if is_numpy and v.dtype.kind not in 'USO':
                v = torch.from_numpy(v)

            out[k] = v

        return out


class WorldModelPolicy(BasePolicy):
    """Policy using a world model and planning solver for action selection."""

    def __init__(
        self,
        solver: Solver,
        config: PlanConfig,
        process: dict[str, Transformable] | None = None,
        transform: dict[str, Callable[[torch.Tensor], torch.Tensor]]
        | None = None,
        history_keys: tuple[str, ...] = ('pixels',),
        **kwargs: Any,
    ) -> None:
        """Initialize the world model policy.

        Args:
            solver: The planning solver to use.
            config: MPC planning configuration.
            process: Dictionary of data preprocessors for specific keys.
            transform: Dictionary of tensor transformations (e.g., image transforms).
            history_keys: Observation keys stacked over the last
                ``config.history_len`` block timesteps when replanning
                (only used when ``history_len > 1``). The executed action
                blocks between those frames are supplied alongside under
                ``'action_history'``.
            **kwargs: Additional configuration parameters.
        """
        super().__init__(**kwargs)

        self.type = 'world_model'
        self.cfg = config
        self.solver = solver
        self.process = process or {}
        self.transform = transform or {}
        self.history_keys = tuple(history_keys)
        self._action_buffer: list[deque[torch.Tensor]] | None = None
        self._next_init: torch.Tensor | None = None
        self._history_buffer: HistoryBuffer | None = None
        self._episode_initial_plan: list[bool] | None = None

    @property
    def flatten_receding_horizon(self) -> int:
        """Receding horizon in environment steps (with frameskip)."""
        return self.cfg.receding_horizon * self.cfg.action_block

    def set_env(self, env: Any) -> None:
        """Configure the policy and solver for the given environment.

        Args:
            env: The environment to associate with the policy.
        """
        self.env = env
        n_envs = getattr(env, 'num_envs', 1)
        self.solver.configure(
            action_space=env.action_space, n_envs=n_envs, config=self.cfg
        )
        if 'action' in self.process and hasattr(
            self.solver, 'set_action_bounds'
        ):
            # Planning happens in normalized/model coordinates.  Convert the
            # real environment's legal controls into those coordinates so the
            # optimizer never queries the world model off-distribution.
            single = env.single_action_space
            if hasattr(single, 'low') and hasattr(single, 'high'):
                low = np.asarray(single.low).reshape(1, -1)
                high = np.asarray(single.high).reshape(1, -1)
                processor = self.process['action']
                self.solver.set_action_bounds(
                    processor.transform(low).reshape(-1),
                    processor.transform(high).reshape(-1),
                )
                if hasattr(self.solver, 'set_action_processor'):
                    # Some long-horizon solvers optionally initialize from a
                    # train-only native-action proposal.  Let the solver use
                    # the exact checkpoint normalization rather than baking
                    # one checkpoint's statistics into the prior artifact.
                    self.solver.set_action_processor(processor)
        if 'proprio' in self.process and hasattr(
            self.solver, 'set_conditioning_processor'
        ):
            self.solver.set_conditioning_processor(self.process['proprio'])
        self._action_buffer = [
            deque(maxlen=self.flatten_receding_horizon) for _ in range(n_envs)
        ]
        self._episode_initial_plan = [True for _ in range(n_envs)]
        if self.cfg.history_len > 1:
            max_len = self.cfg.history_max_len
            if max_len is None:
                max_len = (
                    self.cfg.history_len - 1
                ) * self.cfg.action_block + 1
            self._history_buffer = HistoryBuffer(
                n_envs=n_envs,
                max_len=max_len,
                action_block=self.cfg.action_block,
                block_keys=('action',),
            )
        else:
            self._history_buffer = None

        assert isinstance(self.solver, Solver), (
            'Solver must implement the Solver protocol'
        )

    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:
        """Get action via planning with the world model.

        Args:
            info_dict: Current state information from the environment.
            **kwargs: Additional parameters for planning.

        Returns:
            The selected action(s) as a numpy array.
        """
        assert hasattr(self, 'env'), 'Environment not set for the policy'

        n_envs = self.env.num_envs

        needs_flush = info_dict.pop('_needs_flush', None)
        if needs_flush is not None:
            for i in range(n_envs):
                if needs_flush[i]:
                    self._action_buffer[i].clear()
                    if self._next_init is not None:
                        self._next_init[i] = 0
                    if self._episode_initial_plan is not None:
                        self._episode_initial_plan[i] = True
            if self._history_buffer is not None:
                flush_ids = [i for i in range(n_envs) if bool(needs_flush[i])]
                if flush_ids:
                    self._history_buffer.reset(flush_ids)

        info_dict = self._prepare_info(info_dict)

        if self._history_buffer is not None:
            self._history_buffer.append(
                {k: info_dict[k] for k in (*self.history_keys, 'action')}
            )

        terminated = info_dict.get('terminated')
        dead = (
            np.asarray(terminated, dtype=bool)
            if terminated is not None
            else np.zeros(n_envs, dtype=bool)
        )

        replan_idx = [
            i
            for i in range(n_envs)
            if len(self._action_buffer[i]) == 0 and not dead[i]
        ]

        if replan_idx:
            idx_tensor = torch.as_tensor(replan_idx, dtype=torch.long)
            sliced = {}
            for k, v in info_dict.items():
                if torch.is_tensor(v):
                    sliced[k] = v[idx_tensor]
                elif isinstance(v, np.ndarray):
                    sliced[k] = v[replan_idx]
                elif isinstance(v, list):
                    sliced[k] = [v[i] for i in replan_idx]
                else:
                    sliced[k] = v

            if self._history_buffer is not None:
                # replan calls land on block boundaries, so the strided
                # history is the frames at the last history_len boundaries
                # plus the executed blocks between them (solver space).
                # Request only as many frames as the fullest env in the
                # batch holds: early in an episode the context grows
                # 1 -> history_len with no synthetic frames; padding
                # occurs only when the batch mixes envs at different
                # fill levels (histories must stack into one tensor).
                n_frames = min(
                    self.cfg.history_len,
                    max(self._history_buffer.num_strided(replan_idx)),
                )
                history = self._history_buffer.get(
                    n_frames, env_ids=replan_idx
                )
                for k in self.history_keys:
                    sliced[k] = history[k]
                if 'action' in history:
                    sliced[ACTION_HISTORY_KEY] = history['action']

            if (
                self._episode_initial_plan is not None
                and getattr(self.solver, 'supports_initial_plan_mask', False)
            ):
                sliced['_initial_plan_mask'] = torch.as_tensor(
                    [self._episode_initial_plan[i] for i in replan_idx],
                    dtype=torch.bool,
                )

            sliced_init = (
                self._next_init[idx_tensor]
                if self._next_init is not None
                else None
            )

            outputs = self.solver(sliced, init_action=sliced_init)
            if self._episode_initial_plan is not None:
                for env_i in replan_idx:
                    self._episode_initial_plan[env_i] = False

            actions = outputs['actions']
            keep_horizon = self.cfg.receding_horizon
            plan = actions[:, :keep_horizon]
            rest = actions[:, keep_horizon:]

            if self.cfg.warm_start and rest.shape[1] > 0:
                if self._next_init is None:
                    self._next_init = torch.zeros(
                        n_envs, rest.shape[1], rest.shape[2], dtype=rest.dtype
                    )
                self._next_init[idx_tensor] = rest
            elif not self.cfg.warm_start:
                self._next_init = None

            plan = plan.reshape(
                len(replan_idx), self.flatten_receding_horizon, -1
            )

            for row, env_i in enumerate(replan_idx):
                self._action_buffer[env_i].extend(plan[row])

        single_shape = self.env.single_action_space.shape
        is_discrete = 'Discrete' in type(self.env.single_action_space).__name__

        action = torch.full(
            (n_envs, *single_shape),
            fill_value=0 if is_discrete else float('nan'),
            dtype=torch.long if is_discrete else torch.float32,
        )

        for i in range(n_envs):
            if not dead[i]:
                action[i] = self._action_buffer[i].popleft()

        action = action.reshape(*self.env.action_space.shape)
        action = action.numpy()

        if 'action' in self.process:
            action = self.process['action'].inverse_transform(action)

        # Defense in depth: custom solvers may not implement bounded search.
        # The environment should always receive an action in its declared
        # native domain.
        if hasattr(self.env.action_space, 'low'):
            action = np.clip(
                action, self.env.action_space.low, self.env.action_space.high
            )

        return action


# Alias for backward compatibility and type hinting
Policy = BasePolicy
