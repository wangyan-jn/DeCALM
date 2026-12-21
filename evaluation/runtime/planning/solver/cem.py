"""Cross Entropy Method solver for model-based planning."""

import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box
from loguru import logger as logging

from .utils import prepare_init_action
from .solver import Costable


class CEMSolver:
    """Cross Entropy Method solver for action optimization.

    Args:
        cost: Cost object to plan against (a Costable, e.g. a ShootingCostEvaluator).
        batch_size: Number of environments to process in parallel.
        num_samples: Number of action candidates to sample per iteration.
        var_scale: Initial variance scale for the action distribution.
        n_steps: Number of CEM iterations.
        topk: Number of elite samples to keep for distribution update.
        device: Device for tensor computations.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        cost: Costable,
        batch_size: int = 1,
        num_samples: int = 300,
        var_scale: float = 1,
        n_steps: int = 30,
        topk: int = 30,
        device: str | torch.device = 'cpu',
        seed: int = 1234,
        callbacks: list[Any] | None = None,
    ) -> None:
        self.cost = cost
        self.batch_size = batch_size
        self.var_scale = var_scale
        self.num_samples = num_samples
        self.n_steps = n_steps
        self.topk = topk
        self.device = device
        self.torch_gen = torch.Generator(device=device).manual_seed(seed)
        self.callbacks = list(callbacks) if callbacks else []
        try:
            self._dtype = next(cost.parameters()).dtype
        except (AttributeError, StopIteration):
            self._dtype = torch.float32

    def configure(
        self, *, action_space: gym.Space, n_envs: int, config: Any
    ) -> None:
        """Configure the solver with environment specifications."""
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))
        self._configured = True

        if isinstance(action_space, Box):
            # CEM's Gaussian has unbounded support.  Without an explicit
            # projection it can exploit world-model extrapolation far outside
            # the action distribution and return controls the real env cannot
            # execute faithfully.  Start with the environment bounds; a
            # normalized policy may replace these via set_action_bounds().
            low = np.asarray(action_space.low).reshape(n_envs, -1)
            high = np.asarray(action_space.high).reshape(n_envs, -1)
            self.set_action_bounds(low, high)
        else:
            self._action_low = None
            self._action_high = None
            logging.warning(
                f'Action space is discrete, got {type(action_space)}. CEMSolver may not work as expected.'
            )

    def set_action_bounds(self, low: Any, high: Any) -> None:
        """Set per-environment bounds in the solver's action coordinates.

        ``WorldModelPolicy`` calls this a second time after normalizing the
        native environment bounds, because CEM candidates live in model space
        while the returned plan is inverse-transformed before execution.
        """
        low = np.asarray(low, dtype=np.float32)
        high = np.asarray(high, dtype=np.float32)
        if low.ndim == 1:
            low = np.broadcast_to(low[None], (self._n_envs, low.size))
        if high.ndim == 1:
            high = np.broadcast_to(high[None], (self._n_envs, high.size))
        low = low.reshape(self._n_envs, -1)
        high = high.reshape(self._n_envs, -1)
        if low.shape[1] != self._action_dim or high.shape != low.shape:
            raise ValueError(
                'action bounds must match the native action dimension: '
                f'low={low.shape}, high={high.shape}, dim={self._action_dim}'
            )
        if not np.all(low < high):
            raise ValueError('every action lower bound must be below its upper bound')
        # A macro action is flattened as [a_t, a_t+1, ...], so tile the
        # complete native vector rather than repeating each scalar.
        self._action_low = torch.from_numpy(
            np.tile(low, (1, self._config.action_block)).copy()
        )
        self._action_high = torch.from_numpy(
            np.tile(high, (1, self._config.action_block)).copy()
        )

    @property
    def n_envs(self) -> int:
        """Number of parallel environments."""
        return self._n_envs

    @property
    def action_dim(self) -> int:
        """Flattened action dimension including action_block grouping."""
        return self._action_dim * self._config.action_block

    @property
    def horizon(self) -> int:
        """Planning horizon in timesteps."""
        return self._config.horizon

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        """Make solver callable, forwarding to solve()."""
        return self.solve(*args, **kwargs)
