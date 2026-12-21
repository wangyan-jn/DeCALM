"""CEM over a low-dimensional linear temporal action basis."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .cem import CEMSolver
from .utils import prepare_init_action


class TemporalBasisCEMSolver(CEMSolver):
    """Optimize linear action knots and expand them to the model horizon.

    Long-horizon manipulation makes ordinary CEM search one independent
    variable per native control.  This solver keeps the exact same world-model
    cost and CEM budget, but searches ``n_knots * native_action_dim`` variables.
    The knots are linearly interpolated on the native-control timeline and then
    packed back into the model's macro-action representation.
    """

    def __init__(
        self,
        *args: Any,
        n_knots: int = 12,
        native_action_prior_path: str | None = None,
        native_action_bank_path: str | None = None,
        native_action_conditioned_bank_path: str | None = None,
        conditioned_bank_topk: int = 0,
        n_elite_keep: int = 0,
        return_best: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if n_knots < 2:
            raise ValueError('n_knots must be at least 2')
        self.n_knots = int(n_knots)
        self.native_action_prior_path = native_action_prior_path
        self.native_action_bank_path = native_action_bank_path
        self.native_action_conditioned_bank_path = native_action_conditioned_bank_path
        self.conditioned_bank_topk = int(conditioned_bank_topk)
        self.n_elite_keep = int(n_elite_keep)
        self.return_best = bool(return_best)
        self._raw_action_prior = None
        self._action_prior = None
        self._raw_action_bank = None
        self._action_bank = None
        self._raw_action_conditioned_bank = None
        self._action_conditioned_bank = None
        self._raw_conditioning_proprio = None
        self._raw_conditioning_goal_proprio = None
        self._conditioning_proprio = None
        self._conditioning_goal_proprio = None
        self._conditioning_active_dims = None
        if native_action_prior_path is not None:
            loaded = np.load(native_action_prior_path)
            raw = loaded['raw_action'] if hasattr(loaded, 'files') else loaded
            raw = np.asarray(raw, dtype=np.float32)
            if raw.ndim != 2:
                raise ValueError(
                    'native action prior must have shape (time, action_dim), '
                    f'got {raw.shape}'
                )
            self._raw_action_prior = raw
        if native_action_bank_path is not None:
            loaded = np.load(native_action_bank_path)
            raw = (
                loaded['raw_action_bank']
                if hasattr(loaded, 'files') else loaded
            )
            raw = np.asarray(raw, dtype=np.float32)
            if raw.ndim != 3:
                raise ValueError(
                    'native action bank must have shape '
                    '(candidates, time, action_dim), '
                    f'got {raw.shape}'
                )
            self._raw_action_bank = raw
        if native_action_conditioned_bank_path is not None:
            loaded = np.load(native_action_conditioned_bank_path)
            raw = np.asarray(loaded['raw_action_bank'], dtype=np.float32)
            conditioning = np.asarray(
                loaded['conditioning_proprio'], dtype=np.float32
            )
            conditioning_goal = (
                np.asarray(loaded['conditioning_goal_proprio'], dtype=np.float32)
                if 'conditioning_goal_proprio' in loaded.files else None
            )
            active = np.asarray(
                loaded['conditioning_active_dims'], dtype=np.int64
            )
            if raw.ndim != 3 or conditioning.ndim != 2:
                raise ValueError('conditioned action bank has invalid shape')
            if len(raw) != len(conditioning):
                raise ValueError('conditioned actions/proprios length mismatch')
            if conditioning_goal is not None and (
                conditioning_goal.ndim != 2
                or conditioning_goal.shape != conditioning.shape
            ):
                raise ValueError(
                    'conditioned goal proprios must match current proprios: '
                    f'{conditioning_goal.shape} != {conditioning.shape}'
                )
            if self.conditioned_bank_topk < 1:
                raise ValueError('conditioned_bank_topk must be positive')
            if self.conditioned_bank_topk >= self.num_samples:
                raise ValueError('conditioned_bank_topk must be below num_samples')
            self._raw_action_conditioned_bank = raw
            self._raw_conditioning_proprio = conditioning
            self._raw_conditioning_goal_proprio = conditioning_goal
            self._conditioning_active_dims = torch.from_numpy(active)

    def set_action_processor(self, processor: Any) -> None:
        """Normalize a train-only raw action prior with the model's scaler."""
        if self._raw_action_prior is not None:
            raw = torch.from_numpy(self._raw_action_prior).T.unsqueeze(0)
            resized = F.interpolate(
                raw,
                size=self.native_horizon,
                mode='linear',
                align_corners=True,
            ).squeeze(0).T.numpy()
            normalized = np.asarray(
                processor.transform(resized), dtype=np.float32
            )
            self._action_prior = torch.from_numpy(normalized.reshape(
                self.horizon, self.action_dim
            ))
        if self._raw_action_bank is not None:
            resized_bank = self._resize_raw_action_bank(
                self._raw_action_bank
            )
            if resized_bank.shape[-1] != self._action_dim:
                raise ValueError(
                    'native action bank dimension does not match environment: '
                    f'{resized_bank.shape[-1]} != {self._action_dim}'
                )
            normalized_bank = self._normalize_action_bank(
                resized_bank, processor
            )
            self._action_bank = torch.from_numpy(normalized_bank.reshape(
                len(normalized_bank), self.horizon, self.action_dim
            ))
        if self._raw_action_conditioned_bank is not None:
            resized_bank = self._resize_raw_action_bank(
                self._raw_action_conditioned_bank
            )
            normalized_bank = self._normalize_action_bank(
                resized_bank, processor
            )
            self._action_conditioned_bank = torch.from_numpy(
                normalized_bank.reshape(
                    len(normalized_bank), self.horizon, self.action_dim
                )
            )

    def _resize_raw_action_bank(self, raw_bank: np.ndarray) -> np.ndarray:
        """Resize a native bank without copying when its horizon already fits."""
        raw_bank = np.asarray(raw_bank, dtype=np.float32)
        if raw_bank.shape[1] == self.native_horizon:
            return raw_bank
        return F.interpolate(
            torch.from_numpy(raw_bank).transpose(1, 2),
            size=self.native_horizon,
            mode='linear',
            align_corners=True,
        ).transpose(1, 2).numpy()

    def _normalize_action_bank(
        self, raw_bank: np.ndarray, processor: Any
    ) -> np.ndarray:
        """Normalize a large action bank in float32 with bounded memory.

        ``sklearn.StandardScaler.transform`` may promote/copy a flattened
        multi-million-row OGBench bank.  Its fitted affine transform is exact,
        so use the exposed statistics directly when available and retain the
        generic processor fallback for other implementations.
        """
        mean = getattr(processor, 'mean_', None)
        scale = getattr(processor, 'scale_', None)
        if mean is not None and scale is not None:
            mean = np.asarray(mean, dtype=np.float32).reshape(
                1, 1, self._action_dim
            )
            scale = np.asarray(scale, dtype=np.float32).reshape(
                1, 1, self._action_dim
            )
            if np.any(scale <= 0):
                raise ValueError('action normalization scale must be positive')
            normalized = np.empty_like(raw_bank, dtype=np.float32)
            np.subtract(raw_bank, mean, out=normalized)
            np.divide(normalized, scale, out=normalized)
            return normalized
        return np.asarray(
            processor.transform(
                raw_bank.reshape(-1, self._action_dim)
            ), dtype=np.float32,
        ).reshape(raw_bank.shape)

    def set_conditioning_processor(self, processor: Any) -> None:
        """Normalize train-only conditioning proprio with checkpoint stats."""
        if self._raw_conditioning_proprio is not None:
            normalized = np.asarray(
                processor.transform(self._raw_conditioning_proprio),
                dtype=np.float32,
            )
            self._conditioning_proprio = torch.from_numpy(normalized)
        if self._raw_conditioning_goal_proprio is not None:
            normalized_goal = np.asarray(
                processor.transform(self._raw_conditioning_goal_proprio),
                dtype=np.float32,
            )
            self._conditioning_goal_proprio = torch.from_numpy(normalized_goal)

    @property
    def supports_initial_plan_mask(self) -> bool:
        return True

    def set_action_bounds(self, low: Any, high: Any) -> None:
        """Store both native-coordinate and packed macro-action bounds."""
        low_array = np.asarray(low, dtype=np.float32)
        high_array = np.asarray(high, dtype=np.float32)
        if low_array.ndim == 1:
            low_array = np.broadcast_to(
                low_array[None], (self._n_envs, low_array.size)
            )
        if high_array.ndim == 1:
            high_array = np.broadcast_to(
                high_array[None], (self._n_envs, high_array.size)
            )
        low_array = low_array.reshape(self._n_envs, -1)
        high_array = high_array.reshape(self._n_envs, -1)
        if (
            low_array.shape[1] != self._action_dim
            or high_array.shape != low_array.shape
        ):
            raise ValueError(
                'action bounds must match the native action dimension: '
                f'low={low_array.shape}, high={high_array.shape}, '
                f'dim={self._action_dim}'
            )
        if not np.all(low_array < high_array):
            raise ValueError(
                'every action lower bound must be below its upper bound'
            )
        self._native_action_low = torch.from_numpy(low_array.copy())
        self._native_action_high = torch.from_numpy(high_array.copy())
        self._action_low = torch.from_numpy(
            np.tile(low_array, (1, self._config.action_block)).copy()
        )
        self._action_high = torch.from_numpy(
            np.tile(high_array, (1, self._config.action_block)).copy()
        )

    @property
    def native_horizon(self) -> int:
        return self.horizon * self._config.action_block

    def _compress(self, actions: torch.Tensor) -> torch.Tensor:
        """Map packed macro actions ``(B,H,block*D)`` to ``(B,K,D)``."""
        batch = actions.shape[0]
        native = actions.reshape(
            batch, self.horizon, self._config.action_block, self._action_dim
        ).reshape(batch, self.native_horizon, self._action_dim)
        knots = F.interpolate(
            native.transpose(1, 2),
            size=self.n_knots,
            mode='linear',
            align_corners=True,
        )
        return knots.transpose(1, 2)

    def _expand(self, knots: torch.Tensor) -> torch.Tensor:
        """Map ``(...,K,D)`` knots to packed ``(...,H,block*D)`` actions."""
        leading = knots.shape[:-2]
        flat = knots.reshape(-1, self.n_knots, self._action_dim)
        native = F.interpolate(
            flat.transpose(1, 2),
            size=self.native_horizon,
            mode='linear',
            align_corners=True,
        ).transpose(1, 2)
        return native.reshape(
            *leading, self.horizon, self.action_dim
        )

    @torch.inference_mode()
    def solve(
        self, info_dict: dict, init_action: torch.Tensor | None = None
    ) -> dict:
        outputs: dict[str, Any] = {'costs': [], 'mean': [], 'var': []}
        total_envs = len(next(iter(info_dict.values())))
        use_initial_bank = init_action is None and self._action_bank is not None
        initial_mask = info_dict.get('_initial_plan_mask')
        if initial_mask is None:
            initial_mask = torch.full(
                (total_envs,), init_action is None, dtype=torch.bool
            )
        else:
            initial_mask = torch.as_tensor(initial_mask, dtype=torch.bool).reshape(-1)
        info_dict = {
            key: value for key, value in info_dict.items()
            if key != '_initial_plan_mask'
        }
        use_conditioned_bank = (
            self._action_conditioned_bank is not None
            and self._conditioning_proprio is not None
            and bool(initial_mask.any())
        )
        selected_conditioned = torch.full(
            (total_envs, self.conditioned_bank_topk), -1, dtype=torch.long
        )
        if use_conditioned_bank:
            query = info_dict.get('proprio')
            if query is None:
                raise KeyError('conditioned action bank requires proprio')
            query = torch.as_tensor(query).detach().cpu()
            if query.ndim == 3:
                query = query[:, -1]
            if query.ndim != 2:
                raise ValueError(f'unexpected proprio shape: {tuple(query.shape)}')
            reference = self._conditioning_proprio
            if self._conditioning_goal_proprio is not None:
                goal_query = info_dict.get('goal_proprio')
                if goal_query is None:
                    raise KeyError(
                        'state-goal conditioned action bank requires goal_proprio'
                    )
                goal_query = torch.as_tensor(goal_query).detach().cpu()
                if goal_query.ndim == 3:
                    goal_query = goal_query[:, -1]
                if goal_query.ndim != 2:
                    raise ValueError(
                        f'unexpected goal_proprio shape: {tuple(goal_query.shape)}'
                    )
                query = torch.cat((query, goal_query), dim=-1)
                reference = torch.cat(
                    (reference, self._conditioning_goal_proprio), dim=-1
                )
            active = self._conditioning_active_dims
            # Avoid materializing (env, bank, feature), which is harmless for
            # MetaWorld's 300 rows but exceeds a gigabyte for OGBench's dense
            # train-window bank.  The matrix identity is the same mean squared
            # Euclidean distance and only stores (env, bank).
            query_active = query[:, active].float()
            reference_active = reference[:, active].float()
            distances = (
                query_active.square().sum(dim=1, keepdim=True)
                + reference_active.square().sum(dim=1).unsqueeze(0)
                - 2.0 * query_active @ reference_active.T
            ).clamp_min_(0.0)
            distances.div_(float(len(active)))
            nearest = torch.topk(
                distances, k=min(self.conditioned_bank_topk, len(reference)),
                dim=1, largest=False,
            ).indices
            selected_conditioned[:, :nearest.shape[1]] = nearest

        if init_action is None and self._action_prior is not None:
            full_init = self._action_prior.unsqueeze(0).expand(
                total_envs, -1, -1
            ).to(device=self.device, dtype=self.dtype)
        else:
            full_init = prepare_init_action(
                self.cost,
                info_dict,
                init_action,
                self.horizon,
                n_envs=total_envs,
                action_dim=self.action_dim,
            ).to(device=self.device, dtype=self.dtype)
        knot_mean = self._compress(full_init)
        knot_var = torch.full_like(knot_mean, self.var_scale)
        selected_knots = knot_mean.clone()

        for cb in self.callbacks:
            cb.reset()

        for start_idx in range(0, total_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, total_envs)
            current_bs = end_idx - start_idx
            batch_mean = knot_mean[start_idx:end_idx]
            batch_var = knot_var[start_idx:end_idx]

            expanded_infos = {}
            for key, value in info_dict.items():
                value_batch = value[start_idx:end_idx]
                if torch.is_tensor(value):
                    target_dtype = (
                        self.dtype if value_batch.is_floating_point() else None
                    )
                    value_batch = (
                        value_batch.to(self.device, dtype=target_dtype)
                        .unsqueeze(1)
                        .expand(
                            current_bs,
                            self.num_samples,
                            *value_batch.shape[1:],
                        )
                    )
                elif isinstance(value, np.ndarray):
                    value_batch = np.repeat(
                        value_batch[:, None], self.num_samples, axis=1
                    )
                expanded_infos[key] = value_batch

            low = self._native_action_low[start_idx:end_idx].to(
                self.device, dtype=self.dtype
            )[:, None, None]
            high = self._native_action_high[start_idx:end_idx].to(
                self.device, dtype=self.dtype
            )[:, None, None]
            batch_indices = (
                torch.arange(current_bs, device=self.device)
                .unsqueeze(1)
                .expand(-1, self.topk)
            )
            for cb in self.callbacks:
                cb.start_batch()

            final_batch_cost = None
            prev_topk_knots = None
            best_cost = torch.full(
                (current_bs,), float('inf'), device=self.device,
                dtype=self.dtype,
            )
            best_knots = batch_mean.clone()
            for step in range(self.n_steps):
                knot_candidates = torch.randn(
                    current_bs,
                    self.num_samples,
                    self.n_knots,
                    self._action_dim,
                    generator=self.torch_gen,
                    device=self.device,
                    dtype=self.dtype,
                )
                knot_candidates = (
                    knot_candidates * batch_var.unsqueeze(1)
                    + batch_mean.unsqueeze(1)
                ).clamp(min=low, max=high)
                knot_candidates[:, 0] = batch_mean.clamp(
                    min=low[:, 0], max=high[:, 0]
                )
                if step == 0 and use_initial_bank:
                    bank = self._action_bank.to(
                        device=self.device, dtype=self.dtype
                    )
                    bank_knots = self._compress(bank)
                    n_bank = min(self.num_samples, bank_knots.shape[0])
                    knot_candidates[:, :n_bank] = bank_knots[
                        None, :n_bank
                    ].clamp(min=low, max=high)
                if step == 0 and use_conditioned_bank:
                    rows = torch.arange(start_idx, end_idx)
                    active_rows = torch.nonzero(
                        initial_mask[rows], as_tuple=False
                    ).reshape(-1).tolist()
                    if active_rows:
                        bank = self._action_conditioned_bank.to(
                            device=self.device, dtype=self.dtype
                        )
                        for local_row in active_rows:
                            chosen = selected_conditioned[
                                start_idx + local_row
                            ]
                            chosen = chosen[chosen >= 0].to(self.device)
                            n_bank = min(len(chosen), self.num_samples - 1)
                            bank_knots = self._compress(bank[chosen[:n_bank]])
                            knot_candidates[
                                local_row, 1:1 + n_bank
                            ] = bank_knots.clamp(
                                min=low[local_row], max=high[local_row]
                            )
                if prev_topk_knots is not None and self.n_elite_keep > 0:
                    n_keep = min(
                        self.n_elite_keep, prev_topk_knots.shape[1]
                    )
                    knot_candidates[:, 1:1 + n_keep] = prev_topk_knots[
                        :, :n_keep
                    ]
                candidates = self._expand(knot_candidates)
                costs = self.cost.get_cost(expanded_infos, candidates)
                if not isinstance(costs, torch.Tensor):
                    raise TypeError(
                        f'Expected cost torch.Tensor, got {type(costs)}'
                    )
                expected = (current_bs, self.num_samples)
                if tuple(costs.shape) != expected:
                    raise ValueError(
                        f'Expected cost shape {expected}, got {tuple(costs.shape)}'
                    )

                topk_vals, topk_inds = torch.topk(
                    costs, k=self.topk, dim=1, largest=False
                )
                topk_knots = knot_candidates[batch_indices, topk_inds]
                prev_topk_knots = topk_knots
                improved = topk_vals[:, 0] < best_cost
                best_cost = torch.where(
                    improved, topk_vals[:, 0], best_cost
                )
                best_knots = torch.where(
                    improved[:, None, None], topk_knots[:, 0], best_knots
                )
                prev_mean, prev_var = batch_mean, batch_var
                batch_mean = topk_knots.mean(dim=1)
                batch_var = topk_knots.std(dim=1).clamp_min(1e-6)
                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()

                for cb in self.callbacks:
                    cb(
                        step=step,
                        candidates=candidates,
                        costs=costs,
                        topk_vals=topk_vals,
                        topk_inds=topk_inds,
                        topk_candidates=self._expand(topk_knots),
                        mean=self._expand(batch_mean),
                        var=batch_var,
                        prev_mean=self._expand(prev_mean),
                        prev_var=prev_var,
                    )

            knot_mean[start_idx:end_idx] = batch_mean
            knot_var[start_idx:end_idx] = batch_var
            if self.return_best:
                selected_knots[start_idx:end_idx] = best_knots
                outputs['costs'].extend(best_cost.cpu().tolist())
            else:
                selected_knots[start_idx:end_idx] = batch_mean
                outputs['costs'].extend(final_batch_cost)

        actions = self._expand(selected_knots).detach().cpu()
        outputs['actions'] = actions
        outputs['mean'] = [actions]
        outputs['var'] = [knot_var.detach().cpu()]
        if use_conditioned_bank:
            outputs['conditioned_bank_indices'] = selected_conditioned
        if self.callbacks:
            outputs['callbacks'] = {}
            for cb in self.callbacks:
                cb.end_solve()
                outputs['callbacks'][cb.output_key] = cb.history
        return outputs
