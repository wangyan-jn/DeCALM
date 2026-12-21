"""Planning costs for the DeCALM checkpoints."""

from itertools import permutations

import torch
from torch import nn
import torch.nn.functional as F

from .vision import VisualEncoder, RandomSlots, SlotSequence
from .transition import (
    BackgroundAdjustment, BackgroundPool, MaskedSlotPredictor, MultiLevelAlignment,
)


class Embedder(nn.Module):
    """Project a sequence of proprioceptive observations or action blocks."""

    def __init__(self, channels):
        super().__init__()
        self.patch_embed = nn.Conv1d(channels, 128, kernel_size=1)

    def forward(self, x):
        return self.patch_embed(x.float().transpose(1, 2)).transpose(1, 2)


class DeCALM(nn.Module):
    history_size = 3
    num_object_slots = 4
    encoder_image_size = 196

    def __init__(self, task, *, adjustment=True):
        super().__init__()
        self.task = task
        if task == "cube":
            action, raw, proprio, prototypes = 25, 5, 19, 8
        elif task in ("drawer", "faucet"):
            action, raw, proprio, prototypes = 16, 4, 18, 2
        else:
            raise ValueError(f"Unknown task {task}")
        self.encoder = VisualEncoder()
        self.initializer = RandomSlots()
        self.slot_attention = SlotSequence()
        self.action_encoder = Embedder(action)
        self.proprio_encoder = Embedder(proprio)
        self.background_mask_predictor = BackgroundPool()
        self.background_adjustment = BackgroundAdjustment(prototypes) if adjustment else None
        self.predictor = MaskedSlotPredictor()
        self.baseline_predictor = MaskedSlotPredictor()
        self.velocity_fusion = MultiLevelAlignment()
        for key, dim in (("action", action), ("proprio", proprio), ("raw_action", raw)):
            for stat in ("mean", "std"):
                self.register_buffer(f"normalization_{key}_{stat}", torch.empty(1, dim))
        self.register_buffer(
            "assignments", torch.tensor(list(permutations(range(4)))), persistent=False
        )

    def clear_cache(self):
        """Call before a new episode, especially if observation IDs are reused."""
        for name in ("_init_cached_info", "_goal_cached_info"):
            if hasattr(self, name):
                delattr(self, name)

    def encode(self, pixels, proprio, actions=None, initial=None):
        patches = self.encoder(pixels)
        if initial is None:
            initial = self.initializer(batch_size=pixels.shape[0])
        objects = self.slot_attention(initial, patches)
        position = self.proprio_encoder(proprio)
        if actions is None:
            # The goal is scored using only its objects and proprioception.
            return objects, position
        act = self.action_encoder(actions)
        background = self.background_mask_predictor(patches)
        delta = background - torch.cat([background[:, :1], background[:, :-1]], 1)
        adjusted = (self.background_adjustment(objects, background, position, act)
                    if self.background_adjustment is not None else background)
        context = torch.stack((adjusted, delta, position, act), dim=2)
        return torch.cat((objects, context), dim=2), objects[:, -1].clone()

    def predict(self, history):
        prefix = self.background_adjustment.prefix_tokens() if self.background_adjustment is not None else None
        raw = self.predictor(history, prefix)
        # C-JEPA receives objects, proprioception and actions only.
        reference = self.baseline_predictor(torch.cat((history[:, :, :4], history[:, :, 6:]), 2))
        return self.velocity_fusion(raw, history, reference)

    def match(self, objects, reference):
        """Exact minimum-cost assignment over the 24 permutations of four slots."""
        pairwise = (objects.unsqueeze(-2) - reference.unsqueeze(-3)).square().sum(dim=-1)
        rows = torch.arange(4, device=objects.device).unsqueeze(0)
        costs = pairwise[..., rows, self.assignments].sum(-1)
        columns = self.assignments[costs.argmin(-1)]
        return columns, pairwise

    @staticmethod
    def same_step(cache, info):
        return cache is not None and all(
            torch.equal(cache[key], info[key][:, 0]) for key in ("id", "step_idx")
        )

    def rollout(self, info, actions):
        """Roll candidate action blocks forward, retaining the observed background."""
        b, n, horizon, _ = actions.shape
        obs = info["pixels"].size(2)
        first = actions[:, :, :1]
        if obs > 1:
            first = torch.cat((info["action_history"], first), 2)
        cache = getattr(self, "_init_cached_info", None)
        if not self.same_step(cache, info):
            # As in the original evaluator, compute one shared observation embedding
            # on the first candidate. Inject every candidate's actions below.
            embed, last = self.encode(
                info["pixels"][:, 0], info["proprio"][:, 0], first[:, 0]
            )
            self._init_cached_info = cache = dict(
                id=info["id"][:, 0].clone(), step_idx=info["step_idx"][:, 0].clone(),
                embed=embed, prev_slot=last,
            )
        shared = cache["embed"].unsqueeze(1).expand(-1, n, -1, -1, -1)
        act = self.action_encoder(first.flatten(0, 1)).unflatten(0, (b, n))
        x = torch.cat((shared[:, :, :, :-1], act.unsqueeze(3)), dim=3).flatten(0, 1)
        future = actions[:, :, 1:].flatten(0, 1)
        for i in range(horizon):
            pred = self.predict(x[:, -self.history_size:])
            columns, _ = self.match(pred[:, 0, :4], x[:, -1, :4])
            order = columns.argsort(-1)[:, None, :, None].expand(-1, 1, 4, 128)
            pred[:, :, :4] = torch.gather(pred[:, :, :4], 2, order)
            pred[:, :, 4] = x[:, -1:, 4]
            pred[:, :, 5] = 0.0
            if i + 1 < horizon:
                pred[:, :, 7] = self.action_encoder(future[:, i:i+1])
            x = torch.cat((x, pred), dim=1)
        return x.unflatten(0, (b, n)), cache["prev_slot"]

    @torch.no_grad()
    def get_cost(self, info_dict, action_candidates):
        """Score a batch of candidate trajectories shaped [B, N, horizon, action_dim]."""
        device = next(self.parameters()).device
        info = {k: v.to(device) for k, v in info_dict.items() if torch.is_tensor(v)}
        sequence, last = self.rollout(info, action_candidates.to(device))
        goal = getattr(self, "_goal_cached_info", None)
        if not self.same_step(goal, info):
            objects, proprio = self.encode(
                info["goal"][:, 0], info["goal_proprio"][:, 0], initial=last
            )
            self._goal_cached_info = goal = dict(
                id=info["id"][:, 0].clone(), step_idx=info["step_idx"][:, 0].clone(),
                objects=objects, proprio=proprio,
            )
        predicted = sequence[:, :, -1, :4]
        target = goal["objects"][:, None, -1].expand_as(predicted)
        columns, pairwise = self.match(predicted, target)
        matched = pairwise.gather(-1, columns.unsqueeze(-1)).squeeze(-1)
        object_cost = (matched / 128.0).mean(-1)
        position = sequence[:, :, -1:, 6]
        destination = goal["proprio"][:, None].expand_as(position)
        position_cost = F.mse_loss(position, destination, reduction="none").mean((2, 3))
        return object_cost + position_cost
