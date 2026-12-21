"""Frozen DINOv2 and VideoSAUR object features. See LICENSE.videosaur."""

import torch
from torch import nn
from transformers import Dinov2Config, Dinov2Model


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        config = Dinov2Config(
            hidden_size=384, num_attention_heads=6, num_hidden_layers=12,
            image_size=518, patch_size=14, attn_implementation="sdpa",
        )
        self.backbone = Dinov2Model(config)
        self.output_transform = nn.Module()
        self.output_transform.layers = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 768), nn.ReLU(True), nn.Linear(768, 128)
        )

    def forward(self, pixels):
        encoded = self.backbone(pixels.float().flatten(0, 1))
        patches = encoded.last_hidden_state[:, 1:, :].clone()
        return self.output_transform.layers(patches).unflatten(0, pixels.shape[:2])


class RandomSlots(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Parameter(torch.empty(1, 1, 128))
        self.log_std = nn.Parameter(torch.empty(1, 1, 128))

    def forward(self, batch_size):
        noise = torch.randn(batch_size, 4, 128, device=self.mean.device)
        return self.mean + noise * self.log_std.exp()


class SlotAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_k = nn.Linear(128, 128, bias=False)
        self.to_v = nn.Linear(128, 128, bias=False)
        self.to_q = nn.Linear(128, 128, bias=False)
        self.gru = nn.GRUCell(128, 128)
        self.norm_features = nn.LayerNorm(128)
        self.norm_slots = nn.LayerNorm(128)

    def forward(self, state, patches, iterations):
        patches = self.norm_features(patches)
        k, v = self.to_k(patches), self.to_v(patches)
        for _ in range(iterations):
            slots = self.norm_slots(state)
            q = self.to_q(slots)
            logits = torch.einsum("bsd,bfd->bsf", q, k) * (128 ** -0.5)
            weights = logits.softmax(dim=1) + 1e-8
            weights = weights / weights.sum(-1, keepdim=True)
            update = torch.einsum("bsf,bfd->bsd", weights, v)
            state = self.gru(update.flatten(0, 1), slots.flatten(0, 1))
            state = state.unflatten(0, slots.shape[:2])
        return state


class SlotTransition(nn.Module):
    """One VideoSAUR encoder block carrying slots to the next observation."""

    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.qkv = nn.Linear(128, 384)
        self.self_attn.out_proj = nn.Linear(128, 128)
        self.linear1 = nn.Linear(128, 512)
        self.linear2 = nn.Linear(512, 128)
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(128)

    def forward(self, x):
        b, n, _ = x.shape
        qkv = self.self_attn.qkv(self.norm1(x)).chunk(3, dim=-1)
        q, k, v = (
            part.view(b, n, 4, 32).transpose(1, 2).reshape(b * 4, n, 32)
            for part in qkv
        )
        # Keep the division by the stored inverse scale used by the pretrained encoder.
        attn = torch.bmm(q / (32 ** -0.5), k.transpose(1, 2)).softmax(-1)
        update = (attn @ v).view(b, 4, n, 32).transpose(1, 2).reshape(b, n, 128)
        x = x + self.self_attn.out_proj(update)
        return x + self.linear2(self.linear1(self.norm2(x)).relu())


class SlotSequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.corrector = SlotAttention()
        self.predictor = nn.Module()
        self.predictor.blocks = nn.ModuleList([SlotTransition()])

    def forward(self, initial, features):
        frames = []
        state = initial
        for t, frame in enumerate(features.unbind(dim=1)):
            state = self.corrector(state, frame, iterations=3 if t == 0 else 2)
            frames.append(state)
            if t + 1 < features.shape[1]:
                state = self.predictor.blocks[0](state)
        return torch.stack(frames, dim=1)
