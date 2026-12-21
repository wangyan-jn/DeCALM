"""DeCALM background adjustment, masked-slot transition and dual-path fusion."""

import math

import torch
from torch import nn


class BackgroundPool(nn.Module):
    """Pool patches outside the foreground according to the learned mask head."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, patches):
        weights = 1.0 - self.net(patches).squeeze(-1).sigmoid()
        total = weights.sum(-1, keepdim=True)
        if (total < 1e-6).any():
            raise ValueError("The foreground covers the entire image.")
        return (patches * weights.unsqueeze(-1)).sum(-2) / total


class BackgroundAdjustment(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.register_buffer("dictionary", torch.empty(count, 128))
        self.register_buffer("prior", torch.empty(count))
        self.gamma = nn.Parameter(torch.empty(()))
        self.prefix_type = nn.Parameter(torch.empty(1, 128))
        self.fuse = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.LayerNorm(128))
        self.query = nn.Linear(128, 128, bias=False)
        self.key = nn.Linear(128, 128, bias=False)
        self.background = nn.Linear(128, 128, bias=False)
        self.confounder = nn.Linear(128, 128, bias=False)
        self.norm = nn.LayerNorm(128)
        # Kept for strict checkpoint compatibility. These branch parameters
        # do not contribute to inference in the background-token configuration.
        self.gamma_feature = nn.Parameter(torch.empty(128))
        self.sidecar_object = nn.Linear(128, 128, bias=False)
        self.sidecar_context = nn.Linear(128, 128, bias=False)
        self.sidecar_norm = nn.LayerNorm(128)

    def prefix_tokens(self):
        log_prior = self.prior.clamp_min(1e-12).log().unsqueeze(-1)
        return self.key(self.dictionary) + self.prefix_type + log_prior

    def forward(self, objects, background, proprio, action):
        inputs = torch.cat([objects.mean(-2), background, proprio, action], -1)
        query = self.query(self.fuse(inputs))
        keys = self.key(self.dictionary)
        scores = torch.einsum("...d,kd->...k", query, keys) / math.sqrt(128)
        weights = torch.softmax(scores, -1) * self.prior
        context = torch.einsum("...k,kd->...d", weights, self.dictionary)
        return self.norm(self.background(background) + self.gamma * self.confounder(context))


class MaskedSlotPredictor(nn.Module):
    """Predict one future frame from up to three history frames."""

    def __init__(self):
        super().__init__()
        self.mask_token = nn.Parameter(torch.empty(1, 1, 128))
        self.time_pos_embed = nn.Parameter(torch.empty(1, 4, 1, 128))
        self.id_projector = nn.Linear(128, 128)
        self.transformer = nn.Module()
        self.transformer.norm = nn.LayerNorm(128)
        self.transformer.layers = nn.ModuleList(
            nn.ModuleList([
                nn.MultiheadAttention(128, 16, dropout=0.1, batch_first=True),
                nn.Sequential(
                    nn.LayerNorm(128), nn.Linear(128, 2048), nn.GELU(),
                    nn.Dropout(0.1), nn.Linear(2048, 128), nn.Dropout(0.1),
                ),
            ]) for _ in range(6)
        )
        self.to_out = nn.Linear(128, 128)

    def forward(self, history, prefix=None):
        batch, steps, slots, dim = history.shape
        pos = self.time_pos_embed[:, -(steps + 1):]
        queries = self.id_projector(history[:, 0]).unsqueeze(1)
        future = self.mask_token.expand(batch, 1, slots, dim) + pos[:, -1:] + queries
        x = torch.cat([history + pos[:, :-1], future], 1).flatten(1, 2)
        if prefix is not None:
            x = torch.cat((prefix.unsqueeze(0).expand(batch, -1, -1), x), 1)
        for attention, mlp in self.transformer.layers:
            x = x + attention(x, x, x)[0]
            x = x + mlp(x)
        x = self.transformer.norm(x)
        if prefix is not None:
            x = x[:, prefix.size(0):]
        return self.to_out(x.unflatten(1, (steps + 1, slots)))[:, -1:]


class MultiLevelAlignment(nn.Module):
    """Fuse absolute and incremental predictions with the frozen reference."""

    def __init__(self):
        super().__init__()
        self.head_abs = nn.Linear(128, 128)
        self.head_delta = nn.Linear(128, 128)
        self.head_gate = nn.Linear(128, 1)
        self.head_output_trust = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 64), nn.GELU(), nn.Linear(64, 1)
        )
        self.register_buffer("state_indices", torch.tensor([0, 1, 2, 3, 6]), persistent=False)

    def forward(self, raw, history, baseline):
        # Align only object and proprioceptive states.
        state = raw.index_select(2, self.state_indices)
        anchor = history[:, -1:].index_select(2, self.state_indices)
        absolute = self.head_abs(state)
        increment = state - anchor + self.head_delta(state)
        gate = self.head_gate(state).mean(2, keepdim=True).sigmoid()
        proposal = gate * absolute + (1.0 - gate) * (anchor + increment)

        ref = baseline[:, :, :5].contiguous()
        diff = proposal - ref
        context = torch.cat((ref.mean(2), proposal.mean(2), diff.abs().mean(2)), -1)
        trust = self.head_output_trust(context).sigmoid().unsqueeze(-1)
        aligned = ref + trust * diff
        return raw.clone().index_copy_(2, self.state_indices, aligned.to(raw.dtype))
