"""Noisy Top-K router for sparse expert selection."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from agent_moe.core.types import RouteDecision, RouterConfig


class NoisyTopKRouter(nn.Module):
    """Sparse router that selects the top-K experts for a state embedding."""

    def __init__(self, expert_names: list[str], config: RouterConfig) -> None:
        super().__init__()
        if not expert_names:
            raise ValueError("No experts were provided to the router.")
        self.expert_names = expert_names
        self.config = config
        num_experts = len(expert_names)
        self.expert_embeddings = nn.Parameter(
            torch.randn(num_experts, config.embedding_dim) / math.sqrt(config.embedding_dim)
        )
        self.noise_scale_unconstrained = nn.Parameter(
            torch.tensor(self._inverse_softplus(config.noise_std_init), dtype=torch.float32)
        )

    def forward(self, h_x: Tensor) -> RouteDecision:
        """Route a single state embedding to the Top-K experts."""

        logits, probs = self.forward_batch(h_x.unsqueeze(0))
        logits_row = logits.squeeze(0)
        probs_row = probs.squeeze(0)
        top_k = min(self.config.top_k, len(self.expert_names))
        topk_probs, topk_indices = torch.topk(probs_row, k=top_k, dim=-1)
        aux_loss = self.compute_aux_loss(probs).item()
        return RouteDecision(
            topk_indices=topk_indices.detach().cpu().tolist(),
            topk_probs=topk_probs.detach().cpu().tolist(),
            logits_full=logits_row.detach().cpu().tolist(),
            probs_full=probs_row.detach().cpu().tolist(),
            topk_expert_names=[self.expert_names[index] for index in topk_indices.detach().cpu().tolist()],
            aux_loss=aux_loss,
            noise_scale=float(self.noise_scale().item()),
            metadata={"top_k": top_k},
        )

    def forward_batch(self, h_x: Tensor) -> tuple[Tensor, Tensor]:
        """Return logits and probabilities for a batch of embeddings."""

        if h_x.dim() == 1:
            h_x = h_x.unsqueeze(0)
        if h_x.dim() != 2:
            raise ValueError(f"Expected a rank-2 tensor, received shape {tuple(h_x.shape)}.")

        logits = torch.matmul(h_x, self.expert_embeddings.t()) / max(self.config.temperature, 1e-6)
        if self.training:
            logits = logits + torch.randn_like(logits) * self.noise_scale()
        probs = F.softmax(logits, dim=-1)
        return logits, probs

    def compute_aux_loss(self, probs: Tensor) -> Tensor:
        """Compute a simple load-balancing and entropy regularizer."""

        if probs.dim() == 1:
            probs = probs.unsqueeze(0)
        mean_probs = probs.mean(dim=0)
        uniform = torch.full_like(mean_probs, 1.0 / mean_probs.numel())
        load_balance = torch.mean((mean_probs - uniform) ** 2)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()
        return (self.config.load_balance_alpha * load_balance) - (self.config.entropy_alpha * entropy)

    def noise_scale(self) -> Tensor:
        """Return the positive noise scale used during training."""

        return F.softplus(self.noise_scale_unconstrained)

    def expert_index(self, expert_name: str) -> int:
        """Return the integer index for a configured expert."""

        return self.expert_names.index(expert_name)

    def _inverse_softplus(self, value: float) -> float:
        if value <= 0:
            return -10.0
        return math.log(math.exp(value) - 1.0)
