"""Label-Aware Margins (LM), Average Label-Aware Margins (ALM), class prototypes,
and dynamic per-sample cleanliness weighting.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import LANEConfig
from .gmm import TwoComponentGMM1D


class ClassPrototypeBank:
    """Maintains L2-normalized EMA class centroids on the representation hypersphere."""

    def __init__(self, num_classes: int, embed_dim: int, momentum: float = 0.9, device: str = "cpu"):
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.momentum = momentum
        self.prototypes = torch.zeros(num_classes, embed_dim, device=device)
        self.initialized = torch.zeros(num_classes, dtype=torch.bool, device=device)

    @torch.no_grad()
    def init_from_embeddings(self, class_embeddings: torch.Tensor) -> None:
        """Initialize prototypes from pre-encoded semantic class descriptions."""
        assert class_embeddings.shape == (self.num_classes, self.embed_dim), (
            f"Expected {(self.num_classes, self.embed_dim)}, got {tuple(class_embeddings.shape)}"
        )
        self.prototypes.copy_(F.normalize(class_embeddings.detach().to(self.prototypes.device), dim=-1))
        self.initialized[:] = True

    @torch.no_grad()
    def update(self, embeddings: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> None:
        emb_norm = F.normalize(embeddings.detach(), dim=-1)
        w = weights.detach().to(emb_norm.dtype)

        w_sum = torch.zeros(self.num_classes, device=emb_norm.device, dtype=emb_norm.dtype)
        w_sum.index_add_(0, labels, w)

        emb_sum = torch.zeros(
            self.num_classes, self.embed_dim, device=emb_norm.device, dtype=emb_norm.dtype
        )
        emb_sum.index_add_(0, labels, emb_norm * w.unsqueeze(-1))

        active = w_sum > 1e-8
        if not active.any():
            return

        mean_c = F.normalize(emb_sum[active] / w_sum[active].unsqueeze(-1), dim=-1)
        prev = self.prototypes[active]
        updated = torch.where(
            self.initialized[active].unsqueeze(-1),
            F.normalize(self.momentum * prev + (1.0 - self.momentum) * mean_c, dim=-1),
            mean_c,
        )
        self.prototypes[active] = updated
        self.initialized[active] = True

    @torch.no_grad()
    def similarity(self, y: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        """Pairwise semantic similarity s(y, j) in [0, 1] via shifted cosine similarity."""
        both_init = self.initialized[y] & self.initialized[j]
        cos_sim = (self.prototypes[y] * self.prototypes[j]).sum(dim=-1).clamp(-1.0, 1.0)
        sim = 0.5 * (cos_sim + 1.0)
        return torch.where(both_init, sim, torch.full_like(sim, 0.5))


class LabelAwareMarginWeighter:
    """Computes Label-Aware Margins (LM), tracks running ALMs per training sample,
    and computes dynamic sample weights lambda_CE^t.
    """

    def __init__(
        self,
        num_samples: int,
        embed_dim: int,
        config: LANEConfig,
        device: str = "cpu",
    ):
        self.cfg = config
        self.device = torch.device(device)
        self.prototypes = ClassPrototypeBank(
            num_classes=config.num_classes,
            embed_dim=embed_dim,
            momentum=config.proto_momentum,
            device=device,
        )
        self.gmm = TwoComponentGMM1D()
        self.gmm_active = False

        self.alm_sum = torch.zeros(num_samples, device=self.device)
        self.alm_count = torch.zeros(num_samples, device=self.device)
        self._ema_neg_var: Optional[float] = None

    @staticmethod
    def standard_margin(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute M(x, y) = z_y(x) - max_{k != y} z_k(x) and j = argmax_{k != y} z_k(x)."""
        b_idx = torch.arange(logits.size(0), device=logits.device)
        z_y = logits[b_idx, labels]
        masked = logits.clone()
        masked[b_idx, labels] = float("-inf")
        max_other, j = masked.max(dim=-1)
        return z_y - max_other, j

    @torch.no_grad()
    def label_aware_margin(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        aux_probs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Label-Aware Margin by rescaling negative margins according to
        inter-class semantic similarity:
            s(x, y, j) = (1 - proto_blend) * (w_{x,y} / (w_{x,y} + w_{x,j}))
                         + proto_blend * s_proto(y, j)
            LM(x, y)   = (1 + beta * (1 - s)) * M(x, y)   if M(x, y) < 0 else M(x, y)
        """
        margin, j = self.standard_margin(logits.detach(), labels)
        neg = margin < 0
        if not neg.any():
            return margin, margin

        b_idx = torch.arange(logits.size(0), device=logits.device)
        w = aux_probs.detach()
        w_y = w[b_idx, labels]
        w_j = w[b_idx, j]
        inst_sim = w_y / (w_y + w_j + 1e-8)
        proto_sim = self.prototypes.similarity(labels, j)
        sim = (1.0 - self.cfg.proto_blend) * inst_sim + self.cfg.proto_blend * proto_sim

        scale = 1.0 + self.cfg.penalty_beta * (1.0 - sim)
        lm = torch.where(neg, scale * margin, margin)
        return lm, margin

    @torch.no_grad()
    def step(
        self,
        sample_indices: torch.Tensor,
        logits: torch.Tensor,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        aux_probs: torch.Tensor,
        epoch: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Update running ALM, update class prototypes, and return sample weights lambda_CE^t."""
        lm, margin = self.label_aware_margin(logits, labels, aux_probs)

        if epoch <= self.cfg.warmup_epochs:
            weights = torch.ones(logits.size(0), device=logits.device, dtype=logits.dtype)
            self.prototypes.update(embeddings, labels, weights)
            return weights, {"mean_margin": float(margin.mean().item()), "mean_weight": 1.0}

        idx = sample_indices.to(self.device)
        self.alm_sum[idx] += lm.to(self.device)
        self.alm_count[idx] += 1.0
        alm = (self.alm_sum[idx] / self.alm_count[idx].clamp(min=1.0)).to(logits.device)

        neg_mask = alm < 0
        if int(neg_mask.sum().item()) >= 2:
            b_var = float(alm[neg_mask].var(unbiased=False).item())
            self._ema_neg_var = b_var if self._ema_neg_var is None else 0.9 * self._ema_neg_var + 0.1 * b_var

        if self.cfg.weighting == "gmm":
            if self.gmm.params is not None and self.gmm_active:
                post = self.gmm.clean_posterior(alm)
                mu_c = self.gmm.params.mu_clean
                weights = torch.where(alm >= max(mu_c, 0.0), torch.ones_like(post), post)
            elif self.gmm.params is None and self._ema_neg_var is not None:
                denom = 2.0 * max(self._ema_neg_var, 0.25)
                gauss = torch.exp(-(alm ** 2) / denom)
                weights = torch.where(neg_mask, gauss, torch.ones_like(gauss))
            else:
                weights = torch.ones(logits.size(0), device=logits.device, dtype=logits.dtype)
        else:
            if self._ema_neg_var is not None:
                denom = 2.0 * max(self._ema_neg_var, 0.25)
                gauss = torch.exp(-(alm ** 2) / denom)
                weights = torch.where(neg_mask, gauss, torch.ones_like(gauss))
            else:
                weights = torch.ones(logits.size(0), device=logits.device, dtype=logits.dtype)

        if self.cfg.min_weight > 0.0:
            weights = weights.clamp(min=self.cfg.min_weight)

        self.prototypes.update(embeddings, labels, weights)
        return weights, {
            "mean_margin": float(margin.mean().item()),
            "mean_alm": float(alm.mean().item()),
            "mean_weight": float(weights.mean().item()),
        }

    @torch.no_grad()
    def end_epoch(self) -> None:
        """Fit the two-component GMM over all observed training ALMs at the end of an epoch."""
        if self.cfg.weighting != "gmm":
            return
        seen = self.alm_count > 0
        if int(seen.sum().item()) < 10:
            return
        all_alms = self.get_all_alms()[seen]
        params = self.gmm.fit(all_alms)
        if params is not None:
            self.gmm_active = (params.mu_noisy < 0.0) and (params.separation >= self.cfg.gmm_min_separation)
        else:
            self.gmm_active = False

    def get_all_alms(self) -> torch.Tensor:
        return self.alm_sum / self.alm_count.clamp(min=1.0)
