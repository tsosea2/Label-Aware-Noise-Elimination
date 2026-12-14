"""Label-Aware Supervised Contrastive Loss (L_LSCL) and combined LANE objective."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LANEConfig


class LabelAwareSupConLoss(nn.Module):
    """Noise-aware, label-aware supervised contrastive loss over L2-normalized embeddings.

    - Self-augmentation views sharing `orig_indices` receive unit positive weight.
    - Cross-instance same-label pairs are weighted by `lambda_i * lambda_p`.
    - Negative pairs are modulated by auxiliary class probabilities `1 + w_{x_i, y_k}`.
    - Optional counterfactual hard-negative embeddings are appended to each anchor's denominator.
    """

    def __init__(self, temperature: float = 0.1, counterfactual_weight: float = 2.0):
        super().__init__()
        self.temperature = temperature
        self.counterfactual_weight = counterfactual_weight

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        aux_probs: torch.Tensor,
        sample_weights: torch.Tensor,
        orig_indices: Optional[torch.Tensor] = None,
        cf_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = embeddings.device
        batch_size = embeddings.size(0)
        if batch_size <= 1:
            return embeddings.new_tensor(0.0)

        eye = torch.eye(batch_size, dtype=torch.bool, device=device)
        same_label = labels.unsqueeze(0) == labels.unsqueeze(1)
        if orig_indices is not None:
            self_aug = (orig_indices.unsqueeze(0) == orig_indices.unsqueeze(1)) & (~eye)
        else:
            self_aug = torch.zeros_like(eye)

        pos_mask = (same_label & (~eye)) | self_aug
        neg_mask = (~pos_mask) & (~eye)
        if not pos_mask.any():
            return embeddings.new_tensor(0.0)

        z = F.normalize(embeddings, dim=-1)
        sim = (z @ z.t()) / self.temperature

        w_pair = aux_probs.detach()[:, labels].clamp(min=1e-6)
        w_mod = torch.where(neg_mask, 1.0 + w_pair, torch.ones_like(w_pair))
        logits = sim + torch.log(w_mod)

        denom_terms = logits.masked_fill(eye, float("-inf"))
        if cf_embeddings is not None:
            z_cf = F.normalize(cf_embeddings, dim=-1)
            if z_cf.size(0) < batch_size and batch_size % z_cf.size(0) == 0:
                z_cf = z_cf.repeat(batch_size // z_cf.size(0), 1)
            cf_bias = torch.log(torch.tensor(max(self.counterfactual_weight, 1e-6), device=device, dtype=z.dtype))
            cf_sim = ((z * z_cf).sum(dim=-1, keepdim=True) / self.temperature) + cf_bias
            denom_terms = torch.cat([denom_terms, cf_sim], dim=1)

        log_prob = logits - torch.logsumexp(denom_terms, dim=1, keepdim=True)

        lam = sample_weights.detach().clamp(0.0, 1.0)
        cross_w = lam.unsqueeze(1) * lam.unsqueeze(0)
        pos_w = torch.where(self_aug, torch.ones_like(cross_w), cross_w) * pos_mask.to(logits.dtype)

        pos_w_sum = pos_w.sum(dim=1)
        valid = pos_w_sum > 1e-8
        if not valid.any():
            return embeddings.new_tensor(0.0)

        anchor_loss = -(pos_w[valid] * log_prob[valid]).sum(dim=1) / pos_w_sum[valid]
        return anchor_loss.mean()


class LANEObjective(nn.Module):
    """Combined LANE loss: L = L_wCE(theta) + L_CE(Pi) + alpha * L_LSCL."""

    def __init__(self, config: LANEConfig):
        super().__init__()
        self.cfg = config
        self.lscl = LabelAwareSupConLoss(
            temperature=config.contrastive_temp,
            counterfactual_weight=config.counterfactual_weight,
        )

    def forward(
        self,
        theta_logits: torch.Tensor,
        theta_embeddings: torch.Tensor,
        pi_logits_orig: Optional[torch.Tensor],
        aux_probs: torch.Tensor,
        labels: torch.Tensor,
        theta_weights: torch.Tensor,
        pi_weights_orig: Optional[torch.Tensor] = None,
        orig_indices: Optional[torch.Tensor] = None,
        orig_batch_size: Optional[int] = None,
        cf_embeddings: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        lam_theta = theta_weights.detach()
        ce_slice = (
            slice(0, orig_batch_size)
            if (self.cfg.ce_on_orig_only and orig_batch_size is not None)
            else slice(None)
        )

        ce_theta = F.cross_entropy(theta_logits[ce_slice], labels[ce_slice], reduction="none")
        loss_wce = (lam_theta[ce_slice] * ce_theta).mean()

        loss_pi = theta_logits.new_tensor(0.0)
        if pi_logits_orig is not None and self.cfg.pi_strategy != "ema":
            orig_labels = labels[:orig_batch_size] if orig_batch_size is not None else labels
            ce_pi = F.cross_entropy(
                pi_logits_orig,
                orig_labels,
                reduction="none",
                label_smoothing=self.cfg.pi_label_smoothing,
            )
            if self.cfg.pi_strategy == "unweighted" or pi_weights_orig is None:
                loss_pi = ce_pi.mean()
            else:
                loss_pi = (pi_weights_orig.detach() * ce_pi).mean()

        loss_con = theta_logits.new_tensor(0.0)
        if self.cfg.use_lscl:
            loss_con = self.lscl(
                embeddings=theta_embeddings,
                labels=labels,
                aux_probs=aux_probs,
                sample_weights=lam_theta,
                orig_indices=orig_indices,
                cf_embeddings=cf_embeddings,
            )

        total = loss_wce + loss_pi + self.cfg.contrastive_weight * loss_con
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_wce": float(loss_wce.detach().item()),
            "loss_pi": float(loss_pi.detach().item()),
            "loss_con": float(loss_con.detach().item()),
        }
