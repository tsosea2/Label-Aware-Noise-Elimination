"""PyTorch training and evaluation loop for LANE."""

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from .config import LANEConfig
from .losses import LANEObjective
from .margins import LabelAwareMarginWeighter
from .models import LANEDualNetwork


def _concat_views(
    orig: Dict[str, torch.Tensor], aug_ids: torch.Tensor, aug_mask: torch.Tensor
) -> Dict[str, torch.Tensor]:
    v_count = aug_ids.size(1)
    all_ids = [orig["input_ids"]] + [aug_ids[:, v, :] for v in range(v_count)]
    all_masks = [orig["attention_mask"]] + [aug_mask[:, v, :] for v in range(v_count)]
    return {"input_ids": torch.cat(all_ids, dim=0), "attention_mask": torch.cat(all_masks, dim=0)}


class LANETrainer:
    """Trains a dual-network LANE model (theta and Pi) with Label-Aware Margins
    and Label-Aware Supervised Contrastive Learning.
    """

    def __init__(
        self,
        model: LANEDualNetwork,
        config: LANEConfig,
        num_train_samples: int,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        max_grad_norm: float = 1.0,
        use_amp: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.model = model.to(self.device)
        self.cfg = config
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.max_grad_norm = max_grad_norm

        backbone_name = getattr(model.theta, "model_name", "").lower()
        self.use_amp = use_amp and (self.device.type == "cuda") and ("deberta" not in backbone_name)
        self.amp_dtype = torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        self.weighter_theta = LabelAwareMarginWeighter(
            num_samples=num_train_samples,
            embed_dim=model.embed_dim,
            config=config,
            device=str(self.device),
        )
        self.weighter_pi = (
            LabelAwareMarginWeighter(
                num_samples=num_train_samples,
                embed_dim=model.embed_dim,
                config=config,
                device=str(self.device),
            )
            if config.pi_strategy == "mutual"
            else None
        )
        self.objective = LANEObjective(config)

    @torch.no_grad()
    def init_class_priors(self, class_desc_encodings: Dict[str, torch.Tensor]) -> None:
        """Initialize class prototype banks from tokenized class descriptions."""
        self.model.eval()
        inputs = {k: v.to(self.device) for k, v in class_desc_encodings.items()}
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            _, emb_th = self.model.forward_theta(inputs)
            self.weighter_theta.prototypes.init_from_embeddings(emb_th.float())
            if self.weighter_pi is not None:
                _, emb_pi = self.model.forward_pi(inputs)
                self.weighter_pi.prototypes.init_from_embeddings(emb_pi.float())

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()
        running: Dict[str, List[float]] = {}

        for batch in dataloader:
            idx = batch["sample_idx"].to(self.device)
            labels = batch["labels"].to(self.device)
            orig_bs = labels.size(0)

            orig_inputs = {
                "input_ids": batch["input_ids"].to(self.device),
                "attention_mask": batch["attention_mask"].to(self.device),
            }

            if "aug_input_ids" in batch:
                aug_ids = batch["aug_input_ids"].to(self.device)
                aug_mask = batch["aug_attention_mask"].to(self.device)
                n_views = aug_ids.size(1)
                batch_inputs = _concat_views(orig_inputs, aug_ids, aug_mask)
                batch_labels = labels.repeat(1 + n_views)
                batch_orig_idx = idx.repeat(1 + n_views)
            else:
                n_views = 0
                batch_inputs = orig_inputs
                batch_labels = labels
                batch_orig_idx = idx

            has_cf = "cf_input_ids" in batch
            cf_inputs = (
                {
                    "input_ids": batch["cf_input_ids"].to(self.device),
                    "attention_mask": batch["cf_attention_mask"].to(self.device),
                }
                if has_cf
                else None
            )

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                theta_logits, theta_emb = self.model.forward_theta(batch_inputs)
                pi_logits_orig, pi_emb_orig = self.model.forward_pi(orig_inputs)
                cf_emb = self.model.forward_theta(cf_inputs)[1] if has_cf else None

                pi_probs_orig = F.softmax(pi_logits_orig.float() / self.cfg.pi_temperature, dim=-1)
                pi_probs_all = pi_probs_orig.repeat(1 + n_views, 1) if n_views > 0 else pi_probs_orig

                lam_theta, w_stats = self.weighter_theta.step(
                    sample_indices=idx,
                    logits=theta_logits[:orig_bs].float(),
                    embeddings=theta_emb[:orig_bs].float(),
                    labels=labels,
                    aux_probs=pi_probs_orig,
                    epoch=epoch,
                )

                if self.weighter_pi is not None:
                    theta_probs_orig = F.softmax(
                        theta_logits[:orig_bs].detach().float() / self.cfg.pi_temperature, dim=-1
                    )
                    lam_pi, _ = self.weighter_pi.step(
                        sample_indices=idx,
                        logits=pi_logits_orig.float(),
                        embeddings=pi_emb_orig.float(),
                        labels=labels,
                        aux_probs=theta_probs_orig,
                        epoch=epoch,
                    )
                    theta_ce_w_orig = lam_pi
                    pi_ce_w_orig = lam_theta
                else:
                    theta_ce_w_orig = lam_theta
                    pi_ce_w_orig = lam_theta

                total_theta_w = theta_ce_w_orig.repeat(1 + n_views) if n_views > 0 else theta_ce_w_orig

                loss, l_stats = self.objective(
                    theta_logits=theta_logits.float(),
                    theta_embeddings=theta_emb.float(),
                    pi_logits_orig=pi_logits_orig.float(),
                    aux_probs=pi_probs_all,
                    labels=batch_labels,
                    theta_weights=total_theta_w,
                    pi_weights_orig=pi_ce_w_orig,
                    orig_indices=batch_orig_idx,
                    orig_batch_size=orig_bs,
                    cf_embeddings=cf_emb.float() if cf_emb is not None else None,
                )

            loss.backward()
            if self.max_grad_norm > 0:
                params = [p for p in self.model.parameters() if p.requires_grad]
                nn.utils.clip_grad_norm_(params, self.max_grad_norm)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.model.update_ema()

            for k, v in {**l_stats, **w_stats}.items():
                running.setdefault(k, []).append(v)

        self.weighter_theta.end_epoch()
        if self.weighter_pi is not None:
            self.weighter_pi.end_epoch()
        return {k: float(np.mean(v)) for k, v in running.items()}

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        all_preds: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        for batch in dataloader:
            inputs = {
                "input_ids": batch["input_ids"].to(self.device),
                "attention_mask": batch["attention_mask"].to(self.device),
            }
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                logits = self.model.predict(inputs)
            all_preds.append(logits.argmax(dim=-1).cpu().numpy())
            all_labels.append(batch["labels"].cpu().numpy())

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_labels)
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }

    @torch.no_grad()
    def noise_detection_auroc(self, is_clean: np.ndarray) -> float:
        if len(np.unique(is_clean)) < 2:
            return float("nan")
        alms = self.weighter_theta.get_all_alms().detach().cpu().numpy()
        return float(roc_auc_score(is_clean.astype(int), alms))
