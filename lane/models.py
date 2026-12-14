"""Model wrappers for LANE: Transformer & MLP encoders and dual-network wrapper."""

import copy
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn


class MLPEncoder(nn.Module):
    """Lightweight MLP encoder + classifier for vector classification and unit tests."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 128,
        embed_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.projector = nn.Linear(hidden_dim, embed_dim)

    def forward(self, inputs: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
        x = inputs["x"] if isinstance(inputs, dict) else inputs
        h = self.encoder(x)
        return self.classifier(h), self.projector(h)


class TransformerEncoder(nn.Module):
    """HuggingFace Transformer backbone (BERT, DistilBERT, RoBERTa, DeBERTa-v3)
    with a classification head and contrastive projection head.
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        embed_dim: int = 256,
        dropout: float = 0.1,
        pooling: str = "mean",
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        from transformers import AutoModel

        self.model_name = model_name
        self.backbone = AutoModel.from_pretrained(model_name, dtype=torch.float32)
        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()

        hidden_size = self.backbone.config.hidden_size
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.pooling = pooling

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.projector = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, embed_dim),
        )

    def _pool(self, last_hidden: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if self.pooling == "cls" or attention_mask is None:
            return last_hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        model_inputs = {
            k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask", "token_type_ids")
        }
        outputs = self.backbone(**model_inputs)
        pooled = self._pool(outputs.last_hidden_state, inputs.get("attention_mask"))
        pooled = self.dropout(pooled)
        return self.classifier(pooled), self.projector(pooled)


class LANEDualNetwork(nn.Module):
    """Dual-network architecture holding the main classifier (theta) and auxiliary network (Pi)."""

    def __init__(
        self,
        theta: nn.Module,
        pi: Optional[nn.Module] = None,
        use_ema_pi: bool = False,
        ema_decay: float = 0.98,
    ):
        super().__init__()
        self.theta = theta
        self.use_ema_pi = use_ema_pi
        self.ema_decay = ema_decay

        if use_ema_pi:
            self.pi = copy.deepcopy(theta)
            for p in self.pi.parameters():
                p.requires_grad_(False)
        else:
            if pi is None:
                raise ValueError("Provide an auxiliary network `pi` when `use_ema_pi=False`.")
            self.pi = pi

    @property
    def embed_dim(self) -> int:
        return self.theta.embed_dim

    @property
    def num_classes(self) -> int:
        return self.theta.num_classes

    @torch.no_grad()
    def update_ema(self) -> None:
        if not self.use_ema_pi:
            return
        d = self.ema_decay
        for p_pi, p_th in zip(self.pi.parameters(), self.theta.parameters()):
            p_pi.data.mul_(d).add_(p_th.data, alpha=1.0 - d)

    def forward_theta(self, inputs: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.theta(inputs)

    def forward_pi(self, inputs: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_ema_pi:
            with torch.no_grad():
                return self.pi(inputs)
        return self.pi(inputs)

    @torch.no_grad()
    def predict(self, inputs: Any) -> torch.Tensor:
        logits, _ = self.theta(inputs)
        return logits
