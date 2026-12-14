from dataclasses import dataclass
from typing import Literal


WeightingStrategy = Literal["gmm", "gaussian"]
PiStrategy = Literal["mutual", "cross_weight", "unweighted", "ema"]


@dataclass
class LANEConfig:
    """Configuration for Label-Aware Noise Elimination (LANE)."""

    num_classes: int

    # Label-aware margin parameters
    penalty_beta: float = 1.5
    proto_blend: float = 0.5
    proto_momentum: float = 0.9

    # Sample weighting parameters
    weighting: WeightingStrategy = "gaussian"
    warmup_epochs: int = 1
    gmm_min_separation: float = 0.8
    min_weight: float = 0.0

    # Auxiliary network (Pi) training strategy
    pi_strategy: PiStrategy = "mutual"
    pi_temperature: float = 1.5
    pi_label_smoothing: float = 0.05
    ema_decay: float = 0.98

    # Contrastive loss (L_LSCL) parameters
    use_lscl: bool = True
    contrastive_weight: float = 0.35
    contrastive_temp: float = 0.1
    counterfactual_weight: float = 2.0
    ce_on_orig_only: bool = True
