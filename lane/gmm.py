"""Pure-PyTorch 1D two-component Gaussian Mixture Model fitted via EM."""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class GMM1DParams:
    pi_clean: float
    mu_noisy: float
    var_noisy: float
    mu_clean: float
    var_clean: float

    @property
    def separation(self) -> float:
        """Standardized separation between the clean and noisy components."""
        return (self.mu_clean - self.mu_noisy) / ((self.var_clean + self.var_noisy) ** 0.5 + 1e-6)


class TwoComponentGMM1D:
    """Fits a 1D two-component Gaussian Mixture Model to Average Label-Aware Margins (ALMs).

    The lower-mean component models noisy/mislabeled samples and the higher-mean component
    models clean samples. Posterior probabilities P(clean | ALM) serve as soft sample weights.
    """

    def __init__(self, max_iters: int = 30, tol: float = 1e-4, min_var: float = 1e-3):
        self.max_iters = max_iters
        self.tol = tol
        self.min_var = min_var
        self.params: Optional[GMM1DParams] = None

    @staticmethod
    def _log_gaussian(x: torch.Tensor, mu: float, var: float, weight: float) -> torch.Tensor:
        w = max(weight, 1e-6)
        v = max(var, 1e-5)
        log_w = torch.log(torch.tensor(w, device=x.device, dtype=x.dtype))
        log_v = torch.log(torch.tensor(v, device=x.device, dtype=x.dtype))
        return log_w - 0.5 * log_v - 0.5 * ((x - mu) ** 2) / v

    @torch.no_grad()
    def fit(self, values: torch.Tensor) -> Optional[GMM1DParams]:
        x = values.detach().float().reshape(-1)
        if x.numel() < 10:
            self.params = None
            return None

        overall_var = float(x.var(unbiased=False).item())
        q_low = float(torch.quantile(x, 0.20).item())
        q_high = float(torch.quantile(x, 0.80).item())
        if overall_var < 1e-6 or abs(q_high - q_low) < 1e-5:
            self.params = None
            return None

        mu_n, mu_c = q_low, q_high
        var_n = var_c = max(0.5 * overall_var, self.min_var)
        pi_c = 0.7

        for _ in range(self.max_iters):
            log_n = self._log_gaussian(x, mu_n, var_n, 1.0 - pi_c)
            log_c = self._log_gaussian(x, mu_c, var_c, pi_c)
            gamma_c = torch.sigmoid(log_c - log_n)
            gamma_n = 1.0 - gamma_c

            n_c = gamma_c.sum().clamp(min=1e-4)
            n_n = gamma_n.sum().clamp(min=1e-4)

            new_pi_c = float((n_c / x.numel()).clamp(0.05, 0.98).item())
            new_mu_c = float(((gamma_c * x).sum() / n_c).item())
            new_mu_n = float(((gamma_n * x).sum() / n_n).item())
            new_var_c = float((((gamma_c * (x - new_mu_c) ** 2).sum() / n_c).clamp(min=self.min_var)).item())
            new_var_n = float((((gamma_n * (x - new_mu_n) ** 2).sum() / n_n).clamp(min=self.min_var)).item())

            if new_mu_n > new_mu_c:
                new_mu_n, new_mu_c = new_mu_c, new_mu_n
                new_var_n, new_var_c = new_var_c, new_var_n
                new_pi_c = 1.0 - new_pi_c

            delta = abs(new_mu_c - mu_c) + abs(new_mu_n - mu_n)
            pi_c, mu_n, var_n, mu_c, var_c = new_pi_c, new_mu_n, new_var_n, new_mu_c, new_var_c
            if delta < self.tol:
                break

        self.params = GMM1DParams(
            pi_clean=pi_c,
            mu_noisy=mu_n,
            var_noisy=var_n,
            mu_clean=mu_c,
            var_clean=var_c,
        )
        return self.params

    @torch.no_grad()
    def clean_posterior(self, values: torch.Tensor) -> torch.Tensor:
        if self.params is None:
            return torch.ones_like(values)
        x = values.float()
        p = self.params
        log_n = self._log_gaussian(x, p.mu_noisy, p.var_noisy, 1.0 - p.pi_clean)
        log_c = self._log_gaussian(x, p.mu_clean, p.var_clean, p.pi_clean)
        return torch.sigmoid(log_c - log_n).to(values.dtype)
