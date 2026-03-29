from __future__ import annotations

import numpy as np
import torch

from .model import ConditionalVAE


@torch.no_grad()
def latent_diagnostics(
    model: ConditionalVAE,
    X: np.ndarray,
    C: np.ndarray,
    *,
    device: str,
    batch_size: int = 1024,
    active_unit_thresh: float = 0.01,
) -> dict:
    model.eval()
    model.to(device)

    all_mu: list[np.ndarray] = []
    all_logvar: list[np.ndarray] = []
    all_kls: list[np.ndarray] = []

    n = X.shape[0]
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xb = torch.from_numpy(X[start:end]).float().to(device)
        cb = torch.from_numpy(C[start:end]).float().to(device)
        mu, logvar = model.encode(xb, cb)
        kls = 0.5 * torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=1)

        all_mu.append(mu.cpu().numpy())
        all_logvar.append(logvar.cpu().numpy())
        all_kls.append(kls.cpu().numpy())

    mu = np.concatenate(all_mu, axis=0)
    logvar = np.concatenate(all_logvar, axis=0)
    kls = np.concatenate(all_kls, axis=0)

    kl_dim = 0.5 * (np.exp(logvar) + mu**2 - 1.0 - logvar)
    kl_dim_mean = kl_dim.mean(axis=0)
    n_active = int((kl_dim_mean > active_unit_thresh).sum())

    return {
        "kl_sample_mean": float(kls.mean()),
        "kl_sample_median": float(np.median(kls)),
        "kl_dim_mean": kl_dim_mean,
        "n_active": n_active,
        "z_dim": int(mu.shape[1]),
    }
