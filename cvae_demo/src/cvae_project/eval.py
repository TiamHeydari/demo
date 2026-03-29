from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from .model import ConditionalVAE


def _compute_latent_stats(
    model: ConditionalVAE,
    X: np.ndarray,
    C: np.ndarray,
    *,
    device: str,
    batch_size: int,
    active_unit_thresh: float,
) -> dict[str, Any]:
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
        "kls": kls,
        "mu": mu,
        "logvar": logvar,
        "kl_dim_mean": kl_dim_mean,
        "n_active": n_active,
        "z_dim": int(mu.shape[1]),
        "active_unit_thresh": float(active_unit_thresh),
    }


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
    stats = _compute_latent_stats(
        model,
        X,
        C,
        device=device,
        batch_size=batch_size,
        active_unit_thresh=active_unit_thresh,
    )
    kls = stats["kls"]
    kl_dim_mean = stats["kl_dim_mean"]
    n_active = stats["n_active"]
    z_dim = stats["z_dim"]

    return {
        "kl_sample_mean": float(kls.mean()),
        "kl_sample_median": float(np.median(kls)),
        "kl_dim_mean": kl_dim_mean,
        "n_active": n_active,
        "z_dim": z_dim,
    }


@torch.no_grad()
def latent_diagnostics_with_plots(
    model: ConditionalVAE,
    X: np.ndarray,
    C: np.ndarray,
    *,
    device: str,
    batch_size: int = 1024,
    active_unit_thresh: float = 0.01,
    n_hist_bins: int = 50,
) -> dict:
    """Run latent diagnostics and render original-style collapse plots."""
    stats = _compute_latent_stats(
        model,
        X,
        C,
        device=device,
        batch_size=batch_size,
        active_unit_thresh=active_unit_thresh,
    )

    kls = stats["kls"]
    mu = stats["mu"]
    logvar = stats["logvar"]
    kl_dim_mean = stats["kl_dim_mean"]
    n_active = stats["n_active"]
    z_dim = stats["z_dim"]

    mu_mean = mu.mean(axis=0)
    mu_std = mu.std(axis=0)
    z_post_std = np.sqrt(np.exp(logvar)).mean(axis=0)

    print("---- Latent collapse diagnostics ----")
    print(f"N cells evaluated: {X.shape[0]}")
    print(f"z_dim: {z_dim}")
    print(
        "KL per sample: "
        f"mean={kls.mean():.4f}, "
        f"median={np.median(kls):.4f}, "
        f"p10={np.percentile(kls, 10):.4f}, "
        f"p90={np.percentile(kls, 90):.4f}"
    )
    print(f"KL per dim: mean={kl_dim_mean.mean():.4f} (threshold={active_unit_thresh})")
    print(f"Active latent dims: {n_active}/{z_dim}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

    axes[0].hist(kls, bins=n_hist_bins, alpha=0.9)
    axes[0].set_title("KL per sample histogram")
    axes[0].set_xlabel("KL (nats)")
    axes[0].set_ylabel("count")

    axes[1].bar(np.arange(len(kl_dim_mean)), kl_dim_mean)
    axes[1].axhline(active_unit_thresh, linestyle="--")
    axes[1].set_title("Mean KL per latent dim")
    axes[1].set_xlabel("latent dim")
    axes[1].set_ylabel("KL (nats)")

    axes[2].plot(mu_mean, label="mu mean")
    axes[2].plot(mu_std, label="mu std")
    axes[2].plot(z_post_std, label="posterior std (avg)")
    axes[2].set_title("Posterior stats per dim")
    axes[2].set_xlabel("latent dim")
    axes[2].legend(frameon=False)

    plt.show()

    return {
        "kl_sample_mean": float(kls.mean()),
        "kl_sample_median": float(np.median(kls)),
        "kl_dim_mean": kl_dim_mean,
        "n_active": n_active,
        "z_dim": z_dim,
        "kls": kls,
        "mu_mean": mu_mean,
        "mu_std": mu_std,
        "z_post_std": z_post_std,
    }


def plot_training_history(history: list[dict]) -> None:
    """Plot train/val loss and beta schedule from training history."""
    epochs = [r["epoch"] for r in history]
    train_loss = [r["train_loss"] for r in history]
    val_loss = [r["val_loss"] for r in history]
    beta_curve = [r["beta"] for r in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, label="train")
    axes[0].plot(epochs, val_loss, label="val")
    axes[0].set_title("Loss curves")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()

    axes[1].plot(epochs, beta_curve)
    axes[1].set_title("Beta schedule")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("beta")

    plt.tight_layout()
    plt.show()
