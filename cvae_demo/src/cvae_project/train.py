from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import ConditionalVAE, kl_divergence


@dataclass(slots=True)
class TrainResult:
    best_val: float
    history: list[dict]


@torch.no_grad()
def evaluate(model: ConditionalVAE, loader: DataLoader, device: str, beta: float = 1.0) -> float:
    model.eval()
    total = 0.0
    n = 0
    for x, c in loader:
        x = x.to(device)
        c = c.to(device)
        xhat, mu, logvar = model(x, c)
        recon = F.mse_loss(xhat, x, reduction="none").sum(dim=1)
        kld = kl_divergence(mu, logvar)
        loss = (recon + beta * kld).mean()
        total += float(loss.item()) * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


def _beta_for_epoch(
    epoch: int,
    epochs: int,
    beta: float,
    beta_schedule: str,
    beta_start: float,
    beta_warmup_frac: float,
) -> float:
    if beta_schedule == "constant":
        return float(beta)
    if beta_schedule == "linear":
        warmup_epochs = max(1, int(round(beta_warmup_frac * epochs)))
        if epoch <= warmup_epochs:
            t = epoch / float(warmup_epochs)
            return float(beta_start + t * (beta - beta_start))
        return float(beta)
    raise ValueError("beta_schedule must be 'constant' or 'linear'")


def train_cvae(
    model: ConditionalVAE,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    device: str,
    lr: float,
    weight_decay: float,
    epochs: int,
    beta: float,
    grad_clip: float = 5.0,
    print_every: int = 1,
    beta_schedule: str = "linear",
    beta_start: float = 0.0,
    beta_warmup_frac: float = 0.3,
) -> TrainResult:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_state = None
    history: list[dict] = []

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        n = 0

        beta_ep = _beta_for_epoch(ep, epochs, beta, beta_schedule, beta_start, beta_warmup_frac)

        for x, c in train_loader:
            x = x.to(device)
            c = c.to(device)

            xhat, mu, logvar = model(x, c)
            recon = F.mse_loss(xhat, x, reduction="none").sum(dim=1)
            kld = kl_divergence(mu, logvar)
            loss = (recon + beta_ep * kld).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            running += float(loss.item()) * x.size(0)
            n += x.size(0)

        train_loss = running / max(n, 1)
        val_loss = evaluate(model, val_loader, device, beta=beta_ep)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        row = {"epoch": ep, "beta": beta_ep, "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)

        if ep % print_every == 0:
            print(
                f"Epoch {ep:03d} | beta={beta_ep:.4f} | "
                f"train={train_loss:.4f} | val={val_loss:.4f} | best_val={best_val:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    return TrainResult(best_val=best_val, history=history)
