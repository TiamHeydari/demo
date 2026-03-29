from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import torch
from torch.utils.data import DataLoader

from cvae_project.config import TrainConfig
from cvae_project.data import CVAEDataset, build_data_bundle, seed_everything, split_indices
from cvae_project.eval import latent_diagnostics
from cvae_project.model import ConditionalVAE
from cvae_project.train import train_cvae


def load_config(path: str) -> TrainConfig:
    raw = json.loads(Path(path).read_text())
    if "enc_hidden" in raw:
        raw["enc_hidden"] = tuple(raw["enc_hidden"])
    if "dec_hidden" in raw:
        raw["dec_hidden"] = tuple(raw["dec_hidden"])
    return TrainConfig(**raw)


def main(config_path: str = "configs/baseline.json") -> None:
    cfg = load_config(config_path)
    seed_everything(cfg.seed)

    out_dir = cfg.output_path()
    out_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(cfg.adata_path)
    _, bundle = build_data_bundle(
        adata,
        cell_type_key=cfg.cell_type_key,
        cytokine_key=cfg.cytokine_key,
        use_layer=cfg.use_layer,
        use_hvg_only=cfg.use_hvg_only,
        max_cells=cfg.max_cells,
    )

    train_idx, val_idx = split_indices(bundle.X.shape[0], cfg.val_fraction)
    train_ds = CVAEDataset(bundle.X[train_idx], bundle.C[train_idx])
    val_ds = CVAEDataset(bundle.X[val_idx], bundle.C[val_idx])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = ConditionalVAE(
        x_dim=bundle.meta["n_genes"],
        c_dim=bundle.C.shape[1],
        z_dim=cfg.z_dim,
        enc_hidden=cfg.enc_hidden,
        dec_hidden=cfg.dec_hidden,
        dropout=cfg.dropout,
    )

    result = train_cvae(
        model,
        train_loader,
        val_loader,
        device=device,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        epochs=cfg.epochs,
        beta=cfg.beta,
        beta_schedule=cfg.beta_schedule,
        beta_start=cfg.beta_start,
        beta_warmup_frac=cfg.beta_warmup_frac,
    )

    diag = latent_diagnostics(model, bundle.X[val_idx], bundle.C[val_idx], device=device)

    ckpt = {
        "state_dict": model.state_dict(),
        "meta": bundle.meta,
        "config": cfg.__dict__,
        "best_val": result.best_val,
        "history": result.history,
        "latent_diag": {
            "kl_sample_mean": diag["kl_sample_mean"],
            "kl_sample_median": diag["kl_sample_median"],
            "n_active": diag["n_active"],
            "z_dim": diag["z_dim"],
        },
    }
    torch.save(ckpt, out_dir / "cvae.pt")
    (out_dir / "history.json").write_text(json.dumps(result.history, indent=2))

    print(f"Saved checkpoint: {out_dir / 'cvae.pt'}")
    print(f"Best val loss: {result.best_val:.4f}")
    print(f"Active latent dims: {diag['n_active']}/{diag['z_dim']}")


if __name__ == "__main__":
    main()
