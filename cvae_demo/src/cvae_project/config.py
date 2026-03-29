from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class TrainConfig:
    seed: int = 0
    adata_path: str = "adata.h5ad"
    cell_type_key: str = "cell_type"
    cytokine_key: str = "cytokine"

    use_layer: str | None = None
    use_hvg_only: bool = True
    max_cells: int | None = 90_000

    batch_size: int = 1024
    epochs: int = 150
    lr: float = 1e-3
    weight_decay: float = 1e-5

    beta: float = 0.7
    beta_schedule: str = "linear"
    beta_start: float = 0.0
    beta_warmup_frac: float = 0.3

    z_dim: int = 64
    enc_hidden: tuple[int, ...] = (1024, 512)
    dec_hidden: tuple[int, ...] = (512, 1024)
    dropout: float = 0.1

    val_fraction: float = 0.1
    output_dir: str = "runs/baseline"

    def output_path(self) -> Path:
        return Path(self.output_dir)
