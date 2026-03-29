from __future__ import annotations

import random
from dataclasses import dataclass

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset


@dataclass(slots=True)
class DataBundle:
    X: np.ndarray
    C: np.ndarray
    meta: dict


class CVAEDataset(Dataset):
    def __init__(self, X: np.ndarray, C: np.ndarray) -> None:
        if X.shape[0] != C.shape[0]:
            raise ValueError("X and C must have same row count.")
        self.X = torch.from_numpy(X.astype(np.float32, copy=False))
        self.C = torch.from_numpy(C.astype(np.float32, copy=False))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.C[idx]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_dense_float32(X: np.ndarray | sp.spmatrix) -> np.ndarray:
    if sp.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=np.float32)


def one_hot_from_categories(cat_series) -> tuple[np.ndarray, list[str]]:
    cats = cat_series.cat.categories
    codes = cat_series.cat.codes.values
    oh = np.eye(len(cats), dtype=np.float32)[codes]
    return oh, list(cats)


def build_data_bundle(
    adata: ad.AnnData,
    *,
    cell_type_key: str,
    cytokine_key: str,
    use_layer: str | None,
    use_hvg_only: bool,
    max_cells: int | None,
) -> tuple[ad.AnnData, DataBundle]:
    adata = adata.copy()

    adata.obs[cell_type_key] = adata.obs[cell_type_key].astype("category")
    adata.obs[cytokine_key] = adata.obs[cytokine_key].astype("category")
    adata.obs[cell_type_key] = adata.obs[cell_type_key].cat.remove_unused_categories()
    adata.obs[cytokine_key] = adata.obs[cytokine_key].cat.remove_unused_categories()

    if max_cells is not None and adata.n_obs > max_cells:
        idx = np.random.choice(adata.n_obs, size=max_cells, replace=False)
        adata = adata[idx].copy()

    if use_hvg_only:
        if "highly_variable" not in adata.var.columns:
            raise ValueError("Expected adata.var['highly_variable'] when use_hvg_only=True")
        adata = adata[:, adata.var["highly_variable"].values].copy()

    if use_layer is not None:
        if use_layer not in adata.layers:
            raise ValueError(f"Layer '{use_layer}' not found")
        X = to_dense_float32(adata.layers[use_layer])
    else:
        X = to_dense_float32(adata.X)

    ct_oh, ct_cats = one_hot_from_categories(adata.obs[cell_type_key])
    cy_oh, cy_cats = one_hot_from_categories(adata.obs[cytokine_key])
    C = np.concatenate([ct_oh, cy_oh], axis=1).astype(np.float32)

    X_mean = X.mean(axis=0, keepdims=True)
    X_std = X.std(axis=0, keepdims=True) + 1e-6
    X = (X - X_mean) / X_std

    meta = {
        "n_cells": X.shape[0],
        "n_genes": X.shape[1],
        "n_cell_types": len(ct_cats),
        "n_cytokines": len(cy_cats),
        "cell_type_categories": ct_cats,
        "cytokine_categories": cy_cats,
        "X_mean": X_mean.astype(np.float32),
        "X_std": X_std.astype(np.float32),
    }
    return adata, DataBundle(X=X, C=C, meta=meta)


def split_indices(n: int, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(n)
    np.random.shuffle(idx)
    n_val = int(n * val_fraction)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return train_idx, val_idx
