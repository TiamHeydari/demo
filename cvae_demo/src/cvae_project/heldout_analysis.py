from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from .model import ConditionalVAE


@dataclass(slots=True)
class HoldoutEvalData:
	"""Container for per-condition response vectors and summary metrics."""

	response_df: pd.DataFrame
	real_delta_matrix: pd.DataFrame
	gen_delta_matrix: pd.DataFrame


def to_dense_float32(X: np.ndarray | sp.spmatrix) -> np.ndarray:
	"""Convert sparse/dense matrix to dense float32 NumPy array."""
	if sp.issparse(X):
		X = X.toarray()
	return np.asarray(X, dtype=np.float32)


def normalize_heldout_combos(heldout_combos: Iterable[tuple[str, str] | str] | None) -> set[str]:
	"""Normalize held-out combo inputs into a canonical set of "cell_type|cytokine" keys."""
	if heldout_combos is None:
		return set()

	out: set[str] = set()
	for combo in heldout_combos:
		if isinstance(combo, str):
			if "||" in combo:
				ct, cy = combo.split("||", 1)
			elif "|" in combo:
				ct, cy = combo.split("|", 1)
			else:
				raise ValueError("String combos must look like 'cell_type|cytokine'.")
		elif isinstance(combo, (tuple, list)) and len(combo) == 2:
			ct, cy = str(combo[0]), str(combo[1])
		else:
			raise ValueError("Each heldout combo must be a '(cell_type, cytokine)' pair or a string key.")
		out.add(f"{ct}|{cy}")
	return out


def _get_ckpt_key(ckpt: dict, key: str, default=None):
	if key in ckpt:
		return ckpt[key]
	meta = ckpt.get("meta", {})
	if isinstance(meta, dict) and key in meta:
		return meta[key]
	return default


def _build_cond_vec(cell_type: str, cytokine: str, ct_cats: list[str], cy_cats: list[str]) -> np.ndarray:
	ct_to_i = {x: i for i, x in enumerate(ct_cats)}
	cy_to_i = {x: i for i, x in enumerate(cy_cats)}
	if cell_type not in ct_to_i:
		raise ValueError(f"Unknown cell type: {cell_type}")
	if cytokine not in cy_to_i:
		raise ValueError(f"Unknown cytokine: {cytokine}")

	ct_oh = np.eye(len(ct_cats), dtype=np.float32)[ct_to_i[cell_type]]
	cy_oh = np.eye(len(cy_cats), dtype=np.float32)[cy_to_i[cytokine]]
	return np.concatenate([ct_oh, cy_oh], axis=0).astype(np.float32)


@torch.no_grad()
def _generate_mean_expression(
	model: ConditionalVAE,
	*,
	cell_type: str,
	cytokine: str,
	n_cells: int,
	ckpt: dict,
	device: str,
	seed: int,
) -> np.ndarray:
	"""Generate condition-specific mean expression in original feature scale."""
	ct_cats = list(_get_ckpt_key(ckpt, "cell_type_categories"))
	cy_cats = list(_get_ckpt_key(ckpt, "cytokine_categories"))
	z_dim = int(_get_ckpt_key(ckpt, "z_dim", model.z_dim))

	c_vec = _build_cond_vec(cell_type, cytokine, ct_cats, cy_cats)
	c = np.repeat(c_vec[None, :], n_cells, axis=0).astype(np.float32)

	g = torch.Generator(device=device)
	g.manual_seed(seed)
	z = torch.randn((n_cells, z_dim), generator=g, device=device)
	c_t = torch.from_numpy(c).to(device)

	model.eval()
	model.to(device)
	x_std = model.decode(z, c_t).cpu().numpy()

	X_mean = np.asarray(_get_ckpt_key(ckpt, "X_mean"), dtype=np.float32).reshape(1, -1)
	X_std = np.asarray(_get_ckpt_key(ckpt, "X_std"), dtype=np.float32).reshape(1, -1)
	x = x_std * (X_std + 1e-6) + X_mean
	return x.mean(axis=0)


def plot_train_vs_heldout_heatmap(
	adata,
	*,
	heldout_combos: Iterable[tuple[str, str] | str] | None,
	cell_type_key: str = "cell_type",
	cytokine_key: str = "cytokine",
	figsize: tuple[float, float] = (12, 7),
) -> tuple[plt.Figure, plt.Axes, pd.DataFrame]:
	"""Plot counts by (cell_type, cytokine) and mark held-out combinations."""
	ct = adata.obs[cell_type_key].astype("category")
	cy = adata.obs[cytokine_key].astype("category")

	count_mat = pd.crosstab(ct, cy)
	held = normalize_heldout_combos(heldout_combos)

	fig, ax = plt.subplots(figsize=figsize)
	im = ax.imshow(count_mat.values, aspect="auto")
	plt.colorbar(im, ax=ax, label="Cell count")

	ax.set_xticks(np.arange(count_mat.shape[1]))
	ax.set_yticks(np.arange(count_mat.shape[0]))
	ax.set_xticklabels(count_mat.columns, rotation=45, ha="right")
	ax.set_yticklabels(count_mat.index)
	ax.set_title("Train / held-out condition matrix")

	for i, ct_name in enumerate(count_mat.index):
		for j, cy_name in enumerate(count_mat.columns):
			key = f"{ct_name}|{cy_name}"
			txt = f"{int(count_mat.iat[i, j])}"
			if key in held:
				txt = f"H\n{txt}"
				ax.add_patch(
					plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="crimson", linewidth=2.0)
				)
			ax.text(j, i, txt, ha="center", va="center", color="white", fontsize=8)

	plt.tight_layout()
	return fig, ax, count_mat


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
	a = np.asarray(a, dtype=np.float64).ravel()
	b = np.asarray(b, dtype=np.float64).ravel()
	ok = np.isfinite(a) & np.isfinite(b)
	if ok.sum() < 3:
		return np.nan
	a = a[ok]
	b = b[ok]
	sa = a.std()
	sb = b.std()
	if sa < 1e-12 or sb < 1e-12:
		return np.nan
	return float(np.corrcoef(a, b)[0, 1])


def compute_response_vs_pbs(
	adata,
	model: ConditionalVAE,
	ckpt: dict,
	*,
	control_label: str = "PBS",
	cell_type_key: str = "cell_type",
	cytokine_key: str = "cytokine",
	n_gen_per_condition: int = 1500,
	device: str = "cpu",
	seed: int = 0,
) -> HoldoutEvalData:
	"""Compute real-vs-generated response vectors $\Delta=\mu_{cyto}-\mu_{PBS}$ for each condition."""
	X_real = to_dense_float32(adata.X)
	genes = list(map(str, adata.var_names))

	ct_values = adata.obs[cell_type_key].astype(str).values
	cy_values = adata.obs[cytokine_key].astype(str).values

	cell_types = sorted(np.unique(ct_values).tolist())
	cytokines = sorted(np.unique(cy_values).tolist())
	cytokines = [c for c in cytokines if c != control_label]

	rows: list[dict] = []
	real_delta: dict[str, np.ndarray] = {}
	gen_delta: dict[str, np.ndarray] = {}

	for ct in cell_types:
		pbs_mask = (ct_values == ct) & (cy_values == control_label)
		if pbs_mask.sum() < 3:
			continue
		real_pbs = X_real[pbs_mask].mean(axis=0)
		gen_pbs = _generate_mean_expression(
			model,
			cell_type=ct,
			cytokine=control_label,
			n_cells=n_gen_per_condition,
			ckpt=ckpt,
			device=device,
			seed=seed + 101,
		)

		for cy in cytokines:
			m = (ct_values == ct) & (cy_values == cy)
			if m.sum() < 3:
				continue

			real_mu = X_real[m].mean(axis=0)
			gen_mu = _generate_mean_expression(
				model,
				cell_type=ct,
				cytokine=cy,
				n_cells=n_gen_per_condition,
				ckpt=ckpt,
				device=device,
				seed=seed + (abs(hash((ct, cy))) % 10_000),
			)

			d_real = real_mu - real_pbs
			d_gen = gen_mu - gen_pbs
			key = f"{ct}|{cy}"
			real_delta[key] = d_real
			gen_delta[key] = d_gen

			rows.append(
				{
					"cell_type": ct,
					"cytokine": cy,
					"combo_key": key,
					"n_real": int(m.sum()),
					"pearson_delta": _safe_pearson(d_real, d_gen),
					"sign_agreement": float(np.mean(np.sign(d_real) == np.sign(d_gen))),
				}
			)

	response_df = pd.DataFrame(rows).sort_values(["cell_type", "cytokine"]).reset_index(drop=True)
	real_delta_matrix = pd.DataFrame(real_delta, index=genes)
	gen_delta_matrix = pd.DataFrame(gen_delta, index=genes)
	return HoldoutEvalData(response_df=response_df, real_delta_matrix=real_delta_matrix, gen_delta_matrix=gen_delta_matrix)


def plot_response_correlation_heatmap(
	response_df: pd.DataFrame,
	*,
	value_col: str = "pearson_delta",
	figsize: tuple[float, float] = (11, 6),
	vmin: float = -1.0,
	vmax: float = 1.0,
) -> tuple[plt.Figure, plt.Axes]:
	"""Plot condition-level metric heatmap (e.g., Pearson of response vectors)."""
	pivot = response_df.pivot(index="cell_type", columns="cytokine", values=value_col)

	fig, ax = plt.subplots(figsize=figsize)
	im = ax.imshow(pivot.values, aspect="auto", vmin=vmin, vmax=vmax, cmap="coolwarm")
	plt.colorbar(im, ax=ax, label=value_col)
	ax.set_xticks(np.arange(pivot.shape[1]))
	ax.set_yticks(np.arange(pivot.shape[0]))
	ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
	ax.set_yticklabels(pivot.index)
	ax.set_title(f"{value_col} by (cell type, cytokine)")
	plt.tight_layout()
	return fig, ax


def plot_all_roc_curves(
	eval_data: HoldoutEvalData,
	*,
	responsive_thr: float = 0.25,
	heldout_combos: Iterable[tuple[str, str] | str] | None = None,
	figsize: tuple[float, float] = (9, 8),
) -> tuple[plt.Figure, plt.Axes, pd.DataFrame]:
	"""Plot one ROC curve per condition for responsive-gene detection from generated scores."""
	held = normalize_heldout_combos(heldout_combos)
	records: list[dict] = []

	fig, ax = plt.subplots(figsize=figsize)
	ax.plot([0, 1], [0, 1], "--", color="0.4", linewidth=1)

	for key in eval_data.real_delta_matrix.columns:
		d_real = eval_data.real_delta_matrix[key].values
		d_gen = eval_data.gen_delta_matrix[key].values
		labels = (np.abs(d_real) > responsive_thr).astype(int)
		if labels.min() == labels.max():
			continue

		fpr, tpr, _ = roc_curve(labels, np.abs(d_gen))
		auc = float(roc_auc_score(labels, np.abs(d_gen)))
		records.append({"combo_key": key, "auc": auc})

		is_held = key in held
		ax.plot(
			fpr,
			tpr,
			linewidth=2.3 if is_held else 1.0,
			alpha=0.95 if is_held else 0.25,
			color="tab:red" if is_held else "0.7",
			label=key if is_held else None,
		)

	ax.set_xlabel("False positive rate")
	ax.set_ylabel("True positive rate")
	ax.set_title("ROC: responsive-gene detection from generated responses")
	if held:
		ax.legend(frameon=False, fontsize=8, loc="lower right")
	plt.tight_layout()
	return fig, ax, pd.DataFrame(records).sort_values("auc", ascending=False)


def plot_gene_delta_scatter(
	eval_data: HoldoutEvalData,
	*,
	combo_key: str,
	max_points: int = 3000,
	seed: int = 0,
	figsize: tuple[float, float] = (6.5, 6),
) -> tuple[plt.Figure, plt.Axes, float]:
	"""Plot $\Delta_{real}$ vs $\Delta_{gen}$ for one selected condition."""
	if combo_key not in eval_data.real_delta_matrix.columns:
		raise ValueError(f"Unknown combo_key: {combo_key}")

	xr = eval_data.real_delta_matrix[combo_key].values
	yg = eval_data.gen_delta_matrix[combo_key].values
	r = _safe_pearson(xr, yg)

	rng = np.random.default_rng(seed)
	n = xr.size
	take = np.arange(n)
	if n > max_points:
		take = rng.choice(n, size=max_points, replace=False)

	fig, ax = plt.subplots(figsize=figsize)
	ax.scatter(xr[take], yg[take], s=8, alpha=0.35, color="tab:blue")
	lim = float(np.nanmax(np.abs(np.r_[xr[take], yg[take]])))
	lim = max(lim, 1e-3)
	ax.plot([-lim, lim], [-lim, lim], "--", color="0.4", linewidth=1)
	ax.set_xlim(-lim, lim)
	ax.set_ylim(-lim, lim)
	ax.set_xlabel("Real Δ (cytokine - PBS)")
	ax.set_ylabel("Generated Δ (cytokine - PBS)")
	ax.set_title(f"Gene-level Δ scatter: {combo_key} (r={r:.3f})")
	plt.tight_layout()
	return fig, ax, r


def plot_pooled_real_vs_generated(
	adata,
	model: ConditionalVAE,
	ckpt: dict,
	*,
	cell_type_key: str = "cell_type",
	cytokine_key: str = "cytokine",
	n_gen_per_condition: int = 1500,
	device: str = "cpu",
	seed: int = 0,
	heldout_combos: Iterable[tuple[str, str] | str] | None = None,
	figsize: tuple[float, float] = (7, 6),
) -> tuple[plt.Figure, plt.Axes, float]:
	"""Scatter pooled real mean expression vs generated mean expression across conditions."""
	X_real = to_dense_float32(adata.X)
	ct_values = adata.obs[cell_type_key].astype(str).values
	cy_values = adata.obs[cytokine_key].astype(str).values
	held = normalize_heldout_combos(heldout_combos)

	combos = sorted({(ct, cy) for ct, cy in zip(ct_values, cy_values, strict=False)})
	points_real = []
	points_gen = []
	colors = []
	cmap = plt.get_cmap("Set2")

	for i, (ct, cy) in enumerate(combos):
		m = (ct_values == ct) & (cy_values == cy)
		if m.sum() < 3:
			continue
		real_mu = X_real[m].mean(axis=0)
		gen_mu = _generate_mean_expression(
			model,
			cell_type=ct,
			cytokine=cy,
			n_cells=n_gen_per_condition,
			ckpt=ckpt,
			device=device,
			seed=seed + (abs(hash((ct, cy))) % 10_000),
		)
		points_real.append(real_mu)
		points_gen.append(gen_mu)
		colors.append("tab:red" if f"{ct}|{cy}" in held else mcolors.to_hex(cmap(i % cmap.N)))

	A = np.concatenate(points_real)
	B = np.concatenate(points_gen)
	r = _safe_pearson(A, B)

	fig, ax = plt.subplots(figsize=figsize)
	offset = 0
	for vec_r, vec_g, color in zip(points_real, points_gen, colors, strict=False):
		n = vec_r.size
		ax.scatter(vec_r, vec_g, s=5, alpha=0.20, color=color)
		offset += n

	lim_low = float(np.nanmin(np.r_[A, B]))
	lim_high = float(np.nanmax(np.r_[A, B]))
	ax.plot([lim_low, lim_high], [lim_low, lim_high], "--", color="0.4", linewidth=1)
	ax.set_xlabel("Real mean expression")
	ax.set_ylabel("Generated mean expression")
	ax.set_title(f"Pooled gene means across conditions (r={r:.3f})")
	plt.tight_layout()
	return fig, ax, r

