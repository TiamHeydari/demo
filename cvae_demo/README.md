# cVAE Demo Project (scRNA perturbation modeling)

This project is a professionalized version of your notebook workflow for conditional variational autoencoders (cVAE) on single-cell RNA-seq data.

## Why this structure helps applications

- Reproducible experiments (config-driven, fixed seeds)
- Separation of concerns (data/model/train/eval modules)
- Testable code (unit tests)
- Documented design decisions and limitations

## Repository layout

- `src/cvae_project/data.py`: preprocessing, one-hot conditioning, train/val split
- `src/cvae_project/model.py`: `ConditionalVAE` and KL function
- `src/cvae_project/train.py`: training loop with beta annealing
- `src/cvae_project/eval.py`: latent-collapse diagnostics
- `scripts/train.py`: end-to-end training entrypoint
- `configs/baseline.json`: experiment config
- `tests/`: minimal tests

## Quick start

1. Create env and install:
   - `pip install -e .[dev]`
2. Update data path in `configs/baseline.json`.
3. Run training:
   - `python scripts/train.py`
4. Outputs:
   - `runs/baseline/cvae.pt`
   - `runs/baseline/history.json`

## Recommended next upgrades (for stronger research signal)

1. Add baseline comparisons (PCA, non-conditional VAE).
2. Add holdout by donor/condition to reduce leakage risk.
3. Add a count-aware decoder (NB/ZINB) and compare against MSE.
4. Add a short report with metrics + key figures.
5. Add CI workflow (lint + tests).

## Suggested project narrative (for application statement)

- **Problem**: model cytokine-conditioned transcriptional responses in PBMCs.
- **Method**: cVAE with explicit condition vectors and KL annealing.
- **Validation**: reconstruction + latent usage diagnostics + out-of-split evaluation.
- **Limitations**: one-hot conditions and MSE objective as baseline choices.
