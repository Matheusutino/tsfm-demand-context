# Project workflow

- Active Python code belongs in `src/demand_forecasting/`; do not recreate legacy root packages.
- The research objective and public documentation belong in the English README and `docs/`.
- Store raw data in `data/raw/`, validated cohorts in `data/processed/`, and run artifacts in `results/`.
- Use the installed `demand-forecast` command or `python -m demand_forecasting`.
- Keep final analysis artifacts directly in `results/analysis/` and the v10 study batches in `results/runs/v10/{main,criteria}`. Numerical changes require a new versioned run directory.
- Calibrate on validation only. Never pool weekly/monthly RMSEs or call the calibrated system entirely zero-shot.
- Run the applicable tests after changes. CUDA integration tests use real frozen data and the pinned model.
- Do not restore historical agents, LightGBM, hierarchical loss, semantic/EAC, or exploratory implementations into the active package.
