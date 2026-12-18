"""Point forecast extraction and metrics."""
import numpy as np
def q50(quantiles, levels):
    i = int(np.argmin(np.abs(np.asarray(levels) - 0.5)))
    if abs(levels[i] - 0.5) > 1e-9:
        raise ValueError("Checkpoint has no 0.5 quantile")
    return np.maximum(np.asarray(quantiles)[:, i, :], 0).astype(np.float64)

def metric_rows(prediction, actual):
    """One metric record per forecast run; NaN labels are unknown, never zero.

    Errors except bias are macro averages over eligible SKUs. Bias is the
    signed mean over observed cells, matching the balanced-panel equation.
    MAPE omits zero labels and reports its coverage explicitly.
    """
    actual = np.asarray(actual, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if prediction.ndim == 2:
        prediction = prediction[None]
    if actual.ndim != 2 or prediction.ndim != 3 or prediction.shape[1:] != actual.shape:
        raise ValueError("Expected actual (SKU, time) and forecasts (run, SKU, time)")
    if not np.isfinite(prediction).all() or np.isinf(actual).any():
        raise ValueError("Invalid forecasts or infinite labels")
    observed = np.isfinite(actual)
    nonzero = observed & (actual != 0)
    counts, nzcounts = observed.sum(axis=1), nonzero.sum(axis=1)
    if not counts.any():
        raise ValueError("No observed targets")
    def per_sku(values, count):
        return np.divide(values.sum(axis=-1), count, out=np.full(values.shape[:-1], np.nan), where=count > 0)
    e = np.where(observed, prediction-actual, 0.)
    mse = per_sku(e**2, counts)
    mae = per_sku(np.abs(e), counts)
    pct = np.divide(np.abs(e), np.abs(actual), out=np.zeros_like(e), where=nonzero)
    mape = per_sku(pct*100, nzcounts)
    rows = []
    for j in range(len(prediction)):
        rows.append(dict(sku_rmse=float(np.nanmean(np.sqrt(mse[j]))),
            sku_mse=float(np.nanmean(mse[j])), sku_mae=float(np.nanmean(mae[j])),
            sku_mape=float(np.nanmean(mape[j])) if nzcounts.any() else float("nan"),
            forecast_bias=float(e[j].sum()/counts.sum()),
            observed_targets=int(counts.sum()), scored_skus=int((counts > 0).sum()),
            mape_targets=int(nzcounts.sum()), mape_skus=int((nzcounts > 0).sum()),
            mape_zero_excluded=int((observed & ~nonzero).sum())))
    return rows


def metric_summary(prediction, actual):
    """Average metrics across runs, never average forecasts across seed baselines."""
    rows = metric_rows(prediction, actual)
    return {key: float(np.mean([r[key] for r in rows])) if key in
            ("sku_rmse", "sku_mse", "sku_mae", "sku_mape", "forecast_bias") else rows[0][key]
            for key in rows[0]}
