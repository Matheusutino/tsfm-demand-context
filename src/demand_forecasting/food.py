"""Reproducible ingestion of the weekly centre–meal Food Demand dataset."""
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

from .io import atomic_json, atomic_npy, sha

REVISION = "d669acf8d928a158714122fa4eaeaee9910e0185"
REPOSITORY = "https://github.com/Sainishitha11/Food_Demand_Forecasting"
FILES = ("train.csv", "meal_info.csv", "fulfilment_center_info.csv")
CUTS = {"validation": [125, 129], "test": [133, 137, 141]}


def make_panel(train, meals, centres):
    required = {"week", "center_id", "meal_id", "num_orders"}
    if not required.issubset(train):
        raise ValueError("Missing food-demand columns")
    if train[list(required)].isna().any().any() or train.duplicated(["week", "center_id", "meal_id"]).any():
        raise ValueError("Missing required values or duplicate centre-meal-week rows")
    if train.week.min() != 1 or train.week.max() != 145 or train.week.nunique() != 145:
        raise ValueError("Expected 145 consecutive source weeks; review the protocol for changed data")
    orders = pd.to_numeric(train.num_orders, errors="raise")
    if not np.isfinite(orders).all() or (orders < 0).any():
        raise ValueError("Expected finite nonnegative observed orders")
    if meals.meal_id.duplicated().any() or centres.center_id.duplicated().any():
        raise ValueError("Metadata IDs must be unique")
    frame = train.assign(num_orders=orders).pivot(
        index=["center_id", "meal_id"], columns="week", values="num_orders",
    ).reindex(columns=range(1, 146)).sort_index()
    keep = frame.iloc[:, :125].gt(0).any(axis=1)
    selected = frame.loc[keep]
    cohort = selected.index.to_frame(index=False).merge(meals, on="meal_id", how="left", validate="many_to_one")
    cohort = cohort.merge(centres, on="center_id", how="left", validate="many_to_one")
    if cohort[["category", "cuisine", "center_type"]].isna().any().any():
        raise ValueError("Missing product or centre metadata")
    cohort["sku"] = cohort.center_id.astype(str) + ":" + cohort.meal_id.astype(str)
    cohort["family"] = cohort.category
    if not np.array_equal(cohort[["center_id", "meal_id"]].to_numpy(), selected.index.to_frame(index=False).to_numpy()):
        raise ValueError("Metadata joins changed panel row order")
    y = selected.to_numpy(dtype=np.float64)
    observed = np.isfinite(y)
    first = frame.notna().to_numpy().argmax(axis=1)
    last = 144-frame.notna().to_numpy()[:, ::-1].argmax(axis=1)
    internal = last-first+1-frame.notna().sum(axis=1).to_numpy()
    stats = dict(raw_rows=len(train), source_pairs=len(frame), cohort_skus=len(y),
        excluded_first_seen_after_validation=int((~keep).sum()), centres=int(train.center_id.nunique()),
        meals=int(train.meal_id.nunique()), observed_zero_orders=int((orders == 0).sum()),
        source_internal_missing_weeks=int(internal.sum()), cohort_missing_cells=int((~observed).sum()),
        complete_source_histories=int(frame.notna().all(axis=1).sum()),
        cohort_rule="positive observed orders before first validation origin 125 only",
        source_min_orders=float(orders.min()), source_max_orders=float(orders.max()))
    return y, observed, cohort, stats


def prepare_food(root):
    root = Path(root)
    raw, out = root/"data/raw/food_demand", root/"data/processed/food_demand"
    raw.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in FILES:
        path = raw/name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/Sainishitha11/Food_Demand_Forecasting/{REVISION}/{name}"
            content = urllib.request.urlopen(url, timeout=120).read()
            temp = path.with_suffix(".download")
            temp.write_bytes(content)
            temp.replace(path)
        hashes[name] = sha(path)
    source = dict(repository=REPOSITORY, revision=REVISION, sha256=hashes,
        original_source="Food Demand Forecasting / Analytics Vidhya; Kaggle mirror cited by repository",
        absence_semantics="undocumented; absent rows are not confirmed zero orders")
    previous = raw/"source.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if old["revision"] != REVISION or old["sha256"] != hashes:
            raise ValueError("Downloaded Food Demand source differs from its frozen provenance")
    y, observed, cohort, stats = make_panel(*(pd.read_csv(raw/name) for name in FILES))
    expected = dict(panel_shape=list(y.shape), source_sha256=hashes, revision=REVISION)
    if (out/"manifest.json").exists():
        existing = json.loads((out/"manifest.json").read_text())
        if existing["source_identity"] != expected:
            raise ValueError("Processed food cohort already exists with a different source")
        for name, value in existing["sha256"].items():
            if sha(out/name) != value:
                raise ValueError("Processed Food Demand input changed")
        return existing
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(previous, source)
    atomic_npy(out/"panel.npy", y)
    atomic_npy(out/"observed_mask.npy", observed)
    cohort.to_parquet(out/"cohort.parquet", index=False)
    pd.DataFrame({"week": range(1, 146)}).to_csv(out/"calendar.csv", index=False)
    manifest = dict(dataset="food_demand", frequency="weekly", horizon=4, cutoffs=CUTS,
        window=52, bin_size=2, K=None, K_candidates=[8, 16, 32, 64, 128],
        source_identity=expected, source=source, **stats,
        missing_policy="unknown, retained as NaN and observation mask; observed-target scoring",
        history_imputation="forward fill; leading gaps use earliest observed value strictly before origin; forecasting/clustering inputs only",
        h1_policy="requires every window cell observed and zero; unknown is not zero",
        aggregate_policy="sum forecasts and labels over the same observed records; observed-panel subtotals, not complete population totals",
        observation_mask="observed_mask.npy", covariates="demand only; prices and promotion flags excluded",
        sha256={name: sha(out/name) for name in ["panel.npy", "observed_mask.npy", "cohort.parquet", "calendar.csv"]})
    atomic_json(out/"manifest.json", manifest)
    return manifest
