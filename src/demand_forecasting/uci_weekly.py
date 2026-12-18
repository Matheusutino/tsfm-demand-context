"""Reproducible ingestion of the UCI Sales Transactions Dataset Weekly (id 396).

811 products x 52 weeks of purchased quantities (Tan, San Lau and Yu, 2014; CC BY 4.0).
The source is a complete panel: every product-week cell is recorded and zero means
no recorded sale. Because the panel covers one year only, this cohort uses a
short-history protocol that is fixed here and recorded in the processed manifest:

* origins: validation 32, 36; test 40, 44, 48 (horizon 4; last target is week 51);
* activity and Soft-DTW window: 26 weeks (bin 2); strict Inactivity Isolation means
  26 recorded zero weeks, a weaker definition than the 52-week window elsewhere;
* classical seasonal naive: a 13-week (quarterly, ~3 months) season instead of the
  annual 52-week season, which one year of history cannot provide. This baseline is
  therefore a "quarterly seasonal naive" and is reported with that definition.
The provided MIN/MAX/Normalized columns are derived from all 52 weeks (including
test weeks) and are discarded; only raw W0..W51 quantities are used.
"""
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .io import atomic_json, atomic_npy, sha

NAME = "uci_weekly"
URL = "https://archive.ics.uci.edu/static/public/396/sales+transactions+dataset+weekly.zip"
ARCHIVE_SHA256 = "dededa20f199af8f2bb96184bb1696befda902849a700bde283fe763afc90ba9"
MEMBER = "Sales_Transactions_Dataset_Weekly.csv"
WEEKS = 52
CUTS = {"validation": [32, 36], "test": [40, 44, 48]}
WINDOW, BIN, SEASON = 26, 2, 13


def make_panel(frame, before=min(CUTS["validation"])):
    weeks = [f"W{i}" for i in range(WEEKS)]
    if "Product_Code" not in frame or not set(weeks).issubset(frame):
        raise ValueError("Expected Product_Code and W0..W51 columns")
    if frame.Product_Code.isna().any() or frame.Product_Code.duplicated().any():
        raise ValueError("Product codes must be present and unique")
    values = frame[weeks].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected a complete panel of finite nonnegative quantities")
    keep = (values[:, :before] > 0).any(axis=1)
    y = values[keep]
    cohort = pd.DataFrame({"sku": frame.Product_Code.astype(str).to_numpy()[keep]})
    weekly_total = values.sum(axis=0)
    stats = dict(raw_rows=len(frame), source_skus=len(frame), cohort_skus=int(keep.sum()),
        excluded_not_sold_before_validation=int((~keep).sum()),
        cohort_rule=f"at least one positive weekly quantity before week index {before}",
        periods=WEEKS, units="weekly purchased quantity", zero_share=float((y == 0).mean()),
        inactive_at_origin={str(c): int((y[:, c-WINDOW:c].sum(axis=1) == 0).sum())
                            for c in CUTS["validation"]+CUTS["test"]},
        level_shift_note=("aggregate weekly quantity falls by about 30% between weeks 24 and 26 "
                          f"({weekly_total[24]:.0f} -> {weekly_total[26]:.0f}); retained as observed"),
        discarded_columns="MIN, MAX and Normalized 0..51 (computed with all 52 weeks, including test targets)")
    return y, cohort, stats


def read_archive(content):
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        return pd.read_csv(z.open(MEMBER))


def prepare_uci_weekly(root):
    root = Path(root)
    raw, out = root/"data/raw"/NAME, root/"data/processed"/NAME
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw/"sales_transactions_dataset_weekly.zip"
    if not archive.exists():
        content = urllib.request.urlopen(URL, timeout=120).read()
        temp = archive.with_suffix(".download")
        temp.write_bytes(content)
        temp.replace(archive)
    if sha(archive) != ARCHIVE_SHA256:
        raise ValueError("UCI archive differs from its frozen provenance")
    source = dict(url=URL, archive_sha256=ARCHIVE_SHA256, member=MEMBER, uci_id=396, license="CC BY 4.0",
        citation="Tan, S. C., San Lau, J. P., & Yu, P. (2014). Sales Transactions Dataset Weekly. UCI Machine Learning Repository, dataset 396. https://archive.ics.uci.edu/dataset/396",
        absence_semantics="complete panel; zero is a recorded week without sales")
    atomic_json(raw/"source.json", source)
    y, cohort, stats = make_panel(read_archive(archive.read_bytes()))
    expected = dict(panel_shape=list(y.shape), archive_sha256=ARCHIVE_SHA256)
    if (out/"manifest.json").exists():
        existing = json.loads((out/"manifest.json").read_text())
        if existing["source_identity"] != expected:
            raise ValueError("Processed UCI cohort already exists with a different source")
        for name, value in existing["sha256"].items():
            if sha(out/name) != value:
                raise ValueError("Processed UCI input changed")
        return existing
    out.mkdir(parents=True, exist_ok=True)
    atomic_npy(out/"panel.npy", y)
    cohort.to_parquet(out/"cohort.parquet", index=False)
    pd.DataFrame({"week": [f"W{i}" for i in range(WEEKS)]}).to_csv(out/"calendar.csv", index=False)
    manifest = dict(dataset=NAME, frequency="weekly", horizon=4, cutoffs=CUTS, window=WINDOW, bin_size=BIN,
        season_length=SEASON, K=None, K_candidates=[8, 16, 32, 64],
        short_history_protocol=dict(
            reason="the source covers 52 weeks; 52-week activity windows and annual seasonal lags are unavailable",
            activity_window="26 weeks; strict Inactivity Isolation = 26 recorded zero weeks",
            softdtw_window="26 weeks in bins of 2",
            seasonal_naive="13-week (quarterly, ~3 months) season; not an annual seasonal naive",
            comparability="within-dataset ratios only; RMSEs are never pooled with other datasets"),
        source_identity=expected, source=source, **stats,
        missing_policy="complete observed panel", history_imputation="none",
        h1_policy="every window cell recorded and zero",
        covariates="demand only",
        sha256={name: sha(out/name) for name in ["panel.npy", "cohort.parquet", "calendar.csv"]})
    atomic_json(out/"manifest.json", manifest)
    return manifest
