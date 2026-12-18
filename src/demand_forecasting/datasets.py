"""Native-frequency source ingestion and validated processed cohorts."""
import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from .io import sha
NS="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RNS="{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
REQUIRED={"codigo_produto","data","subfamilia","quantidade"}
STEP=2  # periods between origins; the horizon is 4, so neighbouring origins share two targets
CUTS={"validation":[30,34],"test":[38,42,46]}
def read_sales(path):
    """Read only sheets with the transaction schema; exclude pivot summaries."""
    frames, skipped = [], []
    with zipfile.ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(t.text or "" for t in el.iter(NS+"t"))
                       for el in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        workbook = ET.fromstring(z.read("xl/workbook.xml"))
        for sheet in workbook.iter(NS+"sheet"):
            part = "xl/"+rels[sheet.get(RNS+"id")].lstrip("/").removeprefix("xl/")
            rows = []
            for _, row in ET.iterparse(z.open(part), events=("end",)):
                if row.tag != NS+"row":
                    continue
                record = {}
                for cell in row.iter(NS+"c"):
                    col = cell.get("r").rstrip("0123456789")
                    v = cell.find(NS+"v")
                    value = v.text if v is not None else None
                    if cell.get("t") == "s":
                        value = strings[int(value)]
                    elif cell.get("t") == "inlineStr":
                        value = "".join(t.text or "" for t in cell.iter(NS+"t"))
                    record[col] = value
                rows.append(record)
                row.clear()
            header = {k: str(v).strip().lower() for k, v in rows[0].items()} if rows else {}
            if not REQUIRED.issubset(header.values()):
                skipped.append(sheet.get("name"))
                continue
            frame = pd.DataFrame([{header[k]: v for k, v in row.items() if k in header}
                                  for row in rows[1:]])
            frame["source_sheet"] = sheet.get("name")
            frames.append(frame)
    if not frames:
        raise ValueError("No sheet has codigo_produto/data/subfamilia/quantidade")
    return pd.concat(frames, ignore_index=True), skipped

def monthly_panel(frame, before=min(CUTS["validation"])):
    """Missing product-month cells are observed zero sales; no resampling to weeks."""
    a = frame.copy()
    if a[list(REQUIRED)].isna().any().any():
        raise ValueError("Missing required sales fields")
    a["sku"] = a.codigo_produto.astype(str).str.strip()
    a["family"] = a.subfamilia.astype(str).str.strip()
    a["quantity"] = pd.to_numeric(a.quantidade, errors="raise")
    if (a.quantity < 0).any() or not np.isfinite(a.quantity).all():
        raise ValueError("Expected nonnegative observed units; return treatment requires explicit specification")
    a["date"] = pd.Timestamp("1899-12-30") + pd.to_timedelta(pd.to_numeric(a.data, errors="raise"), unit="D")
    if not (a.date.dt.day == 1).all():
        raise ValueError("This adapter expects native monthly records dated on day 1")
    if a.groupby("sku").family.nunique().max() != 1:
        raise ValueError("Product changes family; cannot assign a frozen family without a rule")
    if a.duplicated(["sku", "date"]).any():
        raise ValueError("Duplicate product-month rows need investigation before aggregation")
    months = pd.date_range(a.date.min(), a.date.max(), freq="MS")
    if len(months) != 50 or a.date.nunique() != 50:
        raise ValueError("Expected the inspected 50 consecutive months; review split design on changed source")
    skus = pd.Index(sorted(a.sku.unique()))
    panel = np.zeros((len(skus), len(months)), dtype=np.float64)
    panel[skus.get_indexer(a.sku), months.get_indexer(a.date)] = a.quantity
    keep = (panel[:, :before] > 0).any(axis=1)
    family = a.groupby("sku").family.first().reindex(skus[keep]).to_numpy()
    cohort = pd.DataFrame(dict(sku=skus[keep], family=family))
    stats = dict(raw_rows=len(a), source_skus=len(skus), cohort_skus=int(keep.sum()),
                 excluded_not_sold_before_validation=int((~keep).sum()),
                 cohort_rule=f"at least one positive monthly sale before index {before}",
                 first_month=str(months[0].date()), last_month=str(months[-1].date()), periods=len(months),
                 frequency="monthly", units="quantidade", duplicate_product_months=0,
                 missing_product_month_rule="zero observed sales; stock availability unknown",
                 family_rule="unique subfamilia per codigo_produto", zero_share=float((panel[keep] == 0).mean()))
    return panel[keep], cohort, months, stats


def split_ranges(cutoffs, horizon, periods):
    """Contiguous train/validation/test target periods, end-exclusive; overlap is an error."""
    val, test = cutoffs['validation'], cutoffs['test']
    regular = all(o == list(range(o[0], o[0]+STEP*len(o), STEP)) for o in (val, test))
    if not regular or test[0] != val[-1]+horizon or test[-1]+horizon > periods:
        raise ValueError(f'Validation/test blocks must be consecutive and disjoint, with origins {STEP} periods apart: {cutoffs}')
    return dict(train=[0, val[0]], validation=[val[0], test[0]], test=[test[0], test[-1]+horizon])


def load_cohort(root, name):
    """Load a self-contained processed cohort and verify all input hashes."""
    import json
    from types import SimpleNamespace
    folder = Path(root)/'data/processed/v10'/name
    manifest = json.loads((folder/'manifest.json').read_text())
    for filename, expected in manifest['sha256'].items():
        if sha(folder/filename) != expected:
            raise ValueError(f'Processed data changed: {folder/filename}')
    y = np.load(folder/'panel.npy')
    cohort = pd.read_parquet(folder/'cohort.parquet')
    calendar = pd.read_csv(folder/'calendar.csv')
    if len(y) != len(cohort) or y.shape[1] != len(calendar):
        raise ValueError('Cohort, panel and calendar dimensions disagree')
    mask_name = manifest.get('observation_mask')
    observed = np.load(folder/mask_name) if mask_name else np.ones(y.shape, dtype=bool)
    if (observed.shape != y.shape or observed.dtype.kind != 'b' or
            not np.isfinite(y[observed]).all() or np.any(y[observed] < 0) or
            not np.isnan(y[~observed]).all()):
        raise ValueError('Expected nonnegative observed units and NaN-only unknown cells')
    family, names = (pd.factorize(cohort.family, sort=True) if 'family' in cohort
                     else (np.zeros(len(y), dtype=int), pd.Index(['total'])))
    split = split_ranges(manifest['cutoffs'], manifest['horizon'], y.shape[1])
    return SimpleNamespace(y=y, split=split, cohort=cohort, periods=calendar.iloc[:,0].astype(str).to_numpy(),
                           family=family, family_names=names, manifest=manifest,
                           has_families='family' in cohort, observed=observed,
                           has_missing=bool((~observed).any()))
