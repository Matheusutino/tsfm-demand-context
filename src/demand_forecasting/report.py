"""Analysis of the completed v10 batches, organised as the Results section of the article.

1_effectiveness  Is joint forecasting better than individual forecasting? References, groups, Global Context.
2_context        Does it matter which series are grouped, or how many? Composition, size, partition stability.
3_demand         Which products benefit? Contribution by ADI category and treatment of the irregular ones.
4_combination    Can context be used without taking all of its risk? Transfers, product-level risk, gate ablation.
5_efficiency     Do the gains justify the cost? Number of partitions and accuracy-cost trade-off.
appendix         Detailed tables and complementary figures of each section, and exploratory statistics.

Gain (%) = 100 * (1 - MAE_method / MAE_Individual) within one dataset x backbone cell, test split, ten
partitions. Differences between methods are in percentage points of the Individual MAE. MAEs are never
pooled across datasets; means over datasets are means of percentages.
"""
from functools import wraps
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

NAMES = {
    "individual": "Individual",
    "moving_median": "Moving median",
    "seasonal_naive": "Seasonal naive",
    "global_context": "Global Context (all products)",
    "random_ensemble": "Random groups",
    "h2": "Soft-DTW groups",
    "level_ensemble": "Activity-level groups",
    "diverse_ensemble": "Diverse groups",
    "mix_half": "Equal Transfer (w = 0.5)",
    "random_global_transfer": "Global Transfer, random groups",
    "mix_fixed": "Global Transfer (one weight)",
    "mix_activity": "Activity-Weighted Transfer",
    "volume_transfer": "Volume-only gate",
    "fixed_decay_transfer": "Fixed-decay gate",
}
BACKBONES = {"chronos2": ("Chronos-2", "#006eaa"), "timesfm3": ("TimesFM 3", "#9b6200"),
             "toto313m": ("Toto 2.0", "#007f62"), "moirai11": ("Moirai 1.1", "#a43c62")}
DATASETS = {"online_retail": "Online Retail", "dominicks": "Dominick's", "food_demand": "Food Demand",
            "historicas": "Historical", "uci_weekly": "UCI"}
CATEGORIES = {"regular": "Regular", "intermittent": "Intermittent", "inactive": "Inactive", "undefined": "Undefined"}
BOUNDED = ["random_ensemble", "h2", "level_ensemble", "diverse_ensemble"]
MAIN_TABLE = ["moving_median", "global_context", "random_ensemble", "h2", "mix_fixed", "mix_activity"]
TRANSFERS = ["h2", "mix_half", "random_global_transfer", "mix_fixed", "mix_activity"]
PAIR_METHODS = ["individual", "random_ensemble", "h2", "global_context", "mix_fixed", "mix_activity"]
GAIN = "MAE gain over Individual (%)"
DRAWS = 4000


# --- presentation helpers ---------------------------------------------------------------------------------


INK = "#202830"
MUTED = "#56616d"
GRID = "#e0e5eb"
WIDE = 5.5  # Text width in the ICLR 2026 template.
ACCENT = "#176b73"
LOSS = "#aa5036"
GAIN_TINT = "#eaf4f2"
NEUTRAL = "#a8aeb6"
BACKBONE_MARKERS = dict(zip(BACKBONES, ("o", "s", "^", "D")))
BACKBONE_LINES = dict(zip(BACKBONES, ("-", "--", "-.", (0, (4, 2, 1, 2, 1, 2)))))
FIGURE_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": 8,
    "axes.titleweight": "bold",
    "axes.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.55,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "legend.handletextpad": 0.45,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}


def _paper_style(render):
    @wraps(render)
    def styled(*args, **kwargs):
        with matplotlib.rc_context(FIGURE_STYLE):
            return render(*args, **kwargs)
    return styled


def _style(ax, grid="x"):
    ax.grid(axis=grid, color=GRID, lw=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.55, pad=3)


def _horizontal(ax):
    _style(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _reference(ax, horizontal=True, value=0):
    draw = ax.axhline if horizontal else ax.axvline
    draw(value, color=MUTED, lw=0.75, zorder=1.5)


def _legend(fig, handles, columns, *, location="outside lower center"):
    fig.legend(handles=handles, loc=location, ncols=columns,
               handlelength=2, columnspacing=1.2)


def _backbone_legend(lines=False):
    return [Line2D([], [], color=colour, marker=BACKBONE_MARKERS[backend],
                   linestyle=BACKBONE_LINES[backend] if lines else "", markersize=4, label=name)
            for backend, (name, colour) in BACKBONES.items()]


def _save(fig, path):
    try:
        fig.savefig(path)
    finally:
        plt.close(fig)


def _cells(data, method, value="gain"):
    """Dataset x backbone table of one method."""
    table = data[data.method == method].pivot(index="dataset", columns="backend", values=value)
    return table.reindex(index=list(DATASETS), columns=list(BACKBONES))


def _with_mean(table):
    table = table.copy()
    table.loc["mean"] = table.mean()
    return table


def _md_table(frame, digits=2, signed=True):
    frame = frame.round(digits)
    head = "| " + " | ".join([frame.index.name or ""] + [str(c) for c in frame.columns]) + " |"
    rule = "|:---|" + "---:|" * len(frame.columns)
    def cell(x):
        if not isinstance(x, float):
            return str(x)
        return "—" if np.isnan(x) else f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"
    body = ["| " + " | ".join([str(i)] + [cell(x) for x in r]) + " |" for i, r in zip(frame.index, frame.astype(object).values)]
    return "\n".join([head, rule, *body])


def _readable(table, mean=True):
    """Dataset x backbone table with display labels (and the mean row)."""
    table = _with_mean(table) if mean else table.copy()
    table = table.rename(index={**DATASETS, "mean": "Mean over datasets"}, columns={k: v[0] for k, v in BACKBONES.items()})
    table.index.name = "Dataset"
    return table


def _write(out, title, *blocks):
    out.mkdir(parents=True, exist_ok=True)
    (out/"REPORT.md").write_text("\n".join([f"# {title}", "", *[b for block in blocks for b in (block, "")]]))


def _part(heading, *blocks):
    """Blocks of one part of a section: a level-two heading, with the headings inside moved one level down."""
    return [f"## {heading}", *["#" + b if b.startswith("#") else b for b in blocks]]


def load(main, criteria, split="test"):
    rows = [pd.read_csv(main/"batch_summary.csv")]
    if (criteria/"batch_summary.csv").exists():
        rows.append(pd.read_csv(criteria/"batch_summary.csv"))
    data = pd.concat(rows, ignore_index=True)
    data = data[(data.split == split) & (data.budget == 10)].drop_duplicates(["dataset", "backend", "method"])
    individual = data[data.method == "individual"].set_index(["dataset", "backend"]).sku_mae
    data = data.assign(individual_mae=data.set_index(["dataset", "backend"]).index.map(individual))
    data["gain"] = 100*(1 - data.sku_mae/data.individual_mae)
    return data


def _difference(data, method, reference):
    return _cells(data, method) - _cells(data, reference)


# --- product x origin decomposition (exact) --------------------------------------------------------------

def pair_errors(main, data):
    """Share of each method's test MAE per product x origin: E[i, o] = sum_h |e| / (n_i N), where n_i counts the
    observed targets of product i and N the scored products. E.sum() equals the reported MAE, so sums over origins
    or ADI categories decompose it exactly. Also recovers the per-product Activity-Weighted gate weight."""
    from .controlled_study import Study
    from .experiment import INACTIVE, INTERMITTENT, REGULAR, UNDEFINED
    names = {REGULAR: "regular", INTERMITTENT: "intermittent", INACTIVE: "inactive", UNDEFINED: "undefined"}
    reported = data.set_index(["dataset", "backend", "method"]).sku_mae
    out = {}
    with tempfile.TemporaryDirectory() as scratch:
        for dataset in DATASETS:
            study = Study(dataset, scratch)
            cuts = study.cuts["test"]
            actual = np.stack([study.target(c) for c in cuts], axis=1)
            observed = np.isfinite(actual)
            count = observed.sum(axis=(1, 2))
            weight = np.where(count > 0, 1/np.maximum(count, 1), 0)/(count > 0).sum()
            codes = np.stack([study.category(c) for c in cuts], axis=1)
            category = np.full(codes.shape, "", dtype=object)
            for code, name in names.items():
                category[codes == code] = name
            scored = observed.any(axis=2)
            for backend in BACKBONES:
                folder = main/backend/dataset/"10"/"runs"/"test"
                forecasts = {m: np.stack([np.load(folder/str(c)/f"{m}.npy")[0] for c in cuts], axis=1) for m in PAIR_METHODS}
                errors = {m: np.where(observed, np.abs(p - actual), 0).sum(axis=2)*weight[:, None] for m, p in forecasts.items()}
                for m, e in errors.items():
                    if not np.isclose(e.sum(), reported[dataset, backend, m], rtol=1e-9, atol=0):
                        raise ValueError(f"Decomposition does not reproduce the MAE of {m} on {dataset}/{backend}")
                step = forecasts["h2"] - forecasts["individual"]
                norm = (step**2).sum(axis=2)
                gate = np.divide(((forecasts["mix_activity"] - forecasts["individual"])*step).sum(axis=2), norm,
                                 out=np.full(norm.shape, np.nan), where=scored & (norm > 1e-12))
                out[dataset, backend] = dict(errors=errors, category=category, origins=cuts, gate=gate)
    return out


def _contributions(pairs, methods):
    rows = []
    for (dataset, backend), p in pairs.items():
        base = p["errors"]["individual"]
        for method in methods:
            e = p["errors"][method]
            for name in CATEGORIES:
                mask = p["category"] == name
                if not mask.any() or base[mask].sum() == 0 and e[mask].sum() == 0:
                    continue
                rows.append(dict(dataset=dataset, backend=backend, method=method, category=name,
                                 points=100*(base[mask].sum() - e[mask].sum())/base.sum(),
                                 relative=100*(1 - e[mask].sum()/base[mask].sum()) if base[mask].sum() > 0 else np.nan,
                                 individual_mae_share=100*base[mask].sum()/base.sum()))
    return pd.DataFrame(rows)


def _block_indices(origins, rng, draws=DRAWS, block=2):
    """Moving-block bootstrap over consecutive origins (neighbouring origins share two of four targets)."""
    starts = rng.integers(0, origins - block + 1, size=(draws, int(np.ceil(origins/block))))
    return (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :origins]


# --- 1. effectiveness of cross-series context --------------------------------------------------------------

OVERALL = {"seasonal_naive": "Seasonal naive", "moving_median": "Moving median", "individual": "Individual",
           "random_ensemble": "Random groups", "h2": "Soft-DTW groups", "global_context": "Global Context"}



@_paper_style
def _effectiveness_figure(path, tables):
    """Show the spread and average of the five dataset results for each backbone."""
    fig, axes = plt.subplots(1, len(tables), figsize=(WIDE, 2.18), sharex=True, sharey=True, layout="constrained")
    levels = np.arange(len(BACKBONES))[::-1]
    names = [name for name, _ in BACKBONES.values()]
    for index, (ax, (method, table)) in enumerate(zip(axes, tables.items())):
        highlight = method == "Soft-DTW groups"
        colour = ACCENT if highlight else MUTED
        ax.set_title(f"({chr(97 + index)})  {method}", loc="left", color=ACCENT if highlight else INK)
        for y, backend in zip(levels, BACKBONES):
            gains = table[backend].dropna()
            if gains.empty:
                continue
            # Offsets depend on a dataset's row order and keep coincident gains visible.
            offsets = pd.Series(np.linspace(-0.16, 0.16, len(table)), index=table.index)
            ax.hlines(y, gains.min(), gains.max(), color=colour, alpha=0.32, lw=0.8)
            ax.scatter(gains, y + offsets.loc[gains.index], s=12, facecolors="white", edgecolors=colour,
                       linewidths=0.75, zorder=3)
            ax.scatter(gains.mean(), y, marker="D", s=25, color=colour, edgecolor="white", linewidth=0.4, zorder=4)
        _reference(ax, horizontal=False)
        _horizontal(ax)
        ax.set_yticks(levels, names)
        ax.set_ylim(-0.45, len(levels) - 0.55)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(8))
    fig.supxlabel("Test MAE gain over Individual (%)", fontsize=8)
    _legend(fig, [
        Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=4, label="Dataset"),
        Line2D([], [], marker="D", ls="", color=MUTED, ms=4, label="Mean over five datasets"),
    ], 2, location="outside upper center")
    _save(fig, path)


def effectiveness(data, out):
    cells = data[data.method.isin(OVERALL)]
    cells[["dataset", "backend", "method", "sku_mae", "gain"]].to_csv(out/"overall.csv", index=False)
    _effectiveness_figure(out/"effectiveness.pdf", {
        "Random groups": _cells(data, "random_ensemble"), "Soft-DTW groups": _cells(data, "h2"),
        "Global Context": _cells(data, "global_context"),
    })
    mae = cells.pivot(index=["dataset", "backend"], columns="method", values="sku_mae")
    mae = mae.reindex(pd.MultiIndex.from_product([list(DATASETS), list(BACKBONES)]))[list(OVERALL)].rename(columns=OVERALL)
    mae.index = [f"{DATASETS[d]}, {BACKBONES[b][0]}" for d, b in mae.index]
    mae.index.name = "Dataset, backbone"
    gain = pd.DataFrame({label: _cells(data, m).mean() for m, label in OVERALL.items() if m != "individual"}).T
    gain = gain.rename(columns={k: v[0] for k, v in BACKBONES.items()})
    gain.index.name = "Method"
    return _part("Overall accuracy",
                 "Individual forecasts each product alone and is the reference. Random groups and Soft-DTW groups are "
                 "ensembles of ten partitions with the same group sizes; Global Context puts every eligible product in one "
                 "context. Seasonal naive and moving median are classical references and do not use a backbone. "
                 "Test split.",
                 "## MAE by dataset and backbone (not comparable across datasets)", _md_table(mae, signed=False),
                 "## Gain over Individual (%), mean over the five datasets", _md_table(gain),
                 "[Effectiveness figure](effectiveness.pdf). Open circles show the five dataset gains. Diamonds mark "
                 "their means, and horizontal lines span the observed minimum and maximum. The zero line marks Individual. "
                 "[Exact per-dataset values](overall.csv).",
                 "**Reading.** Context can improve a frozen model, but the benefit depends on the model: Toto 2.0 gains on "
                 "every dataset, Chronos-2 gains little, TimesFM 3 gains with bounded groups and loses with Global Context, "
                 "and Moirai 1.1 loses on average with all three.")


# --- 2. context size and composition -----------------------------------------------------------------------




def grouping(data, out):
    tables = {m: _cells(data, m) for m in BOUNDED}
    pd.concat({NAMES[m]: _readable(t) for m, t in tables.items()}, names=["Grouping"]).to_csv(out/"grouping.csv")
    summary = pd.DataFrame({NAMES[m]: {BACKBONES[b][0]: f"{t[b].mean():+.2f} ({int((t[b] > 0).sum())}/5)" for b in BACKBONES}
                            for m, t in tables.items()}).T
    summary.index.name = "Grouping"
    versus = pd.DataFrame({NAMES[m]: {BACKBONES[b][0]: f"{(t[b] - tables['random_ensemble'][b]).mean():+.2f} "
                                       f"({int((t[b] > tables['random_ensemble'][b]).sum())}/5)" for b in BACKBONES}
                           for m, t in tables.items() if m != "random_ensemble"}).T
    versus.index.name = "Grouping − random groups"
    return _part("Context composition",
           "Four ways of forming groups of exactly the same sizes (same origin, seed and K; ten partitions averaged): "
           "random, Soft-DTW (similar shape), activity level (similar recent volume) and diverse (each group mixes "
           "all Soft-DTW clusters). Random groups measure the effect of context alone; the other groupings, compared "
           "with random groups, measure the effect of choosing the neighbours. Gain (%) = 100·(1 − MAE / "
           "MAE_Individual), test split, computed per dataset and averaged over the five datasets (a mean of "
           "percentages, not a pooled MAE).",
           "## Gain over Individual (%): mean over the five datasets (datasets with a gain)", _md_table(summary),
           "## Difference with random groups (points): mean over the five datasets (datasets where the grouping wins)",
           _md_table(versus),
           "[Per-dataset gains](grouping.csv).",
           "**Reading.** Opposite criteria give very similar accuracy. Only for Moirai 1.1 does similarity help on all "
           "five datasets, and there it reduces a loss instead of creating a gain.")


# --- 2. size -----------------------------------------------------------------------------------------------


@_paper_style
def _combination_figure(path, tables):
    """Pair held-out gains within each dataset and backbone."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.78), sharex=True, sharey=True, layout="constrained")
    methods = (
        ("mix_fixed", "Global Transfer"),
        ("mix_activity", "Activity-Weighted Transfer"),
    )
    all_values = pd.concat([tables[m] for m in ("h2", "mix_fixed", "mix_activity")]).to_numpy()
    low = min(0, np.nanmin(all_values)) - 0.6
    high = max(0, np.nanmax(all_values)) + 0.6
    for index, (ax, (method, label)) in enumerate(zip(axes, methods)):
        ax.fill_between([low, 0], 0, high, color=GAIN_TINT, lw=0, zorder=0)
        ax.plot([low, high], [low, high], color=MUTED, lw=0.8, ls="--", zorder=2)
        for backend, (_, colour) in BACKBONES.items():
            ax.scatter(tables["h2"][backend], tables[method][backend], color=colour,
                       marker=BACKBONE_MARKERS[backend], s=24, edgecolor="white", lw=0.4, zorder=3)
        _reference(ax)
        _reference(ax, horizontal=False)
        ax.set_title(f"({chr(97 + index)})  {label}", loc="left")
        _style(ax, grid="both")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set(xlim=(low, high), ylim=(low, high), ylabel="Transfer test gain (%)")
    for axis in (axes[0].xaxis, axes[0].yaxis):
        axis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 3, 5, 10], integer=True))
    fig.supxlabel("Soft-DTW groups alone · test gain (%)", fontsize=8)
    _legend(fig, _backbone_legend(), 4, location="outside upper center")
    _save(fig, path)


def size(data, validation, main, out, test_sweep=None):
    curves = _size_curves(main, validation)
    curves.to_csv(out/"gain_by_k.csv", index=False)
    _size_figure(out/"group_size_validation.pdf", curves)
    sweep = []
    if test_sweep is not None:
        held_out = pd.read_csv(test_sweep)
        keys = ["dataset", "backend", "K"]
        candidates = held_out.set_index(keys).selected.sort_index()
        expected = curves.set_index(keys).selected.sort_index()
        if (not held_out.split.eq("test").all() or not held_out.strategy.eq("all_grouped").all()
                or not candidates.equals(expected) or not np.isfinite(held_out.gain).all()):
            raise ValueError(f"Incomplete or mismatched test context-size sweep: {test_sweep}")
        test_csv = out/"gain_by_k_test.csv"
        if test_csv.resolve() != test_sweep.resolve():
            test_csv.write_bytes(test_sweep.read_bytes())
        _size_figure(out/"group_size.pdf", held_out, split="test")
        sweep = [
            "[Test context-size figure](group_size.pdf). (a) Mean test gain over the five datasets by K. "
            "(b) For each dataset and backbone, test gain with Global Context minus test gain at the "
            "validation-selected K, in percentage points. All eligible products participate at every K "
            "under `all_grouped`. The sweep is exploratory. [Test candidate scores](gain_by_k_test.csv).",
        ]
    by_k = curves.groupby(["backend", "K"]).gain.mean().unstack(0).reindex(columns=list(BACKBONES))
    by_k = by_k.rename(columns={k: v[0] for k, v in BACKBONES.items()}, index=lambda k: "1 (all products)" if k == 1 else str(k))
    by_k.index.name = "K"
    tables = {m: _cells(data, m) for m in ("random_ensemble", "global_context")}
    test = pd.DataFrame({NAMES[m]: {BACKBONES[b][0]: t[b].mean() for b in BACKBONES} for m, t in tables.items()}).T
    test.index.name = "Test (K selected on validation)"
    body = _part("Context size",
                 "Bounded contexts use Soft-DTW groups with ten partitions averaged. K = 1 puts every eligible "
                 "product into one context (Global Context). The search over bounded K used validation origins "
                 "with inactive products forecast alone.",
                 *sweep,
                 "[Validation context-size figure](group_size_validation.pdf). (a) Mean validation gain over the five datasets by K. "
                 "(b) For each dataset and backbone, validation gain with Global Context minus validation gain at the "
                 "selected K, in percentage points. [All candidate scores and group sizes](gain_by_k.csv).",
                 "## Test: bounded random groups and one context with all products (gain %, mean over datasets)", _md_table(test),
                 "**Reading of the validation sweep.** On average Chronos-2 and Toto 2.0 are little affected by the size, while TimesFM 3 and "
                 "Moirai 1.1 degrade in large contexts. The average hides opposite cases: on UCI both improve as the "
                 "groups grow, and so does TimesFM 3 on Dominick's.")
    more = _part("Context size: mean over datasets",
                 "## Validation gain over Individual (%) by number of groups K", _md_table(by_k))
    return body, more


# --- 4. combination ----------------------------------------------------------------------------------------

def _flows(main):
    rows = []
    for path in sorted(main.glob("*/*/10/per_sku_test.parquet")):
        sku = pd.read_parquet(path)
        sku = sku[sku.observed_targets > 0]
        total = sku.individual.sum()
        tolerance = 1e-9*np.maximum(sku.individual.abs(), 1)
        for method in TRANSFERS:
            difference = sku.individual - sku[method]
            rows.append(dict(dataset=path.parent.parent.name, backend=path.parent.parent.parent.name, method=method,
                             improvement=100*difference.clip(lower=0).sum()/total,
                             worsening=100*(-difference).clip(lower=0).sum()/total,
                             net=100*difference.sum()/total,
                             worse=100*(difference < -tolerance).mean(), better=100*(difference > tolerance).mean()))
    return pd.DataFrame(rows)


def combination(data, main, out):
    tables = {m: _cells(data, m) for m in ("h2", "mix_half", "mix_fixed", "mix_activity")}
    _combination_figure(out/"combination.pdf", tables)
    panels = {NAMES[m]: t for m, t in tables.items()}
    pd.concat({label: _readable(t) for label, t in panels.items()}, names=["Method"]).to_csv(out/"combination.csv")
    flows = _flows(main)
    cells = data[data.method.isin(TRANSFERS)].merge(flows, on=["dataset", "backend", "method"])
    summary = cells.groupby("method").agg(
        mean=("gain", "mean"), worst=("gain", "min"), losses=("gain", lambda g: f"{int((g < 0).sum())}/{len(g)}"),
        worse=("worse", "mean")).reindex(TRANSFERS)
    summary.columns = ["Mean gain over the 20 cells (%)", "Worst cell (%)", "Cells below Individual",
                       "Products worse than Individual (%, mean)"]
    summary[summary.columns[-1]] = summary[summary.columns[-1]].map(lambda v: f"{v:.1f}")
    summary = summary.rename(index=NAMES)
    summary.index.name = "Method"
    return _part("Combination strategies",
           "Each transfer mixes the two forecasts: ŷ = (1 − w)·ŷ_Individual + w·ŷ_groups, with w fitted on validation "
           "only. Global Transfer uses one w per dataset × backbone; Activity-Weighted Transfer gives each product "
           "its own w from its sales history; Equal Transfer fixes w = 0.5.",
           "## Summary over the 20 dataset × backbone cells", _md_table(summary),
           "[Combination figure](combination.pdf). Each point pairs test gains from the same dataset and backbone. "
           "Points above the diagonal improve with transfer. The shaded quadrant marks losses over Individual that "
           "become gains. [Per-dataset values](combination.csv) and [validation weights](../appendix/REPORT.md).",
           "**Reading.** One weight per dataset and backbone keeps the mean gain and almost removes the losses of "
           "whole cells.")


# --- 3. demand characteristics: products -------------------------------------------------------------------------------------------

def adi_shares(main):
    """Mean category shares over test origins; categories do not depend on the backbone."""
    rows = {}
    for dataset in DATASETS:
        a = pd.read_csv(next(main.glob(f"*/{dataset}/adi_categories.csv")))
        a = a[a.split == "test"]
        rows[dataset] = {name: 100*a[f"{name}_share"].mean() for name in CATEGORIES}
    return pd.DataFrame(rows).T


def products(main, pairs, out):
    methods = ("h2", "global_context", "mix_activity")
    contributions = _contributions(pairs, methods)
    contributions.to_csv(out/"contribution.csv", index=False)
    cells = pd.MultiIndex.from_product([DATASETS, BACKBONES, methods], names=["dataset", "backend", "method"])
    full = contributions.pivot(index=cells.names, columns="category", values="points")
    full = full.reindex(index=cells, columns=list(CATEGORIES)).fillna(0.0)
    by_dataset = full.groupby(level=["dataset", "method"]).mean()
    means = by_dataset.groupby(level="method").mean()
    summary = pd.concat([by_dataset, pd.concat({"mean": means}, names=["dataset"])])
    rows = pd.MultiIndex.from_product([(*DATASETS, "mean"), methods], names=["dataset", "method"])
    summary = summary.reindex(rows)
    summary["net_gain"] = summary.sum(axis=1)
    summary.to_csv(out/"contribution_summary.csv")
    summary = summary.rename(columns={**CATEGORIES, "net_gain": "Net gain"})
    summary.index = pd.Index([f"{DATASETS.get(d, 'Mean over datasets')} · {NAMES[m]}"
                              for d, m in summary.index], name="Dataset · Method")
    shares = adi_shares(main)
    soft = contributions[contributions.method == "h2"]
    mae = soft.pivot_table(index="dataset", columns="category", values="individual_mae_share", aggfunc="median")
    table = pd.DataFrame({DATASETS[d]: {CATEGORIES[c]: f"{shares.loc[d, c]:.0f}% / {mae.loc[d, c]:.0f}%" if c in mae and not np.isnan(mae.loc[d, c]) else "—"
                                        for c in ("regular", "intermittent", "inactive")} for d in DATASETS}).T
    table.index.name = "Dataset"
    body = _part("Contribution by demand category",
           "At each forecast origin, past sales determine the demand category. Regular and intermittent products "
           "have an average interval between sales (ADI) below 1.32 and at least 1.32, respectively. Inactive products "
           "have observations but no positive sales in the recent window. Undefined products have no observations "
           "in that window.",
           "## Share of products / share of the Individual MAE, by category",
           _md_table(table),
           "## Contribution to test gain over Individual (percentage points), mean over backbones",
           "Each contribution is the category's reduction in MAE divided by the total Individual MAE in the same "
           "dataset × backbone cell, multiplied by 100. Category contributions sum to the net gain before rounding. "
           "Positive values reduce MAE and negative values increase it.",
           _md_table(summary),
           "[Table as CSV](contribution_summary.csv), [per-backbone values](contribution.csv) and "
           "[relative gains within categories](../appendix/REPORT.md).",
           "**Reading.** Regular products account for most of the mean gain for Soft-DTW and Activity-Weighted "
           "Transfer and for most of the mean loss with Global Context. On Dominick's, intermittent products contribute "
           "the most for all three methods.")
    return body, contributions


# --- 3. demand characteristics: strategies -----------------------------------------------------------------------------------------

STRATEGY_LABELS = {"all_grouped": "All products grouped", "inactive_individual": "Inactive forecast alone",
                   "inactive_separate": "Inactive in their own groups",
                   "intermittent_individual": "Intermittent and inactive alone",
                   "intermittent_separate": "Intermittent and inactive\nin their own groups"}



def strategies(main, out):
    ablation = _ablation(main)
    ablation.to_csv(out/"strategies.csv", index=False)
    selected = pd.read_json(main/"strategy_selection.json", typ="series")["strategy"]
    populations = {"all": "All products", "intermittent": "Intermittent products only"}
    means = {pop: ablation[ablation.population == pop].groupby(["strategy", "split"]).gain.mean().unstack()
             for pop in populations}
    table = pd.concat({populations[pop]: means[pop][["validation", "test"]] for pop in populations}, axis=1)
    table.columns = [f"{pop}, {split}" for pop, split in table.columns]
    table = table.reindex(list(STRATEGY_LABELS)).rename(index={k: v.replace("\n", " ") for k, v in STRATEGY_LABELS.items()})
    selected_label = STRATEGY_LABELS[selected].replace("\n", " ")
    table = table.rename(index={selected_label: f"**{selected_label}**"})
    table.index.name = "Strategy"
    body = _part("Treatment of intermittent and inactive series",
           "Ablation B: the Soft-DTW groups (ten partitions) under five strategies, on the three datasets with sizeable "
           "intermittent and inactive shares (Online Retail, Dominick's, Historical) and the four backbones (12 cells). "
           "Categories are assigned at each origin from past sales (ADI ≥ 1.32: intermittent; no sales in the window: "
           "inactive). Products left out of the groups are forecast alone or grouped among themselves. One strategy was "
           f"selected on validation from the mean over the 12 cells (`{selected}`). Gains are computed on fixed "
           "product × origin populations, averaged over the 12 cells.",
           "## Gain over Individual (%), mean over 12 cells", _md_table(table),
           "Bold marks the strategy selected on validation. [Per-cell values](strategies.csv).",
           "**Reading.** Intermittent products gain when they share groups with regular ones; leaving them out "
           "lowers the mean gain. The treatment of inactive products barely changes the result.")
    return body


# --- 5. efficiency: partitions -----------------------------------------------------------------------------------------


PARTITION_BUDGETS = (1, 3, 5, 10)


@_paper_style
def _partition_gain_figure(path, mean, methods):
    """Show the additional gain at each budget step on a shared linear scale."""
    fig, axes = plt.subplots(1, len(methods), figsize=(WIDE, 2.4), sharey=True, layout="constrained")
    steps = np.arange(len(PARTITION_BUDGETS) - 1)
    width = 0.18
    for index, (ax, (method, label)) in enumerate(zip(axes, methods.items())):
        for offset, (backend, (_, colour)) in zip(np.linspace(-1.5, 1.5, len(BACKBONES)), BACKBONES.items()):
            gains = mean[backend, method].reindex(PARTITION_BUDGETS)
            ax.bar(steps + offset*width, np.diff(gains), width=width, color=colour, zorder=3)
        _reference(ax)
        ax.set_xticks(steps, [f"{lo} → {hi}" for lo, hi in zip(PARTITION_BUDGETS, PARTITION_BUDGETS[1:])])
        ax.set_title(f"({chr(97 + index)})  {label}", loc="left")
        _style(ax, grid="y")
    fig.supxlabel("Number of averaged partitions", fontsize=8)
    axes[0].set_ylabel("Added test gain (pp)")
    _legend(fig, [Line2D([], [], marker="s", ls="", color=colour, ms=4, label=name)
                  for name, colour in BACKBONES.values()], 4, location="outside upper center")
    _save(fig, path)


def partitions(main, out, extra):
    summary = pd.read_csv(main/"batch_summary.csv")
    summary = summary[(summary.split == "test") & summary.method.isin(["individual", "random_ensemble", "h2"])]
    reference = summary[summary.method == "individual"].set_index(["dataset", "backend", "budget"]).sku_mae
    summary = summary[summary.method != "individual"].copy()
    summary["gain"] = 100*(1 - summary.sku_mae/summary.set_index(["dataset", "backend", "budget"]).index.map(reference))
    summary[["dataset", "backend", "method", "budget", "gain"]].to_csv(out/"partitions.csv", index=False)
    mean = summary.groupby(["backend", "method", "budget"]).gain.mean()
    methods = {m: NAMES[m] for m in ("h2", "random_ensemble")}
    rows = [(b, m) for b in BACKBONES for m in methods]
    _partition_gain_figure(extra/"partitions_gain.pdf", mean, methods)
    table = mean.unstack("budget").reindex(pd.MultiIndex.from_tuples(rows))
    table.index = [f"{BACKBONES[b][0]}, {methods[m]}" for b, m in rows]
    table.columns = [f"{b} partition{'s' if b > 1 else ''}" for b in table.columns]
    table.index.name = "Backbone, groups"
    body = _part("Number of partitions",
           "Each partition is one k-medoids run of the Soft-DTW clustering (a different seed) or one random permutation of "
           "its labels; the forecasts of the first 1, 3, 5 or 10 partitions are averaged. Gain (%) = 100·(1 − MAE / "
           "MAE_Individual), test split, averaged over the five datasets (a mean of percentages, not a pooled MAE).",
           "## Gain over Individual (%) by number of averaged partitions, mean over datasets", _md_table(table),
           "[Incremental gain figure](../appendix/partitions_gain.pdf) and [per-cell values](partitions.csv).",
           "**Reading.** One partition already gives most of the gain and three to five give nearly all of it; only "
           "random groups with Moirai 1.1 keep improving up to ten.")

    more = _part("Number of partitions",
                 "[Partition gains](partitions_gain.pdf). Bars show successive changes in mean test gain as the "
                 "ensemble grows from 1 to 3, 3 to 5, and 5 to 10 partitions.")


    return body, more


# --- 2. context: partition stability ------------------------------------------------------------------------------------------

@_paper_style
def _stability_figure(path, frame):
    fig, ax = plt.subplots(figsize=(WIDE, 2.5), layout="constrained")
    for backend, (name, colour) in BACKBONES.items():
        part = frame[frame.backend == backend]
        featured = backend == "moirai11"
        ax.scatter(part.seeds, part.advantage, marker=BACKBONE_MARKERS[backend],
                   facecolor=colour if featured else "white", edgecolor=colour if featured else NEUTRAL,
                   linewidth=0.9, s=23, zorder=4 if featured else 3, label=name)
        if featured:
            for row in part.nlargest(2, "advantage").itertuples():
                ax.annotate(DATASETS[row.dataset], (row.seeds, row.advantage), xytext=(-6, 0),
                            textcoords="offset points", ha="right", va="center", color=colour, fontsize=8)
    _reference(ax)
    ax.set_xlim(0, 1.04)
    ax.set_xlabel("Adjusted Rand index between Soft-DTW seeds")
    ax.set_ylabel("Gain over random groups (pp)")
    _style(ax, grid="y")
    ax.legend(loc="upper left", ncols=2, columnspacing=0.9)
    _save(fig, path)


def stability(data, main, out, extra):
    ari = _stability(main)
    gain = data.pivot_table(index=["dataset", "backend"], columns="method", values="gain")
    frame = ari.pivot_table(index=["dataset", "backend"], columns="comparison", values="ari").join(
        (gain.h2 - gain.random_ensemble).rename("advantage")).reset_index()
    frame.to_csv(out/"stability.csv", index=False)
    _stability_figure(extra/"stability.pdf", frame)
    comparisons = {"seeds": "Between seeds (same origin)", "previous_origin": "Between consecutive origins"}
    table = ari.pivot_table(index="dataset", columns="comparison", values="ari", aggfunc="mean")
    table = table.reindex(index=list(DATASETS), columns=list(comparisons)).rename(index=DATASETS, columns=comparisons)
    table["Soft-DTW − random groups (points, mean)"] = frame.groupby("dataset").advantage.mean().reindex(list(DATASETS)).to_numpy()
    table.index.name = "Dataset"
    body = _part("Partition stability",
           "Adjusted Rand Index (ARI) between the Soft-DTW partitions of two seeds at the same origin, and between the "
           "partitions of consecutive test origins (same seed); 1 = identical groups, 0 = agreement expected by chance "
           "(random groups ≈ 0). ARI depends on the backbone only through K. The advantage is the gain of the Soft-DTW "
           "groups minus that of random groups of the same sizes.",
           "## Stability (ARI, mean over backbones) and advantage over random groups", _md_table(table, 2, signed=False),
           "[Stability figure](../appendix/stability.pdf) and [per-cell values](stability.csv).",
           "**Reading.** Unstable clustering does not explain why similarity fails to beat random groups: the Dominick's "
           "groups are stable and have no advantage. The mean advantage on Online Retail and Historical comes mostly from "
           "Moirai 1.1.")
    more = _part("Partition stability",
                 "[Stability and accuracy](stability.pdf). Each point is a dataset × backbone cell. The two labels "
                 "identify the largest Soft-DTW gains over random groups for Moirai 1.1.")
    return body, more


# --- 4. combination: product-level risk ---------------------------------------------------------------------------------------

RISK_METHODS = {m: NAMES[m].split(" (")[0] for m in
                ("random_ensemble", "h2", "global_context", "mix_fixed", "mix_activity")}
BANDS = {"much_worse": ">10% higher", "worse": "1–10% higher", "same": "Within ±1%",
         "better": "1–10% lower", "much_better": ">10% lower"}


def _risk(main):
    """Per cell and method: share of products in each band of the symmetric relative change of their test MAE,
    (m − ind) / ((m + ind)/2), and the sums of improvements and worsenings in % of the Individual MAE."""
    rows = []
    for path in sorted(main.glob("*/*/10/per_sku_test.parquet")):
        sku = pd.read_parquet(path)
        sku = sku[sku.observed_targets > 0]
        total = sku.individual.sum()
        for method in RISK_METHODS:
            change = np.divide(sku[method] - sku.individual, (sku[method] + sku.individual)/2,
                               out=np.zeros(len(sku)), where=(sku[method] + sku.individual) > 0)
            difference = sku.individual - sku[method]
            rows.append(dict(dataset=path.parent.parent.name, backend=path.parent.parent.parent.name, method=method,
                             much_worse=100*(change > 0.10).mean(), worse=100*((change > 0.01) & (change <= 0.10)).mean(),
                             same=100*(change.abs() <= 0.01).mean(), better=100*((change < -0.01) & (change >= -0.10)).mean(),
                             much_better=100*(change < -0.10).mean(),
                             improvement=100*difference.clip(lower=0).sum()/total,
                             worsening=100*(-difference).clip(lower=0).sum()/total))
    return pd.DataFrame(rows)


@_paper_style
def _product_risk_figure(path, mean):
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.4), sharex=True, sharey=True, layout="constrained")
    levels = np.arange(len(mean))[::-1]
    for index, (ax, band, mild, colour, label) in enumerate(zip(
        axes, ("much_worse", "much_better"), ("worse", "better"), (LOSS, ACCENT), ("MAE increases", "MAE decreases")
    )):
        severe = mean[band]
        any_change = severe + mean[mild]
        ax.hlines(levels, severe, any_change, color=colour, alpha=0.5, lw=1.3)
        ax.scatter(severe, levels, s=23, facecolor="white", edgecolor=colour, lw=0.9, zorder=3)
        ax.scatter(any_change, levels, s=23, color=colour, zorder=3)
        ax.set_title(f"({chr(97 + index)})  {label}", loc="left", color=colour)
        _horizontal(ax)
    axes[0].set(yticks=levels, yticklabels=list(RISK_METHODS.values()), xlim=(0, 50))
    fig.supxlabel("Mean share of products (%)", fontsize=8)
    _legend(fig, [
        Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=4, label="Change >10%"),
        Line2D([], [], marker="o", ls="", color=MUTED, ms=4, label="Change >1%"),
    ], 2, location="outside upper center")
    _save(fig, path)


def product_risk(main, out):
    risk = _risk(main)
    risk.to_csv(out/"risk.csv", index=False)
    mean = risk.groupby("method")[list(BANDS) + ["improvement", "worsening"]].mean().reindex(list(RISK_METHODS))
    _product_risk_figure(out/"risk.pdf", mean)
    table = mean.copy()
    table.columns = [BANDS.get(c, c) for c in table.columns]
    table = table.rename(columns={"improvement": "Sum of improvements (% of Individual MAE)",
                                  "worsening": "Sum of worsenings (% of Individual MAE)"})
    table = table.rename(index={k: v.replace("\n", " ") for k, v in RISK_METHODS.items()})
    table.index.name = "Method"
    return _part("Product-level risk",
           "For each product, the change of its test MAE relative to Individual is measured symmetrically, "
           "(MAE_method − MAE_Individual) / mean of the two (zero when both are zero), so products with a near-zero MAE "
           "do not produce infinite changes. Products are counted in five bands and the shares are averaged over the 20 "
           "dataset × backbone cells. The sums of improvements and worsenings are the total MAE decrease of the products "
           "that improve and the total increase of those that get worse, in % of the Individual MAE; their difference "
           "is the gain.",
           "## Share of products by change of MAE (%), mean over the 20 cells", _md_table(table, 1, signed=False),
           "[Product risk figure](risk.pdf). The left panel shows shares with higher MAE and the right panel shares "
           "with lower MAE. Each panel shows two thresholds for the symmetric change from Individual, with the same "
           "scale across panels. [Per-cell values](risk.csv).",
           "**Reading.** Protecting the average does not protect every product: with one weight about a third of the "
           "products still get worse by more than 1%, against about 43% with the groups alone.")


# --- 4. combination: gate ablation -----------------------------------------------------------------------------------------------

GATES = {"mix_half": "Equal Transfer\n(w = 0.5, nothing fitted)",
         "fixed_decay_transfer": "Fixed-decay gate\n(per-product weight, one shared decay)",
         "volume_transfer": "Volume-only gate\n(per-product weight, one feature)",
         "mix_activity": "Activity-Weighted Transfer\n(per-product weight, four features)"}


def _friedman(mae, methods):
    """Friedman test over cells (rows) and Nemenyi critical difference; rank 1 = lowest MAE in a cell."""
    from scipy.stats import friedmanchisquare, studentized_range
    table = mae[list(methods)].dropna()
    ranks = table.rank(axis=1, method="average").mean().sort_values()
    k, n = table.shape[1], table.shape[0]
    statistic, p = friedmanchisquare(*[table[m] for m in table.columns])
    cd = studentized_range.ppf(0.95, k, np.inf)/np.sqrt(2)*np.sqrt(k*(k + 1)/(6*n))
    return ranks, cd, statistic, p, n


def _cliques(ranks, cd):
    """Maximal runs of consecutive methods (sorted by rank) whose rank range is below the critical difference."""
    values, out = ranks.to_numpy(), []
    for i in range(len(values)):
        j = i
        while j + 1 < len(values) and values[j + 1] - values[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in out):
            out.append((i, j))
    return out



def _rank_tables(ranks, cd, labels):
    table = ranks.rename(index=labels).to_frame("Average rank")
    table.index.name = "Method"
    groups = [" · ".join(table.index[i:j + 1]) for i, j in _cliques(ranks, cd)]
    blocks = [_md_table(table, 2, signed=False)]
    if groups:
        blocks += ["Each row below lists a maximal set with a rank span below the Nemenyi critical difference.",
                   "\n".join(f"- {group}" for group in groups)]
    return blocks


def _cell_mae(data):
    return data.pivot_table(index=["dataset", "backend"], columns="method", values="sku_mae")


TRANSFER_VARIANTS = {"individual": "Individual", "h2": "Soft-DTW groups alone", "mix_half": "Equal Transfer (w = 0.5)",
                     "random_global_transfer": "One weight, random groups", "mix_fixed": "One weight (Global Transfer)",
                     "fixed_decay_transfer": "Fixed-decay gate", "volume_transfer": "Volume-only gate",
                     "mix_activity": "Activity-Weighted Transfer"}


def gate(data, out, extra):
    reference = _cells(data, "mix_fixed")
    differences = {m: _cells(data, m) - reference for m in GATES}
    pd.concat({NAMES[m]: _readable(d) for m, d in differences.items()}, names=["Gate"]).to_csv(out/"gate.csv")
    ranks, cd, statistic, p, n = _friedman(_cell_mae(data), TRANSFER_VARIANTS)
    ranks.rename(index=TRANSFER_VARIANTS).rename("average rank").to_csv(extra/"gate_ranks.csv")
    table = pd.DataFrame({NAMES[m]: {**{BACKBONES[b][0]: f"{d[b].mean():+.2f} ({int((d[b] > 0).sum())}/5)" for b in BACKBONES},
                                     "Worst dataset × backbone": f"{d.min().min():+.2f}"} for m, d in differences.items()}).T
    table.index.name = "Gate − Global Transfer"
    body = _part("Gate ablation",
           "All variants combine Individual with the same groups, ŷ = (1 − w)·ŷ_Individual + w·ŷ_groups. Equal Transfer "
           "fixes w = 0.5; one weight (Global Transfer) fits a single w per dataset × backbone on validation, on the "
           "Soft-DTW or on random groups. The gates give each product its own weight w = sigmoid(β₀ + βᵀz) from past "
           "sales: the volume-only gate uses the historical log volume alone; the fixed-decay gate uses the four "
           "activity features with one decay shared by all products; in Activity-Weighted Transfer the decay adapts to "
           "each product's sales frequency. Decays and penalties are selected on later validation origins.",
           "## Difference with one weight (points): mean over the five datasets (datasets where the variant wins)",
           _md_table(table),
           "Ranks: `appendix`. Per-dataset values: `gate.csv`.",
           "**Reading.** The per-product gate was a hypothesis, and it is not confirmed: no gate improves consistently on "
           "one weight, and the gates with volume or adaptive decay lose five to six points in their worst cell.")
    more = _part("Gate ablation: average ranks",
                 f"Methods are ranked by test MAE within each of the {n} dataset × backbone cells (rank 1 is lowest MAE). "
                 f"Friedman χ² = {statistic:.1f}, p = {p:.2g}. The Nemenyi critical difference at 0.05 is {cd:.2f}. "
                 "These statistics are exploratory. [Source ranks](gate_ranks.csv).",
                 *_rank_tables(ranks, cd, TRANSFER_VARIANTS))
    return body, more


# --- appendix: exploratory statistics -------------------------------------------------------------------------------------

def _wilcoxon(pairs):
    """Paired two-sided Wilcoxon signed-rank test on log(MAE_a / MAE_b) over cells; zero differences are dropped."""
    from scipy.stats import wilcoxon
    ratio = np.log(pairs.a/pairs.b)
    nonzero = ratio[np.abs(ratio) > 1e-12]
    result = wilcoxon(nonzero) if len(nonzero) else None
    gain = 100*(1 - pairs.a/pairs.b)
    return dict(cells=len(pairs), median_gain=gain.median(), mean_gain=gain.mean(),
                wins=f"{int((gain > 0).sum())}/{len(pairs)}", W=result.statistic if result else np.nan,
                p=result.pvalue if result else np.nan)


CD_METHODS = {"individual": "Individual", "moving_median": "Moving median", "global_context": "Global Context",
              "random_ensemble": "Random groups", "h2": "Soft-DTW groups", "level_ensemble": "Activity-level groups",
              "diverse_ensemble": "Diverse groups", "mix_fixed": "Global Transfer", "mix_activity": "Activity-Weighted Transfer"}


def statistics(data, main, out):
    """Wilcoxon signed-rank tests on the mean MAE of each cell for the contrasts of each section; Holm within each family."""
    mae = data.set_index(["dataset", "backend", "method"]).sku_mae
    def methods(a, b):
        return pd.DataFrame({"a": mae.xs(a, level="method"), "b": mae.xs(b, level="method")}).dropna()
    budget = pd.read_csv(main/"batch_summary.csv")
    budget = budget[(budget.split == "test") & (budget.method == "h2")].set_index(["dataset", "backend", "budget"]).sku_mae
    def budgets(a, b):
        return pd.DataFrame({"a": budget.xs(a, level="budget"), "b": budget.xs(b, level="budget")})
    ablation = _ablation(main)
    ablation = ablation[(ablation.split == "test") & (ablation.population == "all")].set_index(["dataset", "backend", "strategy"]).mae
    def strategy(a):
        return pd.DataFrame({"a": ablation.xs(a, level="strategy"), "b": ablation.xs("all_grouped", level="strategy")})
    families = {
        "Composition": {"Random groups vs Individual": methods("random_ensemble", "individual"),
                        "Soft-DTW vs random groups": methods("h2", "random_ensemble"),
                        "Activity-level vs random groups": methods("level_ensemble", "random_ensemble"),
                        "Diverse vs random groups": methods("diverse_ensemble", "random_ensemble")},
        "Size": {"Global Context vs random groups": methods("global_context", "random_ensemble")},
        "Combination": {"Global Transfer vs Soft-DTW groups alone": methods("mix_fixed", "h2"),
                           "Global Transfer vs Individual": methods("mix_fixed", "individual")},
        "Strategies (vs all grouped, 12 cells)": {STRATEGY_LABELS[s].replace("\n", " "): strategy(s) for s in
                                                     ("inactive_individual", "inactive_separate", "intermittent_individual",
                                                      "intermittent_separate")},
        "Partitions (Soft-DTW groups)": {"10 vs 1 partition": budgets(10, 1), "10 vs 5 partitions": budgets(10, 5)},
        "Gate (vs one weight)": {NAMES[m]: methods(m, "mix_fixed") for m in GATES},
    }
    rows = []
    for family, contrasts in families.items():
        part = [dict(family=family, contrast=label, **_wilcoxon(pairs)) for label, pairs in contrasts.items()]
        p = np.array([r["p"] for r in part])
        order = np.argsort(p)
        adjusted = np.empty(len(p))
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(p) - rank)*p[i]))
            adjusted[i] = running
        for r, a in zip(part, adjusted):
            r["p_holm"] = a
        rows += part
    table = pd.DataFrame(rows)
    table.to_csv(out/"wilcoxon.csv", index=False)
    ranks, cd, statistic, p_friedman, n = _friedman(_cell_mae(data), CD_METHODS)
    ranks.rename(index=CD_METHODS).rename("average rank").to_csv(out/"ranks.csv")
    shown = table.assign(**{
        "Median gain (%)": table.median_gain, "Mean gain (%)": table.mean_gain,
        "W": table.W.map(lambda v: f"{v:.0f}"), "p": table.p.map(lambda v: f"{v:.3f}"),
        "p (Holm)": table.p_holm.map(lambda v: f"{v:.3f}" + (" *" if v < 0.05 else ""))})
    shown["Contrast (A vs B)"] = shown.family + ": " + shown.contrast
    shown = shown.set_index("Contrast (A vs B)")[["cells", "Median gain (%)", "Mean gain (%)", "wins", "W", "p", "p (Holm)"]]
    shown.columns = ["Cells", "Median gain of A over B (%)", "Mean gain of A over B (%)", "Cells where A wins", "W", "p", "p (Holm)"]
    shown["Cells"] = shown["Cells"].astype(str)
    return _part("Exploratory tests on the mean MAE of each cell",
           "Ranks and tests are descriptive support only: the conclusions of the five sections do not rest on these p-values.",
           "## Average ranks and critical difference",
           f"The main methods are ranked by test MAE within each of the {n} dataset × backbone cells (rank 1 = lowest "
           f"MAE; ties share the average rank). Friedman χ² = {statistic:.1f}, p = {p_friedman:.2g}. Nemenyi critical "
           f"difference at 0.05 is {cd:.2f}. Seasonal naive placed last in every cell and was excluded from ranking. "
           "Ranks depend on the set of methods compared. [Source ranks](ranks.csv).",
           *_rank_tables(ranks, cd, CD_METHODS),
           "## Pairwise contrasts: Wilcoxon signed-rank tests",
           "Each test compares two methods over the dataset × backbone cells (20, or 12 for the strategies), using the "
           "mean MAE of each cell on the test split. Because MAE scales differ by a factor of 40 between datasets, the "
           "paired two-sided Wilcoxon signed-rank test is applied to log(MAE_A / MAE_B), which is scale-free; cells "
           "with identical MAE are dropped from the ranking. Gain of A over B = 100·(1 − MAE_A / MAE_B). p-values are "
           "Holm-adjusted within each family (* : below 0.05). Caveats: the four backbones of a dataset share its "
           "data, so the cells are not fully independent; with five datasets per backbone no per-backbone test can "
           "reach 0.05; the test periods had been inspected in earlier protocol versions, so the tests are exploratory.",
           _md_table(shown),
           "[Pairwise test results](wilcoxon.csv).")


# --- 5. efficiency: cost ----------------------------------------------------------------------------------------------

def _costs(main, root):
    """Per study: inference wall time per origin of each evaluated forecast (validation and test origins, CUDA
    synchronised) at the selected K, the CPU time to form the Soft-DTW groups, and peak GPU memory."""
    import json
    rows = []
    for path in sorted(main.glob("*/*/stage_timings.csv")):
        backend, dataset = path.parent.parent.name, path.parent.name
        k = json.loads((path.parent/"cluster_selection.json").read_text())["K"]
        t = pd.read_csv(path)
        inference = t[t.stage == "inference"].copy()
        parts = inference.artifact.str.split("/", expand=True)
        inference = inference.assign(kind=parts[1], k=parts[2].astype(int), seed=parts[3].astype(int), cut=parts[4].astype(int))
        origins = inference[inference.kind == "individual"].cut.nunique()
        # With no inactive product (Food Demand) grouping all products equals grouping the active ones, and the
        # forecasts were stored once under the "active" scope.
        scope, suffix = ("all", "_all") if (inference.kind == "softdtw-all").any() else ("active", "")
        def one(kind, groups=None):
            sel = inference[(inference.kind == kind) & ((inference.k == groups) if groups else True)]
            if sel.empty:
                raise ValueError(f"No inference timings for {kind} in {path}")
            return sel.wall_seconds.sum()/origins/sel.seed.nunique(), sel.peak_cuda_allocated_bytes.max()/2**30
        individual, individual_memory = one("individual")
        soft, soft_memory = one(f"softdtw-{scope}", k)
        random, _ = one(f"random_context-{scope}", k)
        glob, glob_memory = one("global_context")
        medoids = t[(t.stage == "clustering") & t.artifact.str.contains(fr"/softdtw_k{k}_\d+{suffix}\.json")]
        medoids = medoids.wall_seconds.sum()/origins/medoids.seed.nunique()
        cuts = set(inference.cut)
        matrix = [json.loads(f.read_text()) for f in (root/"results/cache/softdtw"/dataset).glob("*.json")]
        matrix = np.mean([m["wall_seconds"] for m in matrix if m["cutoff"] in cuts])
        rows.append(dict(dataset=dataset, backend=backend, K=k, origins=origins, individual=individual,
                         h2=10*(soft + medoids) + matrix, random_ensemble=10*random,
                         mix_fixed=individual + 10*(soft + medoids) + matrix,
                         mix_activity=individual + 10*(soft + medoids) + matrix, global_context=glob,
                         grouping_cpu=10*medoids + matrix, memory_individual=individual_memory,
                         memory_groups=soft_memory, memory_global=glob_memory))
    return pd.DataFrame(rows)


COST_METHODS = {"individual": "Individual", "h2": "Soft-DTW groups (10 partitions)", "random_ensemble": "Random groups (10 partitions)",
                "mix_fixed": "Global Transfer (Individual + Soft-DTW groups)",
                "mix_activity": "Activity-Weighted Transfer (Individual + Soft-DTW groups)",
                "global_context": "Global Context (all products)"}

TRADEOFF_MARKERS = {
    "h2": ("o", True, "Soft-DTW groups"),
    "random_ensemble": ("^", True, "Random groups"),
    "mix_fixed": ("s", True, "Global Transfer"),
    "mix_activity": ("D", False, "Activity-Weighted Transfer"),
    "global_context": ("X", True, "Global Context"),
}


@_paper_style
def _cost_tradeoff_figure(path, relative, mean_gain):
    """Focus each panel on the range of runtimes relevant to its methods."""
    fig, (single, grouped) = plt.subplots(
        1, 2, figsize=(WIDE, 2.92), sharey=True, gridspec_kw={"width_ratios": [0.9, 1.1]}, layout="constrained")
    methods = [m for m in TRADEOFF_MARKERS if m != "global_context"]
    for backend, (_, colour) in BACKBONES.items():
        for method, (marker, filled, _) in TRADEOFF_MARKERS.items():
            ax = single if method == "global_context" else grouped
            ax.scatter(relative[method][backend], mean_gain[method][backend], s=25 if filled else 42,
                       marker=marker, facecolor=colour if filled else "none", edgecolor=colour, lw=0.85,
                       zorder=4 if filled else 3)
    single.scatter(1, 0, marker="+", color=INK, s=35, lw=1.0, zorder=5)
    single.annotate("Individual", (1, 0), xytext=(4, -5), textcoords="offset points", va="top", fontsize=7.5)
    _reference(single, horizontal=False, value=1)
    for index, (ax, label) in enumerate(zip((single, grouped), ("Global Context", "Groups and transfers"))):
        _reference(ax)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.set_title(f"({chr(97 + index)})  {label}", loc="left")
        ax.set_xlabel("Wall time vs Individual")
        _style(ax, grid="y")
    for ax in (single, grouped):
        lo, hi = ax.get_xlim()
        ticks = 2.0**np.arange(np.ceil(np.log2(lo)), np.floor(np.log2(hi)) + 1)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    single.set_ylabel("Mean test MAE gain (%)")
    colours = [Line2D([], [], marker="s", ls="", color=colour, ms=4, label=name)
               for name, colour in BACKBONES.values()]
    _legend(fig, colours, 4, location="outside upper center")
    handles = []
    for method in methods:
        marker, filled, label = TRADEOFF_MARKERS[method]
        handles.append(Line2D([], [], marker=marker, ls="", mfc=INK if filled else "none",
                              mec=INK, ms=4.5, label=label))
    _legend(fig, handles, 2)
    _save(fig, path)


def cost(data, main, root, out):
    costs = _costs(main, root)
    costs.to_csv(out/"cost.csv", index=False)
    gain = data.pivot_table(index=["dataset", "backend"], columns="method", values="gain")
    gain["individual"] = 0.0
    cells = costs.set_index(["dataset", "backend"])
    relative = {m: np.exp(np.log(cells[m]/cells.individual).groupby(level="backend").mean()) for m in COST_METHODS}
    mean_gain = {m: gain[m].groupby(level="backend").mean() for m in COST_METHODS}
    _cost_tradeoff_figure(out/"cost_tradeoff.pdf", relative, mean_gain)
    seconds = cells[list(COST_METHODS)].groupby(level="backend").mean().T.reindex(columns=list(BACKBONES))
    seconds = seconds.rename(index=COST_METHODS, columns={k: v[0] for k, v in BACKBONES.items()})
    seconds.index.name = "Inference time per origin (s), mean over datasets"
    ratio = pd.DataFrame(relative).T.reindex(columns=list(BACKBONES)).rename(index=COST_METHODS, columns={k: v[0] for k, v in BACKBONES.items()})
    ratio = ratio.map(lambda v: f"{v:.1f}×")
    ratio.index.name = "Relative to Individual (geometric mean over datasets)"
    memory = cells[["memory_individual", "memory_groups", "memory_global"]].groupby(level="backend").max().T.reindex(columns=list(BACKBONES))
    memory = memory.rename(index={"memory_individual": "Individual", "memory_groups": "Groups (one model call)",
                                  "memory_global": "Global Context"}, columns={k: v[0] for k, v in BACKBONES.items()})
    memory.index.name = "Peak GPU memory (GB), largest dataset"
    body = _part("Accuracy–cost trade-off",
           "Wall-clock time of the model calls per forecast origin, averaged over the validation and test origins and "
           "measured with CUDA synchronisation on one 32 GB GPU; each forecast was computed once and cached. Groups use "
           "the selected K and ten partitions, i.e. ten model calls per origin. Soft-DTW groups also include the CPU time to form them "
           "(the Soft-DTW distance matrix, computed once per origin and shared by the four backbones, and k-medoids). "
           "Random groups need no clustering in practice and are timed by their model calls only. Global Transfer "
           "needs both the Individual and the group forecasts; fitting its weight takes seconds. Moirai's time "
           "includes the CPU sampling of its predictive mixture. Activity-Weighted Transfer uses the same forecasts as "
           "Global Transfer, so its inference cost is the same. The activity-level and diverse groups of experiment E "
           "were not timed separately; their model calls match those of random groups of the same sizes.",
           _md_table(seconds, 2, signed=False), _md_table(ratio), _md_table(memory, 2, signed=False),
           "[Accuracy–cost figure](cost_tradeoff.pdf). Both panels use the same test-gain scale. Their log wall-time "
           "ranges differ. Wall times are geometric mean ratios over datasets. The black plus marks Individual at "
           "1× and 0% gain. [Per-cell timings](cost.csv).",
           "**Reading.** With ten partitions, groups take from about 4 to 25 times the time of Individual. Global Context "
           "is cheaper than Individual on three backbones, but it is the least accurate option for TimesFM 3 and Moirai 1.1.")

    gains = pd.DataFrame(mean_gain).T.reindex(columns=list(BACKBONES)).rename(
        index=COST_METHODS, columns={k: v[0] for k, v in BACKBONES.items()})
    gains.index.name = "Method"
    more = _part("Accuracy by method",
                 "Mean test gain over Individual (%), averaged over datasets.",
                 _md_table(gains), "[Runtime and memory tables](../5_efficiency/REPORT.md).")
    return body, more


# --- appendix: precision ---------------------------------------------------------------------------------------------

def precision(pairs, out, seed=0):
    """Moving-block bootstrap (blocks of two consecutive origins) of three pre-specified contrasts per cell."""
    contrasts = {"random_vs_individual": ("Random groups vs Individual", "random_ensemble", "individual"),
                 "softdtw_vs_random": ("Soft-DTW vs random groups", "h2", "random_ensemble"),
                 "transfer_vs_individual": ("Global Transfer vs Individual", "mix_fixed", "individual")}
    rng = np.random.default_rng(seed)
    rows = []
    for (dataset, backend), p in pairs.items():
        per_origin = {m: e.sum(axis=0) for m, e in p["errors"].items()}
        index = _block_indices(len(p["origins"]), rng)
        base = per_origin["individual"]
        for key, (_, method, reference) in contrasts.items():
            point = 100*(per_origin[reference].sum() - per_origin[method].sum())/base.sum()
            draws = 100*(per_origin[reference][index].sum(axis=1) - per_origin[method][index].sum(axis=1))/base[index].sum(axis=1)
            low, high = np.percentile(draws, [2.5, 97.5])
            rows.append(dict(dataset=dataset, backend=backend, contrast=key, origins=len(p["origins"]),
                             estimate=point, low=low, high=high))
    table = pd.DataFrame(rows)
    table.to_csv(out/"intervals.csv", index=False)
    blocks, count = [], {}
    for key, (label, _, _) in contrasts.items():
        part = table[table.contrast == key]
        cell = part.assign(text=[f"{r.estimate:+.2f} [{r.low:+.2f}; {r.high:+.2f}]" for r in part.itertuples()])
        cell = cell.pivot(index="dataset", columns="backend", values="text").reindex(index=list(DATASETS), columns=list(BACKBONES))
        blocks += [f"## {label} (points of the Individual MAE)", _md_table(_readable(cell, mean=False))]
        count[label] = {"Interval above 0": int((part.low > 0).sum()), "Interval includes 0": int(((part.low <= 0) & (part.high >= 0)).sum()),
                        "Interval below 0": int((part.high < 0).sum())}
    count = pd.DataFrame(count).T
    count.index.name = "Contrast (20 cells)"
    return _part("Precision of three contrasts within each cell",
           "For each origin, the cross-sectional sum of each product's absolute errors (weighted as in the reported "
           "MAE) absorbs the shocks common to all products; summing over origins gives the reported MAE exactly. "
           f"Origins are resampled in moving blocks of two consecutive origins ({DRAWS} draws, seed {seed}), since "
           "neighbouring origins share two of their four targets, and the contrast is recomputed as a ratio of sums. "
           "Intervals are 95% percentile intervals without multiplicity adjustment. The test periods had been "
           "inspected in earlier protocol versions, so the intervals describe the precision of the estimates, not a "
           "confirmation. With five monthly or short-history origins the intervals are wide.",
           "## Summary", _md_table(count, 0, signed=False), *blocks,
           "Per-cell values: `intervals.csv`.")


# --- appendix ----------------------------------------------------------------------------------------------

def _consistency(cells, rows, value):
    """Per dataset: median over backbones with [min; max]; then cells above zero and the worst cell over all 20."""
    out = {}
    for row in rows:
        part = cells[cells.row == row]
        entry = {DATASETS[d]: f"{g[value].median():+.2f} [{g[value].min():+.2f}; {g[value].max():+.2f}]"
                 for d, g in part.groupby("dataset", sort=False)}
        entry = {DATASETS[d]: entry.get(DATASETS[d], "") for d in DATASETS}
        worst = part.loc[part[value].idxmin()]
        entry["Cells > 0"] = f"{int((part[value] > 0).sum())}/{len(part)}"
        entry["Worst cell"] = f"{worst[value]:+.2f} ({BACKBONES[worst.backend][0]}, {DATASETS[worst.dataset]})"
        out[row] = entry
    table = pd.DataFrame(out).T
    table.index.name = "Method"
    return table


def _variance(data):
    cells = data[data.method.isin(BOUNDED)]
    mean = cells.gain.mean()
    total = ((cells.gain - mean)**2).sum()
    def ss(keys):
        return ((cells.groupby(keys).gain.transform("mean") - mean)**2).sum()
    d, b, c = ss("dataset"), ss("backend"), ss("method")
    db, cb = ss(["dataset", "backend"]) - d - b, ss(["method", "backend"]) - c - b
    parts = {"Dataset": d, "Backbone": b, "Dataset × backbone": db, "Grouping criterion": c,
             "Criterion × backbone": cb, "Residual (other criterion interactions)": total - d - b - db - c - cb}
    table = pd.DataFrame({"Share of total sum of squares (%)": {k: 100*v/total for k, v in parts.items()}})
    table.index.name = "Factor"
    return table


def _size_curves(main, validation):
    reference = validation.set_index(["dataset", "backend", "method"]).sku_mae
    rows = []
    for dataset in DATASETS:
        for backend in BACKBONES:
            root = main/backend/dataset
            # K was selected with inactive products forecast alone, so only the others are in the K groups.
            categories = pd.read_csv(root/"adi_categories.csv").query("split == 'validation'")
            count, grouped = categories.products.mean(), (categories.products - categories.inactive).mean()
            selected = pd.read_json(root/"cluster_selection.json", typ="series")["K"]
            base = reference[dataset, backend, "individual"]
            for r in pd.read_csv(root/"K_validation.csv").itertuples():
                rows.append(dict(dataset=dataset, backend=backend, K=r.k, group_size=grouped/r.k, selected=r.k == selected,
                                 gain=100*(1 - r.sku_mae/base)))
            if (dataset, backend, "global_context") in reference:
                rows.append(dict(dataset=dataset, backend=backend, K=1, group_size=count, selected=False,
                                 gain=100*(1 - reference[dataset, backend, "global_context"]/base)))
    return pd.DataFrame(rows)



@_paper_style
def _size_figure(path, curves, *, split="validation"):
    fig, (trend, paired) = plt.subplots(
        1, 2, figsize=(WIDE, 2.65), gridspec_kw={"width_ratios": [0.9, 1.1]}, layout="constrained")
    bounded = curves[curves.K > 1]
    mean = bounded.groupby(["K", "backend"]).gain.mean().unstack()
    groups = mean.index.to_numpy()
    reference = curves[curves.K == 1].set_index(["dataset", "backend"]).gain
    selected = bounded[bounded.selected].set_index(["dataset", "backend"]).gain
    delta = (reference - selected).unstack().reindex(list(DATASETS))
    y = np.arange(len(DATASETS))[::-1]
    for offset, (backend, (_, colour)) in zip(np.linspace(-0.25, 0.25, len(BACKBONES)), BACKBONES.items()):
        marker = BACKBONE_MARKERS[backend]
        trend.plot(groups, mean[backend], color=colour, marker=marker, ms=3.3,
                   linestyle=BACKBONE_LINES[backend], lw=1.05, zorder=3)
        if split == "test":
            global_mean = reference.xs(backend, level="backend").mean()
            trend.scatter(1, global_mean, marker=marker, s=14, color=colour, zorder=3)
        paired.scatter(delta[backend], y + offset, color=colour, marker=marker, s=18,
                       edgecolor="white", linewidth=0.35, zorder=3)
    trend.set_xscale("log", base=2)
    ticks = [1, *groups] if split == "test" else groups
    trend.set_xticks(ticks, [str(k) for k in ticks])
    trend.set_title("(a)  All context sizes" if split == "test" else "(a)  Bounded contexts", loc="left")
    trend.set_xlabel("Number of groups (K)")
    trend.set_ylabel(f"Mean {split} gain (%)")
    _reference(trend)
    _style(trend, grid="y")
    paired.set_title("(b)  One context vs selected K", loc="left")
    paired.set_xlabel("Change in gain (pp)")
    paired.set_yticks(y, list(DATASETS.values()))
    _reference(paired, horizontal=False)
    _horizontal(paired)
    _legend(fig, _backbone_legend(lines=True), 4, location="outside upper center")
    _save(fig, path)


def _stability(main):
    rows = []
    for path in sorted(main.glob("*/*/group_stability.csv")):
        test = pd.read_json(path.parent/"protocol.json", typ="series")["cutoffs"]["test"]
        g = pd.read_csv(path)
        g = g[(g.arm == "softdtw") & g.cutoff.isin(test) & ~((g.comparison == "previous_origin") & (g.cutoff == test[0]))]
        rows.append(g.groupby("comparison").ari_mean.mean().rename("ari").reset_index().assign(
            backend=path.parent.parent.name, dataset=path.parent.name))
    return pd.concat(rows, ignore_index=True)


def _ablation(main):
    rows = [pd.read_csv(p).assign(backend=p.parent.parent.name, dataset=p.parent.name) for p in sorted(main.glob("*/*/strategy_ablation.csv"))]
    ablation = pd.concat(rows, ignore_index=True)
    ablation = ablation[(ablation.arm == "softdtw") & (ablation.strategy != "individual")]
    return ablation.assign(gain=100*(1 - ablation.relative_mae))


def _per_origin(main, criteria):
    """Test MAE of every method at each origin (ten partitions)."""
    rows = [pd.read_csv(p).assign(dataset=p.parent.parent.name, backend=p.parent.parent.parent.name)
            for batch in (main, criteria) for p in sorted(batch.glob("*/*/10/per_origin.csv"))]
    table = pd.concat(rows, ignore_index=True)
    table = table[(table.split == "test") & (table.budget == 10)].drop_duplicates(["dataset", "backend", "cutoff", "method"])
    return table[["dataset", "backend", "cutoff", "method", "sku_mae", "scored_skus"]]


def details(data, validation, main, criteria, pairs, contributions, out):
    """Detailed tables of sections 1, 3 and 4."""
    cells = data[data.method.isin(MAIN_TABLE)].assign(row=lambda d: d.method)
    cells[["dataset", "backend", "method", "sku_mae", "individual_mae", "gain"]].to_csv(out/"gain_per_cell.csv", index=False)
    _per_origin(main, criteria).to_csv(out/"per_origin.csv", index=False)
    overall = _part("Summary of the main methods",
               "Gain over Individual (%): median over the four backbones [min; max], cells above zero and worst cell "
               "over the 20 dataset × backbone cells.",
               _md_table(_consistency(cells, MAIN_TABLE, "gain").rename(index=NAMES)),
               "## Variance of the gain of the four bounded groupings (random, Soft-DTW, activity level, diverse) over "
               "the 20 cells (80 values, balanced design, descriptive)", _md_table(_variance(data), 1, signed=False),
               *[b for m in ("moving_median", "seasonal_naive") for b in
                 (f"## {NAMES[m]}: gain over Individual (%)", _md_table(_readable(_cells(data, m))))],
               "Test MAE of every method at each origin: `per_origin.csv`.")

    relative = []
    for name, label in CATEGORIES.items():
        part = contributions[contributions.category == name]
        if part.empty or name == "undefined":
            continue
        table = part.pivot_table(index="method", columns="dataset", values="relative", aggfunc="median")
        table = table.reindex(index=["h2", "global_context", "mix_activity"], columns=[d for d in DATASETS if d in set(part.dataset)])
        table = table.rename(index=NAMES, columns=DATASETS)
        table.index.name = "Method"
        relative += [f"## {label} products", _md_table(table)]
    demand = _part("Relative gain within each demand category",
               "Relative gain within each ADI category (%, median over backbones). Inactive products have a near-zero "
               "Individual MAE, so their relative changes are large but negligible in absolute terms.", *relative)

    methods = ["h2", "random_global_transfer", "mix_fixed", "mix_activity"]
    both = pd.concat([validation.assign(split="validation"), data.assign(split="test")])
    both = both[both.method.isin(methods)]
    both[["dataset", "backend", "method", "split", "gain"]].to_csv(out/"validation_vs_test_per_cell.csv", index=False)
    vt = both.pivot_table(index=["dataset", "method"], columns="split", values="gain", aggfunc="median")
    vt = vt.reindex(pd.MultiIndex.from_product([list(DATASETS), methods]))[["validation", "test"]]
    vt.index = [f"{DATASETS[d]}, {NAMES[m]}" for d, m in vt.index]
    vt.columns = ["Validation", "Test"]
    vt.index.name = "Dataset, method"
    weights = []
    for (dataset, backend), p in pairs.items():
        for name in CATEGORIES:
            mask = (p["category"] == name) & np.isfinite(p["gate"])
            if mask.any():
                weights.append(dict(dataset=dataset, backend=backend, category=name, median=np.median(p["gate"][mask]),
                                    q10=np.percentile(p["gate"][mask], 10), q90=np.percentile(p["gate"][mask], 90)))
    weights = pd.DataFrame(weights)
    weights.to_csv(out/"gate_weights_per_cell.csv", index=False)
    fixed = {(path.parent.parent.name, path.parent.parent.parent.name): pd.read_json(path, typ="series")["fixed"]["weight"]
             for path in main.glob("*/*/10/selection.json")}
    w = weights.pivot_table(index=["dataset", "backend"], columns="category", values="median")
    w = w.reindex(columns=[c for c in ("regular", "intermittent", "inactive") if c in w.columns])
    w.insert(0, "global", [fixed[i] for i in w.index])
    w = w.reindex(pd.MultiIndex.from_product([list(DATASETS), list(BACKBONES)]))
    w.index = [f"{DATASETS[d]}, {BACKBONES[b][0]}" for d, b in w.index]
    w.columns = ["Global Transfer"] + [f"Activity-Weighted, {c}" for c in w.columns[1:]]
    w.index.name = "Cell"
    differences = []
    for label, (a, b) in {"Global Transfer: Soft-DTW − random groups": ("mix_fixed", "random_global_transfer"),
                          "Activity-Weighted − Global Transfer": ("mix_activity", "mix_fixed")}.items():
        differences += [f"## {label} (points)", _md_table(_readable(_difference(data, a, b)))]
    others = [m for m in data.method.unique() if m not in NAMES]
    other = data[data.method.isin(others)].pivot_table(index="method", columns="dataset", values="gain", aggfunc="median")
    other = other.reindex(columns=list(DATASETS)).rename(columns=DATASETS).sort_index()
    other.index.name = "Method key (docs/NAMING.md)"
    data[data.method.isin(others)][["dataset", "backend", "method", "gain"]].to_csv(out/"controls_per_cell.csv", index=False)
    transfer = _part("Weights, validation and remaining controls", *differences,
                     "## Validation and test gain (%, median over backbones)", _md_table(vt),
                     "## Weights (0 = Individual, 1 = groups)",
                     "Global Transfer weight fitted on validation, and median Activity-Weighted weight per ADI category on "
                     "the test origins (recovered exactly from the stored forecasts).", _md_table(w, 2, signed=False),
                     "## Remaining controls: gain over Individual (%, median over backbones)",
                     "Single partitions (`softdtw`, `random_context`, `*_context`) and the remaining transfers of the "
                     "random, activity-level and diverse groups.", _md_table(other))
    return overall, demand, transfer


SECTIONS = {"1_effectiveness": ("Effectiveness of Cross-Series Context",
                                "Is forecasting series jointly better than forecasting them individually?"),
            "2_context": ("Impact of Context Size and Composition",
                          "Does it matter which series are grouped, or how many?"),
            "3_demand": ("Influence of Demand Characteristics", "Which types of products benefit from context?"),
            "4_combination": ("Combining Individual and Contextual Forecasts",
                              "Can the benefits of context be used without taking all of its risk?"),
            "5_efficiency": ("Computational Efficiency", "Do the gains justify the additional computation?")}


def run_report(root, main, criteria, output):
    main, criteria, output = (root/p for p in (main, criteria, output))
    folders = {name: output/name for name in SECTIONS}
    extra = output/"appendix"
    for folder in (*folders.values(), extra):
        folder.mkdir(parents=True, exist_ok=True)
    one, two, three, four, five = folders.values()
    data = load(main, criteria)
    validation = load(main, criteria, "validation")
    pairs = pair_errors(main, data)

    composition = grouping(data, two)
    test_sweep = None
    if main.resolve() == (root/"results/runs/v10/main").resolve():
        candidates = (
            root/"results/runs/v10_context_size_test/gain_by_k_test.csv",
            root/"results/analysis/2_context/gain_by_k_test.csv",
        )
        test_sweep = next((path for path in candidates if path.is_file()), None)
    sizes, sizes_more = size(data, validation, main, two, test_sweep)
    stable, stable_more = stability(data, main, two, extra)
    category, contributions = products(main, pairs, three)
    treatment = strategies(main, three)
    gates, gates_more = gate(data, four, extra)
    partition, partition_more = partitions(main, five, extra)
    costs, costs_more = cost(data, main, root, five)
    overall, demand, transfer = details(data, validation, main, criteria, pairs, contributions, extra)

    body = {"1_effectiveness": effectiveness(data, one), "2_context": composition + sizes + stable,
            "3_demand": category + treatment,
            "4_combination": combination(data, main, four) + product_risk(main, four) + gates,
            "5_efficiency": partition + costs}
    more = {"1_effectiveness": overall, "2_context": sizes_more + stable_more, "3_demand": demand,
            "4_combination": transfer + gates_more, "5_efficiency": partition_more + costs_more}
    for name, (title, question) in SECTIONS.items():
        _write(folders[name], f"{name[0]}. {title}", f"**Question:** {question}", *body[name])
    blocks = []
    for name, (title, _) in SECTIONS.items():
        blocks += _part(f"A{name[0]}. {title}", *more[name])
    _write(extra, "Appendix", *blocks, *_part("A6. Exploratory statistics", *statistics(data, main, extra), *precision(pairs, extra)))
    retired = {two: ("grouping.pdf",), three: ("products.pdf",),
               extra: ("cd.pdf", "cost.pdf", "gate.pdf", "partitions.pdf", "size.pdf", "strategies.pdf")}
    if test_sweep is None:
        retired[two] += ("group_size.pdf", "gain_by_k_test.csv")
    for folder, names in retired.items():
        for name in names:
            (folder/name).unlink(missing_ok=True)
    return output
