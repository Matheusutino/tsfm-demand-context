import re

import pytest

pytest.importorskip("matplotlib")

from demand_forecasting.experiment import ROOT
from demand_forecasting.report import run_report

MAIN = "results/runs/v10/main"


@pytest.mark.skipif(not (ROOT/MAIN/"batch_summary.csv").exists(), reason="Completed v10 batch not available locally")
def test_report_writes_the_article_sections(tmp_path):
    retired = [
        "2_context/grouping.pdf", "3_demand/products.pdf", "appendix/size.pdf", "appendix/strategies.pdf", "appendix/gate.pdf",
        "appendix/partitions.pdf", "appendix/cost.pdf", "appendix/cd.pdf",
    ]
    for relative in retired:
        old = tmp_path/relative
        old.parent.mkdir(parents=True, exist_ok=True)
        old.touch()
    out = run_report(ROOT, MAIN, "results/runs/v10/criteria", tmp_path)
    expected = {
        "1_effectiveness": {"effectiveness.pdf", "overall.csv"},
        "2_context": {"grouping.csv", "group_size_validation.pdf", "gain_by_k.csv", "stability.csv"},
        "3_demand": {"contribution.csv", "contribution_summary.csv", "strategies.csv"},
        "4_combination": {"combination.pdf", "combination.csv", "risk.pdf", "risk.csv", "gate.csv"},
        "5_efficiency": {"cost_tradeoff.pdf", "cost.csv", "partitions.csv"},
        "appendix": {"stability.pdf", "partitions_gain.pdf", "gain_per_cell.csv", "per_origin.csv",
                     "validation_vs_test_per_cell.csv", "gate_weights_per_cell.csv", "controls_per_cell.csv",
                     "gate_ranks.csv", "ranks.csv", "wilcoxon.csv", "intervals.csv"},
    }
    sweep = ROOT/"results/runs/v10_context_size_test/gain_by_k_test.csv"
    if not sweep.exists():
        sweep = ROOT/"results/analysis/2_context/gain_by_k_test.csv"
    context = out/"2_context"
    if sweep.exists():
        expected["2_context"].update({"group_size.pdf", "gain_by_k_test.csv"})
        assert (context/"gain_by_k_test.csv").read_bytes() == sweep.read_bytes()
        assert "[Test context-size figure](group_size.pdf)" in (context/"REPORT.md").read_text()
    assert {p.name for p in out.iterdir()} == set(expected)
    for part, files in expected.items():
        assert {p.name for p in (out/part).iterdir()} == files | {"REPORT.md"}
    titles = set()
    linked_pdfs = set()
    for part in expected:
        report = out/part/"REPORT.md"
        content = report.read_text()
        titles.add(content.splitlines()[0])
        for link in re.findall(r"\]\(([^)]+)\)", content):
            target = (report.parent/link).resolve()
            assert target.is_file(), (part, link)
            if target.suffix == ".pdf":
                linked_pdfs.add(target)
        assert all(f"`{relative.rsplit('/', 1)[-1]}`" not in content for relative in retired)
    assert len(titles) == len(expected)
    assert linked_pdfs == set(out.glob("*/*.pdf"))
    demand = (out/"3_demand/REPORT.md").read_text()
    for method in ("Soft-DTW groups", "Global Context (all products)", "Activity-Weighted Transfer"):
        assert f"| Mean over datasets · {method} |" in demand


@pytest.mark.skipif(not (ROOT/MAIN/"batch_summary.csv").exists(), reason="Completed v10 batch not available locally")
def test_category_contributions_add_up_to_the_reported_gain(tmp_path):
    import pandas as pd
    from demand_forecasting.report import _contributions, load, pair_errors
    data = load(ROOT/MAIN, ROOT/"results/runs/v10/criteria")
    contributions = _contributions(pair_errors(ROOT/MAIN, data), ["h2", "global_context", "mix_activity"])
    total = contributions.groupby(["dataset", "backend", "method"]).points.sum()
    gain = data.set_index(["dataset", "backend", "method"]).gain.reindex(total.index)
    pd.testing.assert_series_equal(total, gain, check_names=False, atol=1e-9, rtol=0)
