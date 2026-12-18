"""Optional real-data integration of the pinned TimesFM 3 CUDA backend."""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.gpu
def test_real_joint_context_above_32_changes_forecasts_and_isolates_tasks(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timesfm3")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg = yaml.safe_load((ROOT/"configs/timesfm3.yaml").read_text())
    snapshot = (ROOT/cfg["model_cache"]/
                "models--google--timesfm-3.0-pytorch/snapshots"/cfg["model_revision"])
    if not (snapshot/"model.safetensors").exists():
        pytest.skip("Pinned TimesFM checkpoint is not cached")
    from demand_forecasting.smoke import run_smoke
    result = run_smoke("historicas", "timesfm3", tmp_path)
    assert result["products"] > 32 and result["complete_cluster"]
    assert result["separate_task_isolation_passed"]
    assert result["joint_vs_individual_changed_product_share"] > 0
    assert result["diagnostics"]["joint"]["groups"] == 1
    assert result["diagnostics"]["individual"]["max_context_products"] == 1
