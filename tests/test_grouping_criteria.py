"""Activity-level and diverse partitions keep the Soft-DTW capacities and do what they claim."""
import numpy as np
import pytest

from demand_forecasting.grouping_criteria import activity_level, diverse_labels, level_labels, same_cluster_pair_share


def reference_labels(n=120, k=6, seed=0):
    rng = np.random.default_rng(seed)
    sizes = rng.multinomial(n - k, np.ones(k) / k) + 1
    return rng.permutation(np.repeat(np.arange(k), sizes))


def test_level_partition_matches_capacities_and_orders_by_activity():
    ref = reference_labels()
    score = np.random.default_rng(1).normal(size=len(ref))
    labels = level_labels(ref, score, cutoff=84, seed=11, k=6)
    assert np.array_equal(np.bincount(labels), np.bincount(ref))
    ranges = sorted((score[labels == g].min(), score[labels == g].max()) for g in np.unique(labels))
    assert all(hi < lo for (_, hi), (lo, _) in zip(ranges, ranges[1:]))          # disjoint score intervals
    assert np.array_equal(labels, level_labels(ref, score, cutoff=84, seed=11, k=6))  # deterministic


def test_diverse_partition_is_proportional_anti_clustering():
    for seed in range(5):
        ref = reference_labels(seed=seed)
        labels = diverse_labels(ref, cutoff=84, seed=11, k=6)
        assert np.array_equal(np.bincount(labels), np.bincount(ref))
        diverse = same_cluster_pair_share(ref, labels)
        random = np.mean([same_cluster_pair_share(ref, np.random.default_rng(s).permutation(ref)) for s in range(20)])
        assert diverse <= random and same_cluster_pair_share(ref, ref) == 1
        # every group holds each reference cluster within one product of its proportional share
        expected = np.outer(np.bincount(labels), np.bincount(ref)) / len(ref)
        observed = np.array([[np.sum((labels == g) & (ref == c)) for c in range(6)] for g in range(6)])
        assert np.abs(observed - expected).max() < 1.0 + 1e-9


def test_activity_level_uses_recent_window_only():
    history = np.array([[100., 100., 0., 0.], [0., 0., 1., 1.]])
    level = activity_level(history, window=2)
    assert level[0] == 0 and level[1] == pytest.approx(np.log(2))
    with pytest.raises(ValueError):
        activity_level(np.array([[np.nan, 1.]]), window=2)
