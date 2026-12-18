"""Descriptive method labels with stable keys for historical artifact readers."""
METHOD_LABELS = {
    'individual': 'Individual Context',
    'softdtw': 'Cluster Context',
    'h2': 'Partition Ensemble',
    'mix_half': 'Equal Transfer',
    'mix_fixed': 'Global Transfer',
    'mix_activity': 'Activity-Weighted Ensemble Transfer',
    'random_context': 'Matched Random Context',
    'random_ensemble': 'Matched Random Partition Ensemble',
    'random_equal_transfer': 'Matched Random Equal Transfer',
    'random_global_transfer': 'Matched Random Global Transfer',
    'random_activity_transfer': 'Matched Random Activity-Weighted Ensemble Transfer',
    'volume_transfer': 'Volume-Only Ensemble Transfer',
    'fixed_decay_transfer': 'Fixed-Decay Ensemble Transfer',
    'seasonal_naive': 'Seasonal Naive',
    'moving_median': 'Moving Median',
    'global_context': 'Global Context',
    # Protocol v8 grouping-criterion extension (capacity-matched to Soft-DTW partitions)
    'level_context': 'Activity-Level Context',
    'level_ensemble': 'Activity-Level Partition Ensemble',
    'level_global_transfer': 'Activity-Level Global Transfer',
    'level_activity_transfer': 'Activity-Level Activity-Weighted Transfer',
    'diverse_context': 'Diverse Context',
    'diverse_ensemble': 'Diverse Partition Ensemble',
    'diverse_global_transfer': 'Diverse Global Transfer',
    'diverse_activity_transfer': 'Diverse Activity-Weighted Transfer',
}


def method_label(key):
    return METHOD_LABELS[key]
