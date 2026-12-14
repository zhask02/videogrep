import pytest

from videogrep.eval.metrics import (
    clip_recall_at_k,
    moment_hit,
    ndcg_at_k,
    percentiles,
    recall_at_k,
    temporal_iou,
)


def test_moment_hit_exact_and_within_tolerance():
    windows = [[10, 20]]

    assert moment_hit(10, windows, tolerance_s=0)
    assert moment_hit(8, windows, tolerance_s=2)
    assert not moment_hit(7.9, windows, tolerance_s=2)


def test_right_clip_wrong_time_counts_only_as_clip_hit():
    ranked_clip_ids = ["clip-a", "clip-b"]
    ranked_moment_hits = [False, False]

    assert clip_recall_at_k(ranked_clip_ids, "clip-a", 1) == 1
    assert recall_at_k(ranked_moment_hits, 1) == 0


def test_moment_hit_checks_multiple_windows():
    assert moment_hit(35, [[10, 15], [30, 40]], tolerance_s=0)
    assert not moment_hit(20, [[10, 15], [30, 40]], tolerance_s=0)


def test_empty_results_have_zero_recall_and_ndcg():
    assert recall_at_k([], 5) == 0
    assert clip_recall_at_k([], "clip-a", 5) == 0
    assert ndcg_at_k([], 5) == 0
    assert temporal_iou(12, []) == 0


def test_k_larger_than_results_uses_all_available_results():
    assert recall_at_k([False, True], 5) == 1
    assert clip_recall_at_k(["clip-b", "clip-a"], "clip-a", 5) == 1


def test_temporal_iou_uses_best_window_and_supports_point_predictions():
    assert temporal_iou([12, 18], [[10, 20], [30, 40]]) == pytest.approx(0.6)
    assert temporal_iou(35, [[10, 20], [30, 40]]) == 1
    assert temporal_iou(25, [[10, 20], [30, 40]]) == 0


def test_ndcg_rewards_relevant_results_near_the_top():
    assert ndcg_at_k([1, 0], 2) == 1
    assert 0 < ndcg_at_k([0, 1], 2) < 1


def test_percentiles_interpolate_and_report_empty_input():
    assert percentiles([0, 10, 20, 30, 40], [50, 95]) == {
        50: 20,
        95: 38,
    }
    assert percentiles([], [50, 95]) == {50: None, 95: None}
