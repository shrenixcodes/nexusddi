import numpy as np

from evaluation.metrics import compute_metrics
from explainability.coverage import build_neighbor_map, coverage_report, shared_neighbors


def test_compute_metrics_perfect_separation():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = compute_metrics(y_true, y_score)
    assert metrics["auroc"] == 1.0
    assert metrics["confusion_matrix"]["true_positive"] == 2
    assert metrics["confusion_matrix"]["false_positive"] == 0
    assert metrics["n_examples"] == 4


def test_compute_metrics_handles_single_class_without_auroc():
    y_true = np.array([1, 1, 1])
    y_score = np.array([0.6, 0.7, 0.9])
    metrics = compute_metrics(y_true, y_score)
    assert metrics["auroc"] is None
    assert metrics["auprc"] is None


def test_shared_neighbors_excludes_the_pair_itself():
    neighbor_map = build_neighbor_map([("A", "B"), ("A", "C"), ("B", "C"), ("A", "B")])
    assert shared_neighbors("A", "B", neighbor_map) == {"C"}
    assert shared_neighbors("A", "D", neighbor_map) == set()


def test_coverage_report_only_counts_positives():
    neighbor_map = build_neighbor_map([("A", "C"), ("B", "C")])
    pairs = [("A", "B"), ("A", "D"), ("X", "Y")]
    labels = [1, 1, 0]
    report = coverage_report(pairs, labels, neighbor_map)
    assert report["positive_pairs_evaluated"] == 2
    assert report["positive_pairs_with_shared_neighbor_evidence"] == 1
    assert report["coverage_fraction"] == 0.5
