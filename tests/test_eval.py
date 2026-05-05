"""
Tests for utils/eval.py — individual metric functions and the evaluate() dispatcher.

Edge cases covered
──────────────────
hits_at_k:
  - perfect top-k (all positive)
  - no positives in top-k
  - k=1 hit / miss
  - k equals total length
  - k larger than tensor raises

mean_reciprocal_rank:
  - positive ranked first → 1.0
  - positive ranked second → 0.5
  - positive ranked last
  - multiple positives averaged correctly
  - all-negative labels → division by zero produces nan (known issue)

mean_average_precision:
  - single source, perfect ranking → 1.0
  - multiple sources averaged
  - source with no positives emits warning but doesn't crash

evaluate():
  - returns all six Metric keys
  - float32 labels (as returned by PyG edge_label) work without error
  - perfect scores produce high ROC-AUC / AP
  - inverted scores produce low ROC-AUC / AP
  - all metric values are in [0, 1]
"""

import math

import pytest
import torch

from link_prediction.utils.eval import (
  Metric,
  evaluate,
  hits_at_k,
  mean_average_precision,
  mean_reciprocal_rank,
)


# ── hits_at_k ─────────────────────────────────────────────────────────────────

class TestHitsAtK:
  def test_perfect_top2(self):
    scores = torch.tensor([0.9, 0.8, 0.1, 0.05])
    labels = torch.tensor([1.0, 1.0, 0.0, 0.0])
    assert hits_at_k(scores, labels, k=2) == pytest.approx(1.0)

  def test_no_hits(self):
    scores = torch.tensor([0.9, 0.8, 0.1, 0.05])
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert hits_at_k(scores, labels, k=2) == pytest.approx(0.0)

  def test_partial_hits(self):
    scores = torch.tensor([0.9, 0.8, 0.1, 0.05])
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    assert hits_at_k(scores, labels, k=2) == pytest.approx(0.5)

  def test_k_equals_1_hit(self):
    scores = torch.tensor([0.9, 0.3, 0.2])
    labels = torch.tensor([1.0, 0.0, 0.0])
    assert hits_at_k(scores, labels, k=1) == pytest.approx(1.0)

  def test_k_equals_1_miss(self):
    scores = torch.tensor([0.9, 0.3, 0.2])
    labels = torch.tensor([0.0, 1.0, 0.0])
    assert hits_at_k(scores, labels, k=1) == pytest.approx(0.0)

  def test_k_equals_total_length(self):
    scores = torch.tensor([0.9, 0.3, 0.2, 0.1])
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    # All 4 candidates considered; 2 positives → 2/4
    assert hits_at_k(scores, labels, k=4) == pytest.approx(0.5)

  def test_all_positive(self):
    scores = torch.tensor([0.9, 0.3, 0.2])
    labels = torch.tensor([1.0, 1.0, 1.0])
    assert hits_at_k(scores, labels, k=3) == pytest.approx(1.0)

  def test_k_exceeds_length_clamps_gracefully(self):
    """When k > len(scores), effective_k is clamped; denominator stays k."""
    scores = torch.tensor([0.9, 0.3])
    labels = torch.tensor([1.0, 0.0])
    # Only 2 candidates; top-2 has 1 positive → 1/5 = 0.2 (denominator is k=5)
    result = hits_at_k(scores, labels, k=5)
    assert result == pytest.approx(1 / 5)


# ── mean_reciprocal_rank ──────────────────────────────────────────────────────

class TestMeanReciprocalRank:
  def test_positive_at_rank_1(self):
    scores = torch.tensor([0.9, 0.1, 0.05])
    labels = torch.tensor([1.0, 0.0, 0.0])
    src = torch.zeros(3, dtype=torch.long)
    assert mean_reciprocal_rank(scores, labels, src) == pytest.approx(1.0)

  def test_positive_at_rank_2(self):
    scores = torch.tensor([0.9, 0.5, 0.1])
    labels = torch.tensor([0.0, 1.0, 0.0])
    src = torch.zeros(3, dtype=torch.long)
    assert mean_reciprocal_rank(scores, labels, src) == pytest.approx(0.5)

  def test_positive_at_last_rank(self):
    scores = torch.tensor([0.9, 0.5, 0.1])
    labels = torch.tensor([0.0, 0.0, 1.0])
    src = torch.zeros(3, dtype=torch.long)
    expected = 1 / 3
    assert mean_reciprocal_rank(scores, labels, src) == pytest.approx(expected, rel=1e-4)

  def test_two_positives_averaged(self):
    # Two source nodes, each with one positive at rank 1 → MRR=1.0
    scores = torch.tensor([0.9, 0.1, 0.8, 0.2])
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    src = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    assert mean_reciprocal_rank(scores, labels, src) == pytest.approx(1.0)

  def test_single_element_positive(self):
    scores = torch.tensor([0.7])
    labels = torch.tensor([1.0])
    src = torch.zeros(1, dtype=torch.long)
    assert mean_reciprocal_rank(scores, labels, src) == pytest.approx(1.0)

  def test_all_negative_labels_returns_zero(self):
    """When no positives exist MRR should return 0.0, not raise or return NaN."""
    scores = torch.tensor([0.9, 0.5, 0.1])
    labels = torch.tensor([0.0, 0.0, 0.0])
    src = torch.zeros(3, dtype=torch.long)
    result = mean_reciprocal_rank(scores, labels, src)
    assert result == pytest.approx(0.0)


# ── mean_average_precision ────────────────────────────────────────────────────

class TestMeanAveragePrecision:
  def test_single_source_perfect_ranking(self):
    scores      = torch.tensor([0.9, 0.8, 0.1, 0.05])
    labels      = torch.tensor([1,   1,   0,   0  ], dtype=torch.long)
    source_nodes = torch.tensor([0,  0,   0,   0  ])
    result = mean_average_precision(scores, labels, source_nodes)
    assert result == pytest.approx(1.0)

  def test_multiple_sources_averaged(self):
    # src 0: scores [0.9(+), 0.5(-)] → positive at rank 1 → AP = 1.0
    # src 1: scores [0.8(-), 0.3(+)] → negative at rank 1, positive at rank 2 → AP = 0.5
    # MAP = (1.0 + 0.5) / 2 = 0.75
    scores      = torch.tensor([0.9, 0.5, 0.8, 0.3])
    labels      = torch.tensor([1,   0,   0,   1  ], dtype=torch.long)
    source_nodes = torch.tensor([0,  0,   1,   1  ])
    result = mean_average_precision(scores, labels, source_nodes)
    assert result == pytest.approx(0.75, rel=1e-3)

  def test_no_positives_for_one_source_does_not_crash(self):
    """Source node 1 has no positives — should emit a warning, not crash."""
    scores      = torch.tensor([0.9, 0.3, 0.8, 0.1])
    labels      = torch.tensor([1,   0,   0,   0  ], dtype=torch.long)
    source_nodes = torch.tensor([0,  0,   1,   1  ])
    # We only care that it returns a finite float
    result = mean_average_precision(scores, labels, source_nodes)
    assert isinstance(result, float)
    assert not math.isnan(result)

  def test_all_negative_returns_zero(self):
    scores      = torch.tensor([0.9, 0.5, 0.1])
    labels      = torch.tensor([0,   0,   0  ], dtype=torch.long)
    source_nodes = torch.tensor([0,  0,   0  ])
    # BinaryAveragePrecision with no positives — result should be 0.0 or nan
    result = mean_average_precision(scores, labels, source_nodes)
    assert result == pytest.approx(0.0) or math.isnan(result)

  def test_single_source_single_positive_at_rank_1(self):
    scores      = torch.tensor([0.9, 0.2])
    labels      = torch.tensor([1,   0  ], dtype=torch.long)
    source_nodes = torch.tensor([0,  0  ])
    assert mean_average_precision(scores, labels, source_nodes) == pytest.approx(1.0)


# ── evaluate() ────────────────────────────────────────────────────────────────

class TestEvaluate:
  def test_returns_all_six_metrics(self, perfect_binary):
    scores, labels, source_nodes = perfect_binary
    result = evaluate(scores, labels, source_nodes)
    assert set(result.keys()) == set(Metric)

  def test_all_values_are_floats(self, perfect_binary):
    scores, labels, source_nodes = perfect_binary
    result = evaluate(scores, labels, source_nodes)
    for metric, value in result.items():
      assert isinstance(value, float), f"{metric} returned non-float: {type(value)}"

  def test_perfect_scores_give_high_auc(self, perfect_binary):
    scores, labels, source_nodes = perfect_binary
    result = evaluate(scores, labels, source_nodes)
    assert result[Metric.ROC_AUC] == pytest.approx(1.0)
    assert result[Metric.AVERAGE_PRECISION] == pytest.approx(1.0)

  def test_inverted_scores_give_low_auc(self, inverted_binary):
    scores, labels, source_nodes = inverted_binary
    result = evaluate(scores, labels, source_nodes)
    assert result[Metric.ROC_AUC] == pytest.approx(0.0)

  def test_float32_labels_accepted(self):
    """PyG edge_label is float32 — evaluate must not crash on it."""
    scores = torch.tensor([0.9, 0.8, 0.1, 0.05])
    labels_float = torch.tensor([1.0, 1.0, 0.0, 0.0])  # float32, as from PyG
    source_nodes = torch.tensor([0, 1, 0, 1])
    # Should not raise
    result = evaluate(scores, labels_float, source_nodes)
    assert Metric.ROC_AUC in result

  def test_metrics_in_unit_interval(self, multi_source):
    scores, labels, source_nodes = multi_source
    result = evaluate(scores, labels, source_nodes)
    for metric, value in result.items():
      if not math.isnan(value):
        assert 0.0 <= value <= 1.0, f"{metric} = {value} is outside [0, 1]"

  def test_hits_at_10_and_50_present(self, perfect_binary):
    scores, labels, source_nodes = perfect_binary
    result = evaluate(scores, labels, source_nodes)
    assert Metric.HITS_AT_10 in result
    assert Metric.HITS_AT_50 in result

  def test_multi_source_evaluates_without_error(self, multi_source):
    scores, labels, source_nodes = multi_source
    result = evaluate(scores, labels, source_nodes)
    assert len(result) == len(Metric)
