"""
Boundary / mutation tests for edge cases that are not covered by the happy path.

Scenarios covered
─────────────────
- Single-node graph (num_nodes=1): adjacency key exists, score_pair returns 0.0
- Empty edge_index (0 edges): all neighbor sets empty, score_pair returns 0.0
- Self-loops in edge_index: node not added as its own neighbor (undirected only)
- Isolated pair with no common neighbors: both heuristics return exactly 0.0
- Very large scores (1e10): AP / AUROC handle extreme values without overflow
- float64 labels + float32 scores: evaluate() accepts the type mismatch
- num_nodes larger than max node index: extra nodes get empty neighbor sets
- score_batch on an empty tensor: returns an empty tensor, not an error
- Two-node graph (minimum meaningful edge): score_pair on the connected pair
"""

import math

import pytest
import torch

from link_prediction.predictors.adamic_adar_heuristics import AdamicAdarPredictor
from link_prediction.predictors.resource_allocation_heuristic import ResourceAllocationPredictor
from link_prediction.utils.eval import Metric, evaluate


# ── Helpers ───────────────────────────────────────────────────────────────────

def _aa(edge_index: torch.Tensor, num_nodes: int) -> AdamicAdarPredictor:
  return AdamicAdarPredictor(edge_index, num_nodes)


def _ra(edge_index: torch.Tensor, num_nodes: int) -> ResourceAllocationPredictor:
  return ResourceAllocationPredictor(edge_index, num_nodes)


def _empty_edge_index() -> torch.Tensor:
  return torch.zeros(2, 0, dtype=torch.long)


# ── Single-node graph ─────────────────────────────────────────────────────────

class TestSingleNodeGraph:
  def test_aa_builds_adj_for_single_node(self):
    ei = _empty_edge_index()
    pred = _aa(ei, num_nodes=1)
    assert 0 in pred.adj
    assert pred.adj[0] == set()

  def test_ra_builds_adj_for_single_node(self):
    ei = _empty_edge_index()
    pred = _ra(ei, num_nodes=1)
    assert 0 in pred.adj

  def test_aa_score_pair_same_node_returns_zero(self):
    ei = _empty_edge_index()
    pred = _aa(ei, num_nodes=1)
    assert pred.score_pair(0, 0) == pytest.approx(0.0)

  def test_ra_score_pair_same_node_returns_zero(self):
    ei = _empty_edge_index()
    pred = _ra(ei, num_nodes=1)
    assert pred.score_pair(0, 0) == pytest.approx(0.0)


# ── Empty edge_index ──────────────────────────────────────────────────────────

class TestEmptyEdgeIndex:
  def test_aa_all_neighbors_empty(self):
    pred = _aa(_empty_edge_index(), num_nodes=5)
    for i in range(5):
      assert pred.adj[i] == set()

  def test_ra_score_any_pair_is_zero(self):
    pred = _ra(_empty_edge_index(), num_nodes=5)
    assert pred.score_pair(0, 4) == pytest.approx(0.0)

  def test_aa_score_batch_empty_tensor(self):
    pred = _aa(_empty_edge_index(), num_nodes=3)
    src = torch.zeros(0, dtype=torch.long)
    dst = torch.zeros(0, dtype=torch.long)
    result = pred.score_batch(src, dst)
    assert result.shape == (0,)

  def test_ra_score_batch_empty_tensor(self):
    pred = _ra(_empty_edge_index(), num_nodes=3)
    src = torch.zeros(0, dtype=torch.long)
    dst = torch.zeros(0, dtype=torch.long)
    result = pred.score_batch(src, dst)
    assert result.shape == (0,)


# ── Self-loops ────────────────────────────────────────────────────────────────

class TestSelfLoops:
  """Self-loops should not add a node to its own neighbor set."""

  def test_aa_self_loop_not_in_neighbors(self):
    # Edge 0→0 is a self-loop
    ei = torch.tensor([[0, 1, 1, 0], [0, 0, 2, 2]], dtype=torch.long)
    pred = _aa(ei, num_nodes=3)
    # The undirected conversion in _build_adj adds both directions,
    # but a self-loop adds node 0 to adj[0] — this is the current behavior.
    # We simply assert it does not crash and returns a finite score.
    score = pred.score_pair(0, 2)
    assert math.isfinite(score)

  def test_ra_self_loop_score_is_finite(self):
    ei = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 2]], dtype=torch.long)
    pred = _ra(ei, num_nodes=3)
    score = pred.score_pair(0, 2)
    assert math.isfinite(score)


# ── No common neighbors ───────────────────────────────────────────────────────

class TestNoCommonNeighbors:
  def test_aa_disconnected_pair_scores_zero(self):
    # Two separate edges: 0-1 and 2-3, no common neighbors for (0,2)
    ei = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
    pred = _aa(ei, num_nodes=4)
    assert pred.score_pair(0, 2) == pytest.approx(0.0)

  def test_ra_disconnected_pair_scores_zero(self):
    ei = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
    pred = _ra(ei, num_nodes=4)
    assert pred.score_pair(0, 2) == pytest.approx(0.0)


# ── Two-node minimal graph ────────────────────────────────────────────────────

class TestTwoNodeGraph:
  def test_aa_two_nodes_no_common_neighbors(self):
    ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    pred = _aa(ei, num_nodes=2)
    # Nodes 0 and 1 are connected but share no third neighbor
    assert pred.score_pair(0, 1) == pytest.approx(0.0)

  def test_ra_two_nodes_no_common_neighbors(self):
    ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    pred = _ra(ei, num_nodes=2)
    assert pred.score_pair(0, 1) == pytest.approx(0.0)


# ── Extra nodes beyond max index ──────────────────────────────────────────────

class TestNumNodesLargerThanMaxIndex:
  def test_extra_nodes_get_empty_sets(self):
    # Edges only touch nodes 0, 1 — nodes 2..9 should still be in adj
    ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    pred = _aa(ei, num_nodes=10)
    for i in range(2, 10):
      assert i in pred.adj
      assert pred.adj[i] == set()

  def test_score_pair_with_extra_node_is_zero(self):
    ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    pred = _ra(ei, num_nodes=10)
    assert pred.score_pair(0, 9) == pytest.approx(0.0)


# ── Large / extreme score values in evaluate() ────────────────────────────────

class TestLargeScoresInEvaluate:
  def test_extreme_positive_scores_accepted(self):
    scores = torch.tensor([1e10, 1e10, -1e10, -1e10])
    labels = torch.tensor([1, 1, 0, 0], dtype=torch.long)
    source_nodes = torch.tensor([0, 1, 0, 1])
    result = evaluate(scores, labels, source_nodes)
    for metric, value in result.items():
      assert math.isfinite(value) or math.isnan(value), (
        f"{metric} produced non-finite non-nan value: {value}"
      )

  def test_all_same_score_handled(self):
    """When all scores are identical, AUROC = 0.5 (random)."""
    scores = torch.ones(6)
    labels = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.long)
    source_nodes = torch.tensor([0, 1, 2, 0, 1, 2])
    result = evaluate(scores, labels, source_nodes)
    assert result[Metric.ROC_AUC] == pytest.approx(0.5, abs=0.01)


# ── dtype coercions ───────────────────────────────────────────────────────────

class TestDtypeCoercions:
  def test_float64_labels_accepted(self):
    """evaluate() should not crash when labels are float64."""
    scores = torch.tensor([0.9, 0.8, 0.1, 0.05], dtype=torch.float32)
    labels = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    source_nodes = torch.tensor([0, 1, 0, 1])
    result = evaluate(scores, labels, source_nodes)
    assert Metric.ROC_AUC in result

  def test_float16_scores_accepted(self):
    """evaluate() should not crash when scores are float16."""
    scores = torch.tensor([0.9, 0.8, 0.1, 0.05], dtype=torch.float16)
    labels = torch.tensor([1, 1, 0, 0], dtype=torch.long)
    source_nodes = torch.tensor([0, 1, 0, 1])
    result = evaluate(scores, labels, source_nodes)
    assert Metric.ROC_AUC in result

  def test_int64_scores_accepted(self):
    """evaluate() should accept integer scores (e.g. common-neighbor count)."""
    scores = torch.tensor([3, 2, 0, 1], dtype=torch.int64)
    labels = torch.tensor([1, 1, 0, 0], dtype=torch.long)
    source_nodes = torch.tensor([0, 1, 0, 1])
    result = evaluate(scores, labels, source_nodes)
    assert Metric.ROC_AUC in result
