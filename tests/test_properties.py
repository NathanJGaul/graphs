"""
Property-based tests using Hypothesis.

These tests verify mathematical invariants of the heuristics and metric
functions over randomly-generated inputs, catching regressions that would
only manifest on unusual graphs.

Invariants verified
────────────────────
Heuristics:
  - score_pair(u, v) == score_pair(v, u)          (symmetry)
  - score_pair(u, v) >= 0.0                        (non-negativity)
  - score_batch results match per-pair score_pair  (batch consistency)

Metrics:
  - hits_at_k result is in [0, 1] for any inputs
  - mean_reciprocal_rank is in [0, 1] for any inputs
  - hits_at_k(k=len) == fraction of positives

Install dependency: uv add --dev hypothesis
"""

import math

import pytest
import torch
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from link_prediction.predictors.adamic_adar_heuristics import AdamicAdarPredictor
from link_prediction.predictors.resource_allocation_heuristic import ResourceAllocationPredictor
from link_prediction.utils.eval import hits_at_k, mean_reciprocal_rank


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_edge_index(n_nodes: int, edges: list[tuple[int, int]]) -> torch.Tensor:
  if not edges:
    return torch.zeros(2, 0, dtype=torch.long)
  src, dst = zip(*edges)
  return torch.tensor([list(src), list(dst)], dtype=torch.long)


@st.composite
def random_graph(draw, min_nodes=2, max_nodes=20):
  """Strategy: (edge_index, num_nodes, u, v) for a random undirected graph."""
  n = draw(st.integers(min_nodes, max_nodes))
  # Generate at most n*(n-1)//2 unique undirected edges
  max_edges = n * (n - 1) // 2
  k = draw(st.integers(0, min(max_edges, 30)))
  all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
  indices = draw(st.lists(st.integers(0, len(all_pairs) - 1), min_size=k, max_size=k, unique=True))
  edges = [all_pairs[i] for i in sorted(indices)]
  ei = _make_edge_index(n, edges)
  u = draw(st.integers(0, n - 1))
  v = draw(st.integers(0, n - 1))
  return ei, n, u, v


@st.composite
def random_score_label_pair(draw, min_size=2, max_size=50):
  """Strategy: (scores, labels, source_nodes) tensors of matching length."""
  n = draw(st.integers(min_size, max_size))
  scores_raw = draw(st.lists(st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False), min_size=n, max_size=n))
  n_pos = draw(st.integers(1, n - 1))
  labels_list = [1.0] * n_pos + [0.0] * (n - n_pos)
  n_groups = draw(st.integers(1, min(3, n)))
  source_list = [i % n_groups for i in range(n)]
  return torch.tensor(scores_raw), torch.tensor(labels_list), torch.tensor(source_list, dtype=torch.long)


# ── Symmetry ──────────────────────────────────────────────────────────────────

class TestScoreSymmetry:
  @given(random_graph())
  @settings(max_examples=100)
  def test_aa_symmetry(self, graph):
    ei, n, u, v = graph
    pred = AdamicAdarPredictor(ei, n)
    assert pred.score_pair(u, v) == pytest.approx(pred.score_pair(v, u), abs=1e-5)

  @given(random_graph())
  @settings(max_examples=100)
  def test_ra_symmetry(self, graph):
    ei, n, u, v = graph
    pred = ResourceAllocationPredictor(ei, n)
    assert pred.score_pair(u, v) == pytest.approx(pred.score_pair(v, u), abs=1e-5)


# ── Non-negativity ────────────────────────────────────────────────────────────

class TestScoreNonNegativity:
  @given(random_graph())
  @settings(max_examples=100)
  def test_aa_non_negative(self, graph):
    ei, n, u, v = graph
    pred = AdamicAdarPredictor(ei, n)
    score = pred.score_pair(u, v)
    assert score >= 0.0, f"AA score is negative: {score} for pair ({u},{v})"

  @given(random_graph())
  @settings(max_examples=100)
  def test_ra_non_negative(self, graph):
    ei, n, u, v = graph
    pred = ResourceAllocationPredictor(ei, n)
    score = pred.score_pair(u, v)
    assert score >= 0.0, f"RA score is negative: {score} for pair ({u},{v})"


# ── Batch consistency ─────────────────────────────────────────────────────────

class TestBatchConsistency:
  @given(random_graph())
  @settings(max_examples=80)
  def test_aa_batch_matches_pairwise(self, graph):
    """score_batch must return the same values as repeated score_pair calls."""
    ei, n, u, v = graph
    pred = AdamicAdarPredictor(ei, n)
    # Score 3 pairs at once
    pairs = [(u, v), (v, u), (min(u, v), max(u, v))]
    src = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    dst = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    batch_scores = pred.score_batch(src, dst)
    for i, (pu, pv) in enumerate(pairs):
      expected = pred.score_pair(pu, pv)
      assert batch_scores[i].item() == pytest.approx(expected, abs=1e-5)

  @given(random_graph())
  @settings(max_examples=80)
  def test_ra_batch_matches_pairwise(self, graph):
    ei, n, u, v = graph
    pred = ResourceAllocationPredictor(ei, n)
    src = torch.tensor([u, v], dtype=torch.long)
    dst = torch.tensor([v, u], dtype=torch.long)
    batch_scores = pred.score_batch(src, dst)
    assert batch_scores[0].item() == pytest.approx(pred.score_pair(u, v), abs=1e-5)
    assert batch_scores[1].item() == pytest.approx(pred.score_pair(v, u), abs=1e-5)


# ── hits_at_k invariants ──────────────────────────────────────────────────────

class TestHitsAtKInvariants:
  @given(random_score_label_pair(), st.integers(1, 50))
  @settings(max_examples=200)
  def test_hits_at_k_in_unit_interval(self, score_label, k):
    scores, labels, _ = score_label
    result = hits_at_k(scores, labels, k=k)
    assert 0.0 <= result <= 1.0, f"hits_at_k={result} outside [0,1] for k={k}"

  @given(random_score_label_pair())
  @settings(max_examples=200)
  def test_hits_at_all_is_fraction_of_positives(self, score_label):
    """hits_at_k(k=len) == count(positives) / k (denominator is k, not n)."""
    scores, labels, _ = score_label
    n = len(scores)
    result = hits_at_k(scores, labels, k=n)
    n_pos = labels.sum().item()
    expected = n_pos / n
    assert result == pytest.approx(expected, abs=1e-6)

  @given(random_score_label_pair(), st.integers(1, 50))
  @settings(max_examples=200)
  def test_hits_at_k_is_finite(self, score_label, k):
    scores, labels, _ = score_label
    result = hits_at_k(scores, labels, k=k)
    assert math.isfinite(result)


# ── mean_reciprocal_rank invariants ───────────────────────────────────────────

class TestMRRInvariants:
  @given(random_score_label_pair())
  @settings(max_examples=200)
  def test_mrr_in_unit_interval(self, score_label):
    scores, labels, source_nodes = score_label
    result = mean_reciprocal_rank(scores, labels, source_nodes)
    assert 0.0 <= result <= 1.0, f"MRR={result} outside [0,1]"

  @given(random_score_label_pair())
  @settings(max_examples=200)
  def test_mrr_is_finite(self, score_label):
    scores, labels, source_nodes = score_label
    result = mean_reciprocal_rank(scores, labels, source_nodes)
    assert math.isfinite(result)

  def test_mrr_positive_at_rank_1_returns_1(self):
    """When the top-ranked item is positive and is the only positive, MRR=1."""
    scores = torch.tensor([0.9, 0.5, 0.3, 0.1])
    labels = torch.tensor([1.0, 0.0, 0.0, 0.0])
    source_nodes = torch.zeros(4, dtype=torch.long)
    assert mean_reciprocal_rank(scores, labels, source_nodes) == pytest.approx(1.0)

  def test_mrr_with_no_positives_returns_zero(self):
    scores = torch.tensor([0.9, 0.5, 0.3])
    labels = torch.tensor([0.0, 0.0, 0.0])
    source_nodes = torch.zeros(3, dtype=torch.long)
    assert mean_reciprocal_rank(scores, labels, source_nodes) == pytest.approx(0.0)

  def test_mrr_per_source_ignores_cross_group_rank(self):
    """Scores from different source nodes don't compete with each other."""
    # Source 0: scores=[0.9,0.1] labels=[1,0] → positive at rank 1 → RR=1.0
    # Source 1: scores=[0.8,0.3] labels=[0,1] → positive at rank 2 → RR=0.5
    # Per-source mean = 0.75; global ranking would give a different result
    scores = torch.tensor([0.9, 0.1, 0.8, 0.3])
    labels = torch.tensor([1.0, 0.0, 0.0, 1.0])
    source_nodes = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    assert mean_reciprocal_rank(scores, labels, source_nodes) == pytest.approx(0.75)


# ── Common-neighbor count sanity ──────────────────────────────────────────────

class TestCommonNeighborCount:
  """Verify that the internal neighbor-intersection matches the mathematical
  definition |N(u) ∩ N(v)|."""

  @given(random_graph(min_nodes=3, max_nodes=15))
  @settings(max_examples=150)
  def test_common_neighbors_match_definition(self, graph):
    ei, n, u, v = graph
    pred = AdamicAdarPredictor(ei, n)
    # Compute via the predictor's adjacency dict
    via_pred = len(pred.adj[u].intersection(pred.adj[v]))
    # Compute directly from edge_index
    if ei.numel() == 0:
      via_direct = 0
    else:
      neighbors_u = set(ei[1][ei[0] == u].tolist()) | set(ei[0][ei[1] == u].tolist())
      neighbors_v = set(ei[1][ei[0] == v].tolist()) | set(ei[0][ei[1] == v].tolist())
      via_direct = len(neighbors_u & neighbors_v)
    assert via_pred == via_direct
