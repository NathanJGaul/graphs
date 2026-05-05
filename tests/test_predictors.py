"""
Tests for predictors/base_predictor.py, adamic_adar_heuristics.py,
and resource_allocation_heuristic.py.

Edge cases covered
──────────────────
Adjacency building:
  - directed edge_index produces symmetric adj (undirected)
  - isolated nodes appear in adj with empty neighbor sets
  - duplicate edges don't inflate degree (set deduplication)

AdamicAdar score_pair:
  - no common neighbours → 0.0
  - single common neighbour with degree 2
  - multiple common neighbours summed correctly
  - symmetry: score(u, v) == score(v, u)
  - self-pair (u == v) uses own neighbours as "common"

ResourceAllocation score_pair:
  - no common neighbours → 0.0
  - single common neighbour with known degree
  - RA and AA differ (different hub-penalty functions)
  - symmetry

score_edges / score_batch:
  - batch result matches individual calls
  - empty edge batch returns empty tensor

Class attribute contract:
  - KEY, NAME, DESCRIPTION, FORMULA are non-empty strings
  - KEYs are unique across concrete predictors
"""

import math

import numpy as np
import pytest
import torch

from link_prediction.predictors.adamic_adar_heuristics import AdamicAdarPredictor
from link_prediction.predictors.base_predictor import BaseHeuristicPredictor
from link_prediction.predictors.resource_allocation_heuristic import ResourceAllocationPredictor


# ── Helpers ───────────────────────────────────────────────────────────────────

CONCRETE_PREDICTORS = [AdamicAdarPredictor, ResourceAllocationPredictor]


# ── Adjacency building ────────────────────────────────────────────────────────

class TestBuildAdj:
  def test_triangle_adj(self, triangle_graph):
    edge_index, num_nodes = triangle_graph
    adj = BaseHeuristicPredictor._build_adj(edge_index, num_nodes)
    assert adj[0] == {1, 2}
    assert adj[1] == {0, 2}
    assert adj[2] == {0, 1}

  def test_isolated_node_has_empty_neighbors(self, triangle_graph):
    edge_index, num_nodes = triangle_graph
    adj = BaseHeuristicPredictor._build_adj(edge_index, num_nodes)
    assert adj[3] == set()  # node 3 is isolated

  def test_directed_edges_become_undirected(self):
    """Only one direction given; adj should have both."""
    edge_index = torch.tensor([[0], [1]], dtype=torch.long)
    adj = BaseHeuristicPredictor._build_adj(edge_index, num_nodes=3)
    assert 1 in adj[0]
    assert 0 in adj[1]

  def test_duplicate_edges_do_not_inflate_degree(self):
    """Same edge listed twice; degree should still be 1."""
    edge_index = torch.tensor([[0, 0], [1, 1]], dtype=torch.long)
    adj = BaseHeuristicPredictor._build_adj(edge_index, num_nodes=2)
    assert len(adj[0]) == 1
    assert len(adj[1]) == 1

  def test_all_nodes_present_in_adj(self, triangle_graph):
    edge_index, num_nodes = triangle_graph
    adj = BaseHeuristicPredictor._build_adj(edge_index, num_nodes)
    assert set(adj.keys()) == set(range(num_nodes))

  def test_star_hub_has_all_leaves(self, star_graph):
    edge_index, num_nodes = star_graph
    adj = BaseHeuristicPredictor._build_adj(edge_index, num_nodes)
    assert adj[0] == {1, 2, 3, 4}
    for leaf in range(1, 5):
      assert adj[leaf] == {0}


# ── AdamicAdar ─────────────────────────────────────────────────────────────────

class TestAdamicAdar:
  def test_no_common_neighbors_scores_zero(self, triangle_graph):
    edge_index, num_nodes = triangle_graph
    pred = AdamicAdarPredictor(edge_index, num_nodes)
    # Node 3 is isolated — no common neighbours with 0
    assert pred.score_pair(0, 3) == pytest.approx(0.0)
    assert pred.score_pair(3, 0) == pytest.approx(0.0)

  def test_triangle_common_neighbor_degree_2(self, triangle_graph):
    """Nodes 0 & 1 share neighbour 2, deg(2)=2. AA = 1/log(2)."""
    edge_index, num_nodes = triangle_graph
    pred = AdamicAdarPredictor(edge_index, num_nodes)
    expected = 1.0 / np.log(2)
    assert pred.score_pair(0, 1) == pytest.approx(expected, rel=1e-5)

  def test_star_pair_score(self, star_graph):
    """Leaves 1 & 2 share hub 0, deg(0)=4. AA = 1/log(4)."""
    edge_index, num_nodes = star_graph
    pred = AdamicAdarPredictor(edge_index, num_nodes)
    expected = 1.0 / np.log(4)
    assert pred.score_pair(1, 2) == pytest.approx(expected, rel=1e-5)

  def test_path_endpoints_share_middle_node(self, path_graph):
    """Nodes 0 & 2 share neighbour 1, deg(1)=2. AA = 1/log(2)."""
    edge_index, num_nodes = path_graph
    pred = AdamicAdarPredictor(edge_index, num_nodes)
    expected = 1.0 / np.log(2)
    assert pred.score_pair(0, 2) == pytest.approx(expected, rel=1e-5)

  def test_non_adjacent_path_nodes_score_zero(self, path_graph):
    """Nodes 0 & 3 have no common neighbours on a path of length 3."""
    edge_index, num_nodes = path_graph
    pred = AdamicAdarPredictor(edge_index, num_nodes)
    assert pred.score_pair(0, 3) == pytest.approx(0.0)

  def test_symmetry(self, star_graph):
    edge_index, num_nodes = star_graph
    pred = AdamicAdarPredictor(edge_index, num_nodes)
    assert pred.score_pair(1, 2) == pytest.approx(pred.score_pair(2, 1))

  def test_isolated_pair_scores_zero(self, triangle_graph):
    edge_index, num_nodes = triangle_graph
    pred = AdamicAdarPredictor(edge_index, num_nodes)
    assert pred.score_pair(3, 3) == pytest.approx(0.0)

  def test_multiple_common_neighbors_summed(self):
    """Build a graph where pair (0,1) has two common neighbours."""
    # 0-2, 0-3, 1-2, 1-3; plus 0-1 (doesn't affect common neighbours)
    edge_index = torch.tensor(
      [[0, 0, 0, 1, 1, 1, 2, 2, 3, 3],
       [1, 2, 3, 0, 2, 3, 0, 1, 0, 1]], dtype=torch.long
    )
    pred = AdamicAdarPredictor(edge_index, num_nodes=4)
    # deg(2) = deg(3) = 2 each; expected = 2 * (1/log(2))
    expected = 2.0 / np.log(2)
    assert pred.score_pair(0, 1) == pytest.approx(expected, rel=1e-5)


# ── ResourceAllocation ────────────────────────────────────────────────────────

class TestResourceAllocation:
  def test_no_common_neighbors_scores_zero(self, triangle_graph):
    edge_index, num_nodes = triangle_graph
    pred = ResourceAllocationPredictor(edge_index, num_nodes)
    assert pred.score_pair(0, 3) == pytest.approx(0.0)

  def test_triangle_common_neighbor_degree_2(self, triangle_graph):
    """Nodes 0 & 1 share neighbour 2, deg(2)=2. RA = 1/2 = 0.5."""
    edge_index, num_nodes = triangle_graph
    pred = ResourceAllocationPredictor(edge_index, num_nodes)
    assert pred.score_pair(0, 1) == pytest.approx(0.5)

  def test_star_pair_score(self, star_graph):
    """Leaves 1 & 2 share hub 0, deg(0)=4. RA = 1/4 = 0.25."""
    edge_index, num_nodes = star_graph
    pred = ResourceAllocationPredictor(edge_index, num_nodes)
    assert pred.score_pair(1, 2) == pytest.approx(0.25)

  def test_symmetry(self, star_graph):
    edge_index, num_nodes = star_graph
    pred = ResourceAllocationPredictor(edge_index, num_nodes)
    assert pred.score_pair(1, 2) == pytest.approx(pred.score_pair(2, 1))

  def test_ra_differs_from_aa_on_high_degree_hub(self, star_graph):
    """On a high-degree hub, RA and AA produce different scores."""
    edge_index, num_nodes = star_graph
    aa = AdamicAdarPredictor(edge_index, num_nodes)
    ra = ResourceAllocationPredictor(edge_index, num_nodes)
    # AA penalises less harshly than RA for deg > e (~2.72)
    assert aa.score_pair(1, 2) != pytest.approx(ra.score_pair(1, 2))

  def test_multiple_common_neighbors_summed(self):
    edge_index = torch.tensor(
      [[0, 0, 0, 1, 1, 1, 2, 2, 3, 3],
       [1, 2, 3, 0, 2, 3, 0, 1, 0, 1]], dtype=torch.long
    )
    pred = ResourceAllocationPredictor(edge_index, num_nodes=4)
    # deg(2) = deg(3) = 2; expected = 1/2 + 1/2 = 1.0
    assert pred.score_pair(0, 1) == pytest.approx(1.0)


# ── score_batch / score_edges ─────────────────────────────────────────────────

class TestScoreBatch:
  def test_batch_matches_individual_calls(self, triangle_graph):
    edge_index, num_nodes = triangle_graph
    pred = AdamicAdarPredictor(edge_index, num_nodes)

    pairs = [(0, 1), (1, 2), (0, 3)]
    sources = torch.tensor([p[0] for p in pairs])
    targets = torch.tensor([p[1] for p in pairs])

    batch_scores = pred.score_batch(sources, targets)
    individual_scores = [pred.score_pair(u, v) for u, v in pairs]

    for i, expected in enumerate(individual_scores):
      assert batch_scores[i].item() == pytest.approx(expected, rel=1e-5)

  def test_score_edges_matches_score_batch(self, star_graph):
    edge_index, num_nodes = star_graph
    pred = ResourceAllocationPredictor(edge_index, num_nodes)

    edge_label_index = torch.tensor([[1, 2, 3], [2, 3, 4]], dtype=torch.long)
    result = pred.score_edges(edge_label_index)
    expected = pred.score_batch(edge_label_index[0], edge_label_index[1])
    assert torch.allclose(result, expected)

  def test_empty_edge_batch_returns_empty_tensor(self, triangle_graph):
    edge_index, num_nodes = triangle_graph
    pred = AdamicAdarPredictor(edge_index, num_nodes)
    empty = torch.zeros(2, 0, dtype=torch.long)
    result = pred.score_edges(empty)
    assert result.shape == (0,)

  def test_score_output_is_float_tensor(self, triangle_graph):
    edge_index, num_nodes = triangle_graph
    pred = AdamicAdarPredictor(edge_index, num_nodes)
    edge_label_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    result = pred.score_edges(edge_label_index)
    assert result.dtype == torch.float32 or result.dtype == torch.float64


# ── Class attribute contract ──────────────────────────────────────────────────

class TestClassAttributes:
  @pytest.mark.parametrize("cls", CONCRETE_PREDICTORS)
  def test_key_is_non_empty_string(self, cls):
    assert isinstance(cls.KEY, str) and len(cls.KEY) > 0

  @pytest.mark.parametrize("cls", CONCRETE_PREDICTORS)
  def test_name_is_non_empty_string(self, cls):
    assert isinstance(cls.NAME, str) and len(cls.NAME) > 0

  @pytest.mark.parametrize("cls", CONCRETE_PREDICTORS)
  def test_description_is_substantial(self, cls):
    assert isinstance(cls.DESCRIPTION, str) and len(cls.DESCRIPTION) > 50

  @pytest.mark.parametrize("cls", CONCRETE_PREDICTORS)
  def test_formula_is_non_empty_string(self, cls):
    assert isinstance(cls.FORMULA, str) and len(cls.FORMULA) > 0

  def test_keys_are_unique_across_predictors(self):
    keys = [cls.KEY for cls in CONCRETE_PREDICTORS]
    assert len(keys) == len(set(keys)), "Predictor KEYs must be unique"

  def test_names_are_unique_across_predictors(self):
    names = [cls.NAME for cls in CONCRETE_PREDICTORS]
    assert len(names) == len(set(names))

  @pytest.mark.parametrize("cls", CONCRETE_PREDICTORS)
  def test_is_subclass_of_base(self, cls):
    assert issubclass(cls, BaseHeuristicPredictor)
