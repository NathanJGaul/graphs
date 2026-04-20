"""
Performance and smoke tests.

These tests guard against O(N²) regressions in adjacency building and scoring,
and verify the full pipeline completes in a reasonable time on cached datasets.

Run all:
    uv run pytest tests/test_performance.py -v --benchmark-disable

Run benchmarks only:
    uv run pytest tests/test_performance.py --benchmark-only

Skip slow tests (no real dataset):
    uv run pytest tests/test_performance.py -m "not slow"

Dependencies:
    uv add --dev pytest-benchmark
"""

import time

import pytest
import torch

from link_prediction.predictors.adamic_adar_heuristics import AdamicAdarPredictor
from link_prediction.predictors.base_predictor import BaseHeuristicPredictor
from link_prediction.predictors.resource_allocation_heuristic import ResourceAllocationPredictor


# ── Graph generators ──────────────────────────────────────────────────────────

def _ring_edge_index(n: int) -> torch.Tensor:
  """Ring graph: node i connected to (i+1) % n."""
  src = torch.arange(n)
  dst = (torch.arange(n) + 1) % n
  return torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])


def _dense_edge_index(n: int) -> torch.Tensor:
  """Complete graph K_n (every pair connected)."""
  pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
  if not pairs:
    return torch.zeros(2, 0, dtype=torch.long)
  src, dst = zip(*pairs)
  ei = torch.tensor([list(src), list(dst)], dtype=torch.long)
  # Add reverse edges
  return torch.cat([ei, ei.flip(0)], dim=1)


def _star_edge_index(n: int) -> torch.Tensor:
  """Star graph: node 0 connected to all others."""
  spokes = torch.arange(1, n)
  hub = torch.zeros(n - 1, dtype=torch.long)
  return torch.stack([
    torch.cat([hub, spokes]),
    torch.cat([spokes, hub]),
  ])


# ── Adjacency building benchmarks ─────────────────────────────────────────────

class TestAdjacencyBuildPerformance:
  def test_ring_100_nodes(self, benchmark):
    ei = _ring_edge_index(100)
    benchmark(BaseHeuristicPredictor._build_adj, ei, 100)

  def test_ring_1000_nodes(self, benchmark):
    ei = _ring_edge_index(1000)
    benchmark(BaseHeuristicPredictor._build_adj, ei, 1000)

  def test_dense_50_nodes(self, benchmark):
    ei = _dense_edge_index(50)
    benchmark(BaseHeuristicPredictor._build_adj, ei, 50)

  def test_star_1000_nodes(self, benchmark):
    ei = _star_edge_index(1000)
    benchmark(BaseHeuristicPredictor._build_adj, ei, 1000)


# ── score_batch benchmarks ────────────────────────────────────────────────────

class TestScoreBatchPerformance:
  @pytest.fixture(scope="class")
  def triangle_pred_aa(self):
    """AA predictor on a 50-node dense graph."""
    n = 50
    ei = _dense_edge_index(n)
    return AdamicAdarPredictor(ei, n)

  @pytest.fixture(scope="class")
  def triangle_pred_ra(self):
    n = 50
    ei = _dense_edge_index(n)
    return ResourceAllocationPredictor(ei, n)

  def test_aa_score_batch_100_pairs(self, benchmark, triangle_pred_aa):
    src = torch.randint(0, 50, (100,))
    dst = torch.randint(0, 50, (100,))
    benchmark(triangle_pred_aa.score_batch, src, dst)

  def test_ra_score_batch_100_pairs(self, benchmark, triangle_pred_ra):
    src = torch.randint(0, 50, (100,))
    dst = torch.randint(0, 50, (100,))
    benchmark(triangle_pred_ra.score_batch, src, dst)

  def test_aa_score_batch_1000_pairs(self, benchmark, triangle_pred_aa):
    src = torch.randint(0, 50, (1000,))
    dst = torch.randint(0, 50, (1000,))
    benchmark(triangle_pred_aa.score_batch, src, dst)


# ── Timing assertions (non-benchmark) ────────────────────────────────────────

class TestTimingGuards:
  def test_adj_build_1000_nodes_ring_under_1s(self):
    ei = _ring_edge_index(1000)
    start = time.perf_counter()
    BaseHeuristicPredictor._build_adj(ei, 1000)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"_build_adj 1000-node ring took {elapsed:.3f}s (> 1s)"

  def test_aa_score_batch_1000_pairs_ring_under_2s(self):
    n = 500
    ei = _ring_edge_index(n)
    pred = AdamicAdarPredictor(ei, n)
    src = torch.randint(0, n, (1000,))
    dst = torch.randint(0, n, (1000,))
    start = time.perf_counter()
    pred.score_batch(src, dst)
    elapsed = time.perf_counter() - start
    assert elapsed < 2.0, f"score_batch 1000 pairs took {elapsed:.3f}s (> 2s)"

  def test_dense_50_node_adj_build_under_500ms(self):
    ei = _dense_edge_index(50)
    start = time.perf_counter()
    BaseHeuristicPredictor._build_adj(ei, 50)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5, f"_build_adj dense-50 took {elapsed:.3f}s (> 500ms)"


# ── Smoke test: full pipeline on Cora (slow) ──────────────────────────────────

@pytest.mark.slow
class TestFullPipelineSmoke:
  def test_experiment_runner_completes_on_cora_under_120s(self, tmp_path, monkeypatch):
    """
    Smoke test: runs the full experiment on Cora (cached) and asserts it
    completes in under 120 seconds with valid output.
    """
    import os

    output_file = tmp_path / "results.json"
    monkeypatch.setattr(
      "link_prediction.experiments.run_experiments.OUTPUT_PATH",
      str(output_file),
    )

    from link_prediction.utils.data import DatasetName
    monkeypatch.setattr(
      "link_prediction.experiments.run_experiments.DATASETS",
      [DatasetName.CORA],
    )

    import json

    from link_prediction.experiments.run_experiments import run

    start = time.perf_counter()
    run()
    elapsed = time.perf_counter() - start

    assert output_file.exists(), "results.json was not written"
    with open(output_file, encoding="utf-8") as f:
      data = json.load(f)
    assert len(data["results"]) > 0
    assert elapsed < 120.0, f"Full Cora pipeline took {elapsed:.1f}s (> 120s)"
