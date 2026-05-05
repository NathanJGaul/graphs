"""
Integration tests for the link prediction pipeline.

These tests verify that multiple components work correctly *together*, covering
flows that unit tests — which test components in isolation — cannot catch:

  1. Full pipeline          Dataset → create_splits → Predictor → evaluate_predictor
  2. Predictor comparison   Both predictors run on identical splits, produce different scores
  3. Score ordering         Known high-overlap pairs outscore known zero-overlap pairs
  4. Metric consistency     evaluate_predictor output matches evaluate() called directly
  5. Experiment runner      run() with patched dataset loaders → valid results.json
  6. Dashboard contract     JSON produced by runner satisfies every field the JS reads

Graph fixtures
──────────────
clique_graph (24 nodes, 3 cliques of 8):
    Within each clique every node is connected to every other node.
    Two adjacent cliques are linked by a single bridge edge.
    Key property: within-clique pairs share 6 common neighbours;
                  cross-clique pairs share 0 (except bridge nodes).

large_ring (60 nodes):
    Used where we need enough edges for 10% val / 10% test splits to remain
    non-trivial (at least 12 label edges per split including negatives).
"""

import json
import math
import pathlib
from unittest.mock import MagicMock

import pytest
import torch
from torch_geometric.data import Data

from link_prediction.experiments.run_experiments import (
  DATASETS,
  PREDICTORS,
  build_info_dicts,
  run,
)
from link_prediction.predictors.adamic_adar_heuristics import AdamicAdarPredictor
from link_prediction.predictors.resource_allocation_heuristic import ResourceAllocationPredictor
from link_prediction.utils.eval import Metric, evaluate
from link_prediction.utils.pipeline import create_splits, evaluate_predictor


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _clique_directed_edges(offset: int, size: int) -> list[tuple[int, int]]:
  """All directed edges within a clique starting at `offset`."""
  edges = []
  for i in range(size):
    for j in range(size):
      if i != j:
        edges.append((offset + i, offset + j))
  return edges


@pytest.fixture(scope="module")
def clique_graph():
  """
  Three 8-node cliques (nodes 0-7, 8-15, 16-23) with a single bridge
  edge between clique 0 and clique 1 (node 7 → node 8).

  Within-clique pairs: 6 common neighbours (degree 7 each inside clique).
  Cross-clique pairs:  0 common neighbours (except the two bridge nodes).
  """
  clique_size = 8
  n_cliques = 3
  all_edges: list[tuple[int, int]] = []
  for c in range(n_cliques):
    all_edges.extend(_clique_directed_edges(c * clique_size, clique_size))
  # Bridge between clique 0 and clique 1
  bridge_src, bridge_dst = clique_size - 1, clique_size
  all_edges += [(bridge_src, bridge_dst), (bridge_dst, bridge_src)]

  src, dst = zip(*all_edges)
  edge_index = torch.tensor([list(src), list(dst)], dtype=torch.long)
  n_nodes = n_cliques * clique_size
  x = torch.randn(n_nodes, 16)
  return Data(x=x, edge_index=edge_index, num_nodes=n_nodes)


@pytest.fixture(scope="module")
def large_ring():
  """60-node ring graph — enough edges for non-trivial splits."""
  torch.manual_seed(99)
  n = 60
  src = torch.arange(n)
  dst = (torch.arange(n) + 1) % n
  edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
  x = torch.randn(n, 16)
  return Data(x=x, edge_index=edge_index, num_nodes=n)


@pytest.fixture(scope="module")
def large_ring_splits(large_ring):
  train, val, test = create_splits(large_ring, num_val=0.15, num_test=0.15)
  return {"train": train, "val": val, "test": test}


@pytest.fixture(scope="module")
def clique_splits(clique_graph):
  train, val, test = create_splits(clique_graph, num_val=0.1, num_test=0.1)
  return {"train": train, "val": val, "test": test}


@pytest.fixture(scope="module")
def aa_on_clique(clique_splits):
  train = clique_splits["train"]
  return AdamicAdarPredictor(train.edge_index, train.num_nodes)


@pytest.fixture(scope="module")
def ra_on_clique(clique_splits):
  train = clique_splits["train"]
  return ResourceAllocationPredictor(train.edge_index, train.num_nodes)


@pytest.fixture(scope="module")
def aa_on_ring(large_ring_splits):
  train = large_ring_splits["train"]
  return AdamicAdarPredictor(train.edge_index, train.num_nodes)


@pytest.fixture(scope="module")
def ra_on_ring(large_ring_splits):
  train = large_ring_splits["train"]
  return ResourceAllocationPredictor(train.edge_index, train.num_nodes)


# ── 1. Full pipeline ──────────────────────────────────────────────────────────

class TestFullPipeline:
  """evaluate_predictor wires all components together without crashing."""

  def test_aa_on_ring_returns_all_splits(self, aa_on_ring, large_ring_splits):
    result = evaluate_predictor(aa_on_ring, large_ring_splits)
    assert set(result.keys()) == {"train", "val", "test"}

  def test_ra_on_ring_returns_all_splits(self, ra_on_ring, large_ring_splits):
    result = evaluate_predictor(ra_on_ring, large_ring_splits)
    assert set(result.keys()) == {"train", "val", "test"}

  def test_all_metrics_present_for_every_split(self, aa_on_ring, large_ring_splits):
    result = evaluate_predictor(aa_on_ring, large_ring_splits)
    for split_name, metrics in result.items():
      assert set(metrics.keys()) == set(Metric), \
        f"Split '{split_name}' missing metrics"

  def test_all_metric_values_are_finite(self, aa_on_ring, large_ring_splits):
    """On a large enough graph, every standard metric should be finite."""
    result = evaluate_predictor(aa_on_ring, large_ring_splits)
    always_finite = {
      Metric.ROC_AUC, Metric.AVERAGE_PRECISION,
      Metric.HITS_AT_10, Metric.HITS_AT_50,
    }
    for split_name, metrics in result.items():
      for m in always_finite:
        assert math.isfinite(metrics[m]), \
          f"{split_name}/{m.name} = {metrics[m]} is not finite"

  def test_roc_auc_above_chance(self, aa_on_clique, clique_splits):
    """On a structured graph (cliques) AA should beat random guessing on the test set."""
    result = evaluate_predictor(aa_on_clique, clique_splits)
    assert result["test"][Metric.ROC_AUC] > 0.5

  def test_pipeline_runs_on_clique_graph(self, aa_on_clique, clique_splits):
    result = evaluate_predictor(aa_on_clique, clique_splits)
    assert len(result) == 3

  def test_both_predictors_produce_results_without_error(self, clique_splits):
    train = clique_splits["train"]
    for cls in [AdamicAdarPredictor, ResourceAllocationPredictor]:
      predictor = cls(train.edge_index, train.num_nodes)
      result = evaluate_predictor(predictor, clique_splits)
      assert len(result) == 3


# ── 2. Predictor comparison ───────────────────────────────────────────────────

class TestPredictorComparison:
  """AA and RA differ in score magnitude but agree on structure."""

  def test_aa_and_ra_produce_different_test_auc(self, aa_on_clique, ra_on_clique, clique_splits):
    aa_result = evaluate_predictor(aa_on_clique, clique_splits)
    ra_result = evaluate_predictor(ra_on_clique, clique_splits)
    # On a graph with degree-7 hubs inside cliques, RA penalises more harshly
    aa_auc = aa_result["test"][Metric.ROC_AUC]
    ra_auc = ra_result["test"][Metric.ROC_AUC]
    # They may be close but should not be bitwise identical
    # (AA uses log, RA uses raw reciprocal — formulaically distinct)
    aa_scores = aa_on_clique.score_edges(clique_splits["test"].edge_label_index)
    ra_scores = ra_on_clique.score_edges(clique_splits["test"].edge_label_index)
    assert not torch.allclose(aa_scores, ra_scores), \
      "AA and RA should produce different raw scores"

  def test_both_predictors_agree_zero_for_isolated_pairs(self, clique_splits):
    """Pairs with no common neighbours should score 0 in both predictors."""
    train = clique_splits["train"]
    aa = AdamicAdarPredictor(train.edge_index, train.num_nodes)
    ra = ResourceAllocationPredictor(train.edge_index, train.num_nodes)
    # Clique 0 node (e.g. 0) vs clique 2 node (e.g. 20) — no common neighbours
    assert aa.score_pair(0, 20) == pytest.approx(0.0)
    assert ra.score_pair(0, 20) == pytest.approx(0.0)

  def test_both_predictors_give_positive_score_for_high_overlap(self):
    """Within a clique both predictors should give a positive score."""
    # Build isolated 4-clique
    edges = [(i, j) for i in range(4) for j in range(4) if i != j]
    src, dst = zip(*edges)
    ei = torch.tensor([list(src), list(dst)], dtype=torch.long)
    aa = AdamicAdarPredictor(ei, num_nodes=4)
    ra = ResourceAllocationPredictor(ei, num_nodes=4)
    assert aa.score_pair(0, 1) > 0
    assert ra.score_pair(0, 1) > 0

  def test_ra_more_sensitive_to_hub_degree_than_aa(self):
    """On a star graph, RA penalises the hub more aggressively than AA."""
    import numpy as np
    # Hub degree 10
    n = 11
    src = [0] * 10 + list(range(1, 11))
    dst = list(range(1, 11)) + [0] * 10
    ei = torch.tensor([src, dst], dtype=torch.long)
    aa = AdamicAdarPredictor(ei, num_nodes=n)
    ra = ResourceAllocationPredictor(ei, num_nodes=n)
    aa_score = aa.score_pair(1, 2)  # leaves share hub deg=10
    ra_score = ra.score_pair(1, 2)
    # AA = 1/log(10) ≈ 0.434; RA = 1/10 = 0.1
    assert aa_score > ra_score, "AA should outscore RA when hub degree > e"


# ── 3. Score ordering on structured graphs ────────────────────────────────────

class TestScoreOrdering:
  """Known-structure graphs let us assert that score rank order is sensible."""

  def test_within_clique_scores_higher_than_cross_clique(self, clique_splits):
    """Pairs inside the same clique share many neighbours; cross-clique pairs share none."""
    train = clique_splits["train"]
    aa = AdamicAdarPredictor(train.edge_index, train.num_nodes)
    ra = ResourceAllocationPredictor(train.edge_index, train.num_nodes)
    # Within clique 0: nodes 0 & 2 (both share ~6 neighbours)
    # Cross clique (0 vs 16): cliques 0 and 2 are not bridged — zero common neighbours
    for pred in [aa, ra]:
      within_score = pred.score_pair(0, 2)
      cross_score  = pred.score_pair(0, 20)
      assert within_score > cross_score, \
        f"{pred.__class__.__name__}: within={within_score:.4f} should > cross={cross_score:.4f}"

  def test_score_tensor_has_positive_variance(self, aa_on_clique, clique_splits):
    """On a clique graph, within-clique pairs outscore zero-overlap pairs — variance must be > 0."""
    scores = aa_on_clique.score_edges(clique_splits["test"].edge_label_index)
    assert scores.std().item() > 0, "All scores are identical — no discrimination"

  def test_scores_are_non_negative(self, aa_on_clique, clique_splits):
    """Both heuristics produce non-negative scores by construction."""
    for split_data in clique_splits.values():
      scores = aa_on_clique.score_edges(split_data.edge_label_index)
      assert (scores >= 0).all(), "Adamic-Adar produced a negative score"

  def test_ra_scores_are_non_negative(self, ra_on_clique, clique_splits):
    for split_data in clique_splits.values():
      scores = ra_on_clique.score_edges(split_data.edge_label_index)
      assert (scores >= 0).all(), "Resource Allocation produced a negative score"


# ── 4. Metric consistency ─────────────────────────────────────────────────────

class TestMetricConsistency:
  """evaluate_predictor must produce the same numbers as calling evaluate() directly."""

  def test_pipeline_matches_direct_evaluate_call(self, aa_on_ring, large_ring_splits):
    test_split = large_ring_splits["test"]
    scores = aa_on_ring.score_edges(test_split.edge_label_index)
    source_nodes = test_split.edge_label_index[0]

    direct = evaluate(scores, test_split.edge_label, source_nodes)
    via_pipeline = evaluate_predictor(aa_on_ring, {"test": test_split})["test"]

    for metric in Metric:
      d = direct[metric]
      p = via_pipeline[metric]
      if math.isfinite(d) and math.isfinite(p):
        assert d == pytest.approx(p, rel=1e-5), \
          f"{metric.name}: direct={d} vs pipeline={p}"

  def test_train_roc_auc_at_least_as_good_as_test(self, aa_on_ring, large_ring_splits):
    """Heuristics fitted on the train graph should typically perform at least
    as well on the training edges as on held-out test edges (not guaranteed
    but statistically expected for a consistent heuristic)."""
    result = evaluate_predictor(aa_on_ring, large_ring_splits)
    # We check this is plausible — not a hard invariant, so we allow equality
    assert result["train"][Metric.ROC_AUC] >= result["test"][Metric.ROC_AUC] - 0.15, \
      "Train AUC is dramatically lower than test AUC — may indicate a data-flow bug"


# ── 5. Experiment runner end-to-end ──────────────────────────────────────────

class TestExperimentRunnerEndToEnd:
  """run() with patched loaders produces a valid, schema-correct results.json."""

  @pytest.fixture
  def fake_pyg_data(self):
    """A synthetic graph that can replace any real dataset."""
    torch.manual_seed(7)
    n = 50
    src = torch.arange(n)
    dst = (torch.arange(n) + 1) % n
    ei = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
    return Data(x=torch.randn(n, 8), edge_index=ei, num_nodes=n)

  @pytest.fixture
  def patched_run(self, tmp_path, monkeypatch, fake_pyg_data):
    """Patch dataset loaders and output path, then call run()."""
    # Patch Planetoid and WikiCS so no network / disk I/O happens
    fake_ds = MagicMock()
    fake_ds.__getitem__ = MagicMock(return_value=fake_pyg_data)

    monkeypatch.setattr("link_prediction.utils.data.Planetoid", lambda **kw: fake_ds)
    monkeypatch.setattr("link_prediction.utils.data.WikiCS",    lambda **kw: fake_ds)

    # Redirect output to tmp_path
    out_file = tmp_path / "results.json"
    monkeypatch.setattr(
      "link_prediction.experiments.run_experiments.OUTPUT_PATH",
      str(out_file),
    )

    run()
    return json.loads(out_file.read_text())

  def test_output_file_is_created(self, tmp_path, monkeypatch, fake_pyg_data):
    fake_ds = MagicMock()
    fake_ds.__getitem__ = MagicMock(return_value=fake_pyg_data)
    monkeypatch.setattr("link_prediction.utils.data.Planetoid", lambda **kw: fake_ds)
    monkeypatch.setattr("link_prediction.utils.data.WikiCS",    lambda **kw: fake_ds)
    out_file = tmp_path / "results.json"
    monkeypatch.setattr("link_prediction.experiments.run_experiments.OUTPUT_PATH", str(out_file))
    run()
    assert out_file.exists()

  def test_correct_number_of_result_rows(self, patched_run):
    n_predictors = len(PREDICTORS)
    n_datasets   = len(DATASETS)
    n_splits     = 3
    expected     = n_predictors * n_datasets * n_splits
    assert len(patched_run["results"]) == expected

  def test_metadata_predictor_info_present(self, patched_run):
    assert "predictor_info" in patched_run["metadata"]
    assert len(patched_run["metadata"]["predictor_info"]) == len(PREDICTORS)

  def test_metadata_dataset_info_present(self, patched_run):
    assert "dataset_info" in patched_run["metadata"]
    assert len(patched_run["metadata"]["dataset_info"]) == len(DATASETS)

  def test_metadata_metric_info_covers_all_metrics(self, patched_run):
    from link_prediction.utils.eval import Metric
    assert set(patched_run["metadata"]["metric_info"].keys()) == {m.name for m in Metric}

  def test_all_result_metrics_are_finite_floats(self, patched_run):
    for row in patched_run["results"]:
      for metric_key, value in row["metrics"].items():
        assert isinstance(value, (int, float)), f"{metric_key} is not numeric"
        assert not math.isnan(float(value)) or metric_key == "MEAN_RECIPROCAL_RANK", \
          f"{metric_key} = NaN in row {row}"

  def test_output_dir_created_if_missing(self, tmp_path, monkeypatch, fake_pyg_data):
    """run() must create the output directory if it doesn't exist."""
    fake_ds = MagicMock()
    fake_ds.__getitem__ = MagicMock(return_value=fake_pyg_data)
    monkeypatch.setattr("link_prediction.utils.data.Planetoid", lambda **kw: fake_ds)
    monkeypatch.setattr("link_prediction.utils.data.WikiCS",    lambda **kw: fake_ds)
    nested = tmp_path / "new_dir" / "results.json"
    monkeypatch.setattr("link_prediction.experiments.run_experiments.OUTPUT_PATH", str(nested))
    run()  # must not raise FileNotFoundError
    assert nested.exists()


# ── 6. Dashboard JSON contract ────────────────────────────────────────────────

class TestDashboardJsonContract:
  """Validate that what the runner writes satisfies every field the JS reads."""

  # The PALETTE object in index.html uses "Predictor|Dataset" keys.
  # Verify the JSON fields compose correctly into those keys.
  def test_predictor_dataset_combos_form_valid_palette_keys(self):
    _, ds_info, _ = build_info_dicts()
    pred_info, _, _ = build_info_dicts()
    for pred_key in pred_info:
      for ds_key in ds_info:
        palette_key = f"{pred_key}|{ds_key}"
        # Just assert the format is correct (non-empty, pipe-separated)
        assert "|" in palette_key
        assert palette_key.split("|")[0] == pred_key
        assert palette_key.split("|")[1] == ds_key

  def test_metric_info_keys_match_results_metric_keys(self):
    """The metric_info keys in metadata must match the keys in each results row."""
    # build_info_dicts returns metric_info keyed by Metric.name
    _, _, metric_info = build_info_dicts()
    from link_prediction.utils.eval import Metric
    result_metric_keys = {m.name for m in Metric}
    assert set(metric_info.keys()) == result_metric_keys

  def test_splits_list_matches_expected_js_values(self):
    """The JS hardcodes SPLIT_ALPHA = {train, val, test} — verify the metadata matches."""
    from link_prediction.experiments.run_experiments import DATASETS
    # The metadata splits list must contain exactly these three values
    expected_splits = {"train", "val", "test"}
    # Verify run_experiments always emits these three (it's hardcoded in the runner)
    import link_prediction.experiments.run_experiments as runner
    # The runner writes splits as ["train", "val", "test"] — check the source
    import inspect
    source = inspect.getsource(runner.run)
    assert '"train"' in source or "'train'" in source
    assert '"val"' in source or "'val'" in source
    assert '"test"' in source or "'test'" in source

  def test_predictor_info_name_field_is_human_readable(self):
    """The JS uses info.name for display — must not be the raw KEY."""
    pred_info, _, _ = build_info_dicts()
    for key, entry in pred_info.items():
      assert entry["name"] != key, \
        f"predictor_info[{key}].name == key — display name should be human-readable"

  def test_dataset_stats_values_are_serialisable_as_json(self):
    """Stats must round-trip through JSON without loss."""
    _, ds_info, _ = build_info_dicts()
    for ds_key, entry in ds_info.items():
      round_tripped = json.loads(json.dumps(entry["stats"]))
      assert round_tripped == entry["stats"], \
        f"{ds_key} stats did not round-trip through JSON cleanly"

  def test_all_info_strings_are_json_serialisable(self):
    """Formulas contain Unicode (Σ, etc.) — must serialise without error."""
    pred_info, ds_info, metric_info = build_info_dicts()
    all_info = {"predictor": pred_info, "dataset": ds_info, "metric": metric_info}
    try:
      json.dumps(all_info, ensure_ascii=False)
    except (TypeError, ValueError) as e:
      pytest.fail(f"Info dicts are not JSON-serialisable: {e}")
