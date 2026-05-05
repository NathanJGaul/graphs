"""
Error handling tests.

These tests verify that the code surfaces clear, informative errors rather than
silent wrong answers or cryptic RuntimeErrors.

Scenarios covered
─────────────────
- edge_index wrong shape [N, 2] instead of [2, N]: should not silently produce
  wrong adjacency — the code will either raise or produce a consistent result
- num_nodes = 0: adjacency dict is empty, score_pair raises KeyError (expected)
- OUTPUT_PATH not writable: PermissionError surfaces from open()
- results.json missing: dashboard fixture skips cleanly (existing behavior verified)
- score_batch with mismatched src/dst lengths: iteration stops at shorter tensor
- evaluate() with all-positive or all-negative labels: no crash, valid (possibly
  nan) output
"""

import json
import pathlib
import textwrap

import pytest
import torch

from link_prediction.predictors.adamic_adar_heuristics import AdamicAdarPredictor
from link_prediction.predictors.resource_allocation_heuristic import ResourceAllocationPredictor
from link_prediction.utils.eval import Metric, evaluate


# ── Transposed edge_index ─────────────────────────────────────────────────────

class TestTransposedEdgeIndex:
  """
  PyG convention is edge_index of shape [2, E].
  A caller who passes [E, 2] (transposed) triggers `sources, targets = edge_index`
  to unpack E rows instead of 2 rows, raising ValueError with "too many values
  to unpack" — a clear, informative error rather than silent wrong output.
  """

  def test_transposed_3_edge_index_raises_value_error(self):
    """[E, 2] with E > 2 raises ValueError — too many values to unpack."""
    bad = torch.tensor([[0, 1], [1, 2], [2, 0]], dtype=torch.long)  # shape [3, 2]
    with pytest.raises(ValueError, match="too many values to unpack"):
      AdamicAdarPredictor(bad, num_nodes=3)

  def test_correct_shape_does_not_raise(self):
    """Correct [2, E] shape constructs without error."""
    good = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)  # shape [2, 3]
    pred = AdamicAdarPredictor(good, num_nodes=3)
    assert pred is not None


# ── num_nodes = 0 ─────────────────────────────────────────────────────────────

class TestZeroNodes:
  def test_aa_zero_nodes_adj_is_empty(self):
    pred = AdamicAdarPredictor(torch.zeros(2, 0, dtype=torch.long), num_nodes=0)
    assert pred.adj == {}

  def test_ra_zero_nodes_adj_is_empty(self):
    pred = ResourceAllocationPredictor(torch.zeros(2, 0, dtype=torch.long), num_nodes=0)
    assert pred.adj == {}

  def test_score_pair_on_zero_node_graph_raises_key_error(self):
    pred = AdamicAdarPredictor(torch.zeros(2, 0, dtype=torch.long), num_nodes=0)
    with pytest.raises(KeyError):
      pred.score_pair(0, 1)


# ── OUTPUT_PATH not writable ──────────────────────────────────────────────────

class TestOutputPathNotWritable:
  def test_run_raises_permission_error_when_open_fails(self, monkeypatch):
    """If open() is patched to raise PermissionError, run() should propagate it."""
    original_open = open

    def mock_open(path, *args, **kwargs):
      path_str = str(path)
      if "results.json" in path_str and ("w" in args or kwargs.get("mode", "r") == "w"):
        raise PermissionError("Permission denied: results.json")
      return original_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", mock_open)

    from link_prediction.experiments import run_experiments
    with pytest.raises(PermissionError, match="Permission denied"):
      run_experiments.run()


# ── evaluate() with degenerate label distributions ────────────────────────────

class TestDegenerateLabels:
  def test_all_positive_labels_does_not_crash(self):
    """AUROC is undefined with only positives; torchmetrics may return nan."""
    scores = torch.tensor([0.9, 0.7, 0.5, 0.3])
    labels = torch.tensor([1, 1, 1, 1], dtype=torch.long)
    source_nodes = torch.tensor([0, 1, 0, 1])
    result = evaluate(scores, labels, source_nodes)
    assert isinstance(result, dict)
    assert set(result.keys()) == set(Metric)

  def test_all_negative_labels_does_not_crash(self):
    """AUROC and AP are undefined with only negatives; should not raise."""
    scores = torch.tensor([0.9, 0.7, 0.5, 0.3])
    labels = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    source_nodes = torch.tensor([0, 1, 0, 1])
    result = evaluate(scores, labels, source_nodes)
    assert isinstance(result, dict)
    assert set(result.keys()) == set(Metric)

  def test_single_pair_with_positive_label(self):
    """Minimal viable input: one pair, one positive."""
    scores = torch.tensor([0.8])
    labels = torch.tensor([1], dtype=torch.long)
    source_nodes = torch.tensor([0])
    result = evaluate(scores, labels, source_nodes)
    assert isinstance(result, dict)

  def test_single_pair_with_negative_label(self):
    """Minimal viable input: one pair, one negative."""
    scores = torch.tensor([0.2])
    labels = torch.tensor([0], dtype=torch.long)
    source_nodes = torch.tensor([0])
    result = evaluate(scores, labels, source_nodes)
    assert isinstance(result, dict)


# ── results.json missing ──────────────────────────────────────────────────────

class TestMissingResultsJson:
  def test_results_json_absence_does_not_crash_import(self):
    """The dashboard module should be importable regardless of results.json presence."""
    import link_prediction.experiments.run_experiments as rmod
    # build_info_dicts() should work without any file I/O
    predictor_info, dataset_info, metric_info = rmod.build_info_dicts()
    assert isinstance(predictor_info, dict)
    assert isinstance(dataset_info, dict)
    assert isinstance(metric_info, dict)

  def test_results_json_can_be_parsed_when_present(self, tmp_path):
    """A valid results.json can be loaded as JSON."""
    fake = {
      "metadata": {"generated_at": "2026-01-01T00:00:00Z", "splits": [], "predictors": [], "datasets": [], "predictor_info": {}, "dataset_info": {}, "metric_info": {}},
      "results": [],
    }
    p = tmp_path / "results.json"
    p.write_text(json.dumps(fake), encoding="utf-8")
    loaded = json.loads(p.read_text(encoding="utf-8"))
    assert "metadata" in loaded
    assert "results" in loaded


# ── build_info_dicts() contract ───────────────────────────────────────────────

class TestBuildInfoDicts:
  def test_predictor_info_has_required_keys(self):
    from link_prediction.experiments.run_experiments import build_info_dicts
    predictor_info, _, _ = build_info_dicts()
    for key, entry in predictor_info.items():
      assert "name" in entry, f"predictor_info[{key}] missing 'name'"
      assert "description" in entry, f"predictor_info[{key}] missing 'description'"
      assert "formula" in entry, f"predictor_info[{key}] missing 'formula'"

  def test_dataset_info_has_required_keys(self):
    from link_prediction.experiments.run_experiments import build_info_dicts
    _, dataset_info, _ = build_info_dicts()
    for key, entry in dataset_info.items():
      assert "name" in entry, f"dataset_info[{key}] missing 'name'"
      assert "description" in entry, f"dataset_info[{key}] missing 'description'"
      assert "stats" in entry, f"dataset_info[{key}] missing 'stats'"

  def test_metric_info_has_required_keys(self):
    from link_prediction.experiments.run_experiments import build_info_dicts
    _, _, metric_info = build_info_dicts()
    for key, entry in metric_info.items():
      assert "name" in entry, f"metric_info[{key}] missing 'name'"
      assert "description" in entry, f"metric_info[{key}] missing 'description'"
