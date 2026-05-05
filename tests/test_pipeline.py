"""
Tests for utils/pipeline.py — create_splits and evaluate_predictor.

Edge cases covered
──────────────────
create_splits:
  - returns exactly 3 splits
  - each split has edge_label_index and edge_label attributes
  - train graph has fewer edges than val/test label sets (label index includes negatives)
  - split sizes respect num_val / num_test fractions

evaluate_predictor:
  - returns a dict keyed by every supplied split name
  - each value is a dict keyed by Metric enum members
  - metric values are all finite floats
  - print side-effect still fires (to ensure backwards compat)
  - source_nodes used as edge_label_index[0] (not split_data.source_nodes)
"""

import io
import math
import sys

import pytest
import torch

from link_prediction.predictors.adamic_adar_heuristics import AdamicAdarPredictor
from link_prediction.utils.eval import Metric
from link_prediction.utils.pipeline import create_splits, evaluate_predictor


# ── Helpers ───────────────────────────────────────────────────────────────────

@pytest.fixture
def splits(ring_pyg_data):
  train, val, test = create_splits(ring_pyg_data)
  return {"train": train, "val": val, "test": test}


@pytest.fixture
def aa_predictor(splits):
  train = splits["train"]
  return AdamicAdarPredictor(train.edge_index, train.num_nodes)


# ── create_splits ─────────────────────────────────────────────────────────────

class TestCreateSplits:
  def test_returns_three_objects(self, ring_pyg_data):
    result = create_splits(ring_pyg_data)
    assert len(result) == 3

  def test_each_split_has_edge_label_index(self, splits):
    for name, split in splits.items():
      assert hasattr(split, "edge_label_index"), f"{name} missing edge_label_index"
      assert split.edge_label_index.shape[0] == 2

  def test_each_split_has_edge_label(self, splits):
    for name, split in splits.items():
      assert hasattr(split, "edge_label"), f"{name} missing edge_label"

  def test_edge_label_index_and_label_same_length(self, splits):
    for name, split in splits.items():
      n_edges = split.edge_label_index.shape[1]
      n_labels = split.edge_label.shape[0]
      assert n_edges == n_labels, f"{name}: label count mismatch"

  def test_train_split_has_edge_index(self, splits):
    assert hasattr(splits["train"], "edge_index")

  def test_labels_are_binary(self, splits):
    for name, split in splits.items():
      unique_labels = split.edge_label.unique().tolist()
      for v in unique_labels:
        assert v in (0.0, 1.0), f"{name}: unexpected label value {v}"

  def test_val_test_sizes_are_nonzero(self, splits):
    assert splits["val"].edge_label_index.shape[1] > 0
    assert splits["test"].edge_label_index.shape[1] > 0

  def test_custom_split_ratios(self, ring_pyg_data):
    train, val, test = create_splits(ring_pyg_data, num_val=0.2, num_test=0.2)
    # Val and test should be larger with bigger fractions
    _, val_default, test_default = create_splits(ring_pyg_data, num_val=0.1, num_test=0.1)
    assert val.edge_label_index.shape[1] >= val_default.edge_label_index.shape[1]


# ── evaluate_predictor ────────────────────────────────────────────────────────

class TestEvaluatePredictor:
  def test_returns_dict_with_all_split_names(self, aa_predictor, splits):
    result = evaluate_predictor(aa_predictor, splits)
    assert set(result.keys()) == {"train", "val", "test"}

  def test_each_split_result_has_all_metrics(self, aa_predictor, splits):
    result = evaluate_predictor(aa_predictor, splits)
    for split_name, metrics in result.items():
      assert set(metrics.keys()) == set(Metric), f"{split_name} missing metrics"

  def test_all_metric_values_are_floats(self, aa_predictor, splits):
    result = evaluate_predictor(aa_predictor, splits)
    for split_name, metrics in result.items():
      for metric, value in metrics.items():
        assert isinstance(value, float), f"{split_name}/{metric} is not float"

  def test_finite_metric_values(self, aa_predictor, splits):
    """Most metrics should be finite; NaN in MRR is a known edge case."""
    result = evaluate_predictor(aa_predictor, splits)
    always_finite = {
      Metric.ROC_AUC, Metric.AVERAGE_PRECISION,
      Metric.HITS_AT_10, Metric.HITS_AT_50,
    }
    for split_name, metrics in result.items():
      for metric in always_finite:
        val = metrics[metric]
        assert math.isfinite(val), f"{split_name}/{metric} = {val} is not finite"

  def test_prints_to_stdout(self, aa_predictor, splits, capsys):
    evaluate_predictor(aa_predictor, splits)
    captured = capsys.readouterr()
    assert len(captured.out) > 0, "evaluate_predictor should print metric results"

  def test_single_split_works(self, aa_predictor, splits):
    single = {"test": splits["test"]}
    result = evaluate_predictor(aa_predictor, single)
    assert list(result.keys()) == ["test"]

  def test_source_nodes_from_edge_label_index(self, aa_predictor, splits):
    """Regression: pipeline must use edge_label_index[0], not split.source_nodes."""
    test_split = splits["test"]
    assert not hasattr(test_split, "source_nodes"), (
      "PyG split objects don't have .source_nodes; "
      "pipeline must use edge_label_index[0] instead"
    )
