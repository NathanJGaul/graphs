"""
Tests for experiments/run_experiments.py — the registry and build_info_dicts().

Edge cases covered
──────────────────
PREDICTORS registry:
  - all entries are concrete subclasses of BaseHeuristicPredictor
  - all have non-empty KEY, NAME, DESCRIPTION, FORMULA
  - KEYs are unique (no accidental duplicates when adding new predictors)

DATASETS registry:
  - all entries are DatasetName members

build_info_dicts():
  - predictor_info covers all PREDICTORS
  - dataset_info covers all DATASETS
  - metric_info covers all Metric enum members
  - no field is an empty string
  - stats dict in dataset_info is non-empty
  - formula field in predictor_info is non-empty
  - metric descriptions are non-empty
  - new predictor added to PREDICTORS automatically appears in predictor_info
"""

import pytest

from link_prediction.experiments.run_experiments import (
  DATASETS,
  PREDICTORS,
  build_info_dicts,
)
from link_prediction.predictors.base_predictor import BaseHeuristicPredictor
from link_prediction.utils.data import DatasetName
from link_prediction.utils.eval import Metric


# ── PREDICTORS registry ───────────────────────────────────────────────────────

class TestPredictorRegistry:
  def test_registry_is_non_empty(self):
    assert len(PREDICTORS) > 0

  def test_all_are_base_subclasses(self):
    for cls in PREDICTORS:
      assert issubclass(cls, BaseHeuristicPredictor), \
        f"{cls.__name__} is not a BaseHeuristicPredictor subclass"

  def test_all_have_non_empty_key(self):
    for cls in PREDICTORS:
      assert cls.KEY, f"{cls.__name__}.KEY is empty"

  def test_all_have_non_empty_name(self):
    for cls in PREDICTORS:
      assert cls.NAME, f"{cls.__name__}.NAME is empty"

  def test_all_have_non_empty_description(self):
    for cls in PREDICTORS:
      assert cls.DESCRIPTION, f"{cls.__name__}.DESCRIPTION is empty"

  def test_all_have_non_empty_formula(self):
    for cls in PREDICTORS:
      assert cls.FORMULA, f"{cls.__name__}.FORMULA is empty"

  def test_keys_are_unique(self):
    keys = [cls.KEY for cls in PREDICTORS]
    assert len(keys) == len(set(keys)), "Duplicate KEYs in PREDICTORS"

  def test_classes_are_unique(self):
    assert len(PREDICTORS) == len(set(PREDICTORS)), "Duplicate classes in PREDICTORS"


# ── DATASETS registry ─────────────────────────────────────────────────────────

class TestDatasetRegistry:
  def test_registry_is_non_empty(self):
    assert len(DATASETS) > 0

  def test_all_are_dataset_name_members(self):
    for ds in DATASETS:
      assert isinstance(ds, DatasetName), f"{ds} is not a DatasetName member"

  def test_datasets_are_unique(self):
    assert len(DATASETS) == len(set(DATASETS)), "Duplicate entries in DATASETS"


# ── build_info_dicts ──────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def info_dicts():
  return build_info_dicts()


class TestBuildInfoDicts:
  def test_returns_three_dicts(self, info_dicts):
    pred_info, ds_info, metric_info = info_dicts
    assert isinstance(pred_info, dict)
    assert isinstance(ds_info, dict)
    assert isinstance(metric_info, dict)

  # predictor_info
  def test_predictor_info_covers_all_predictors(self, info_dicts):
    pred_info, _, _ = info_dicts
    expected_keys = {cls.KEY for cls in PREDICTORS}
    assert set(pred_info.keys()) == expected_keys

  def test_predictor_info_has_required_fields(self, info_dicts):
    pred_info, _, _ = info_dicts
    for key, entry in pred_info.items():
      for field in ("name", "description", "formula"):
        assert field in entry, f"predictor_info[{key}] missing '{field}'"
        assert entry[field], f"predictor_info[{key}][{field!r}] is empty"

  def test_predictor_formula_not_empty(self, info_dicts):
    pred_info, _, _ = info_dicts
    for key, entry in pred_info.items():
      assert len(entry["formula"]) > 5, f"{key} formula looks too short"

  # dataset_info
  def test_dataset_info_covers_all_datasets(self, info_dicts):
    _, ds_info, _ = info_dicts
    expected_keys = {ds.value for ds in DATASETS}
    assert set(ds_info.keys()) == expected_keys

  def test_dataset_info_has_required_fields(self, info_dicts):
    _, ds_info, _ = info_dicts
    for key, entry in ds_info.items():
      for field in ("name", "description", "stats"):
        assert field in entry, f"dataset_info[{key}] missing '{field}'"

  def test_dataset_info_stats_non_empty(self, info_dicts):
    _, ds_info, _ = info_dicts
    for key, entry in ds_info.items():
      assert entry["stats"], f"dataset_info[{key}]['stats'] is empty"

  def test_dataset_info_descriptions_non_empty(self, info_dicts):
    _, ds_info, _ = info_dicts
    for key, entry in ds_info.items():
      assert len(entry["description"]) > 20, f"{key} description too short"

  # metric_info
  def test_metric_info_covers_all_metrics(self, info_dicts):
    _, _, metric_info = info_dicts
    expected_keys = {m.name for m in Metric}
    assert set(metric_info.keys()) == expected_keys

  def test_metric_info_has_name_and_description(self, info_dicts):
    _, _, metric_info = info_dicts
    for key, entry in metric_info.items():
      assert "name" in entry, f"metric_info[{key}] missing 'name'"
      assert "description" in entry, f"metric_info[{key}] missing 'description'"

  def test_metric_descriptions_are_substantial(self, info_dicts):
    _, _, metric_info = info_dicts
    for key, entry in metric_info.items():
      assert len(entry["description"]) > 30, f"{key} description too short"

  def test_metric_names_are_non_empty(self, info_dicts):
    _, _, metric_info = info_dicts
    for key, entry in metric_info.items():
      assert entry["name"], f"metric_info[{key}]['name'] is empty"

  def test_adding_predictor_to_registry_appears_in_info(self, monkeypatch):
    """Regression: build_info_dicts must read from PREDICTORS at call time."""
    from link_prediction.predictors.adamic_adar_heuristics import AdamicAdarPredictor

    class FakePredictor(AdamicAdarPredictor):
      KEY = "Fake"
      NAME = "Fake Predictor"
      DESCRIPTION = "A fake predictor for testing purposes only."
      FORMULA = "F(u,v) = 0"

    import link_prediction.experiments.run_experiments as runner
    original = runner.PREDICTORS[:]
    monkeypatch.setattr(runner, "PREDICTORS", original + [FakePredictor])

    pred_info, _, _ = build_info_dicts()
    # build_info_dicts reads the module-level PREDICTORS — but since we patched it,
    # it should pick up the fake. If it reads a local snapshot it will miss it.
    # NOTE: this test will fail if build_info_dicts captures PREDICTORS at import time.
    assert "Fake" in pred_info
