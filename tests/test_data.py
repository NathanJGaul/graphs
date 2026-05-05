"""
Tests for utils/data.py — DatasetName enum and Dataset loader.

Edge cases covered
──────────────────
- Backward-compatibility: .value must still be the plain display string
- All enum members must carry a non-empty description and stats dict
- Stats values must be positive integers
- Required stat keys must be present
- Dataset.__init__ stores the name correctly
- Dataset.load() returns self (not None, not the raw PyG data)
"""

import pytest

from link_prediction.utils.data import Dataset, DatasetName


# ── DatasetName enum ───────────────────────────────────────────────────────────

class TestDatasetNameBackwardsCompat:
  """Ensure .value is still a plain string so existing code doesn't break."""

  def test_cora_value_is_string(self):
    assert DatasetName.CORA.value == "Cora"

  def test_wikics_value_is_string(self):
    assert DatasetName.WIKICS.value == "WikiCS"

  def test_value_is_str_type(self):
    for member in DatasetName:
      assert isinstance(member.value, str), f"{member.name}.value should be str"


class TestDatasetNameDescription:
  def test_all_members_have_description(self):
    for member in DatasetName:
      assert hasattr(member, "description"), f"{member.name} missing description"
      assert isinstance(member.description, str)
      assert len(member.description) > 20, f"{member.name} description is too short"

  def test_cora_description_mentions_cora(self):
    assert "Cora" in DatasetName.CORA.description or "citation" in DatasetName.CORA.description.lower()

  def test_wikics_description_mentions_wikipedia(self):
    desc = DatasetName.WIKICS.description.lower()
    assert "wiki" in desc or "wikipedia" in desc


class TestDatasetNameStats:
  REQUIRED_KEYS = {"nodes", "edges", "classes", "node_features"}

  def test_all_members_have_stats(self):
    for member in DatasetName:
      assert hasattr(member, "stats"), f"{member.name} missing stats"
      assert isinstance(member.stats, dict)

  def test_stats_have_required_keys(self):
    for member in DatasetName:
      missing = self.REQUIRED_KEYS - member.stats.keys()
      assert not missing, f"{member.name} stats missing keys: {missing}"

  def test_stats_values_are_positive_ints(self):
    for member in DatasetName:
      for key, val in member.stats.items():
        assert isinstance(val, int), f"{member.name}.stats[{key}] should be int"
        assert val > 0, f"{member.name}.stats[{key}] should be > 0"

  def test_cora_stats_are_plausible(self):
    stats = DatasetName.CORA.stats
    assert stats["nodes"] == 2_708
    assert stats["edges"] == 5_429
    assert stats["classes"] == 7
    assert stats["node_features"] == 1_433

  def test_wikics_larger_than_cora(self):
    assert DatasetName.WIKICS.stats["nodes"] > DatasetName.CORA.stats["nodes"]
    assert DatasetName.WIKICS.stats["edges"] > DatasetName.CORA.stats["edges"]


# ── Dataset class ──────────────────────────────────────────────────────────────

class TestDatasetInit:
  def test_stores_name(self):
    ds = Dataset(DatasetName.CORA)
    assert ds.name == DatasetName.CORA

  def test_data_is_none_before_load(self):
    ds = Dataset(DatasetName.CORA)
    assert ds.data is None

  def test_accepts_all_dataset_names(self):
    for member in DatasetName:
      ds = Dataset(member)
      assert ds.name == member


class TestDatasetLoadReturnValue:
  """load() must return self so callers can chain .load().data."""

  def test_load_returns_self(self, tmp_path, monkeypatch):
    """Patch the underlying PyG loader so we don't hit the network."""
    import torch
    from unittest.mock import MagicMock
    from torch_geometric.data import Data

    fake_data = Data(num_nodes=10)
    fake_dataset = MagicMock()
    fake_dataset.__getitem__ = MagicMock(return_value=fake_data)

    monkeypatch.setattr(
      "link_prediction.utils.data.Planetoid",
      lambda **kwargs: fake_dataset,
    )

    ds = Dataset(DatasetName.CORA)
    result = ds.load()
    assert result is ds, "load() must return self"

  def test_load_populates_data(self, monkeypatch):
    from unittest.mock import MagicMock
    from torch_geometric.data import Data

    fake_data = Data(num_nodes=10)
    fake_dataset = MagicMock()
    fake_dataset.__getitem__ = MagicMock(return_value=fake_data)

    monkeypatch.setattr(
      "link_prediction.utils.data.Planetoid",
      lambda **kwargs: fake_dataset,
    )

    ds = Dataset(DatasetName.CORA)
    ds.load()
    assert ds.data is not None

  def test_unknown_dataset_raises(self, monkeypatch):
    """Passing an unrecognised DatasetName raises ValueError in load()."""
    # Create a fake member by bypassing the enum machinery
    ds = Dataset.__new__(Dataset)
    ds.name = object()  # not a DatasetName member
    ds.data = None
    with pytest.raises((ValueError, AttributeError)):
      ds.load()
