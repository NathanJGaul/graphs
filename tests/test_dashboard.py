"""
Tests for the dashboard output: results.json schema and index.html structure.

These tests validate the contract between the Python experiment runner and the
JavaScript dashboard. If the JSON schema changes or required HTML elements are
renamed, these tests will catch it before anyone opens a browser.

Edge cases covered
──────────────────
results.json:
  - file exists (run_experiments must have been run)
  - top-level keys present
  - metadata has all required fields including the three *_info dicts
  - predictor_info / dataset_info / metric_info entries are non-empty
  - results array has the expected number of rows (predictors × datasets × splits)
  - every result row has predictor, dataset, split, metrics keys
  - every metric value is a float in [0, 1]
  - predictor/dataset/split values are consistent with metadata lists
  - no unexpected None / null metric values

index.html:
  - file exists
  - Chart.js CDN script tag present
  - all four tab data-tab attributes present (chart, table, radar, about)
  - canvas elements for bar and radar charts present
  - filter container divs present for all four dimensions
  - about-content div present
  - no obvious broken asset references (no local .js/.css paths that don't exist)
"""

import json
import math
import pathlib
import re

import pytest

DASHBOARD_DIR = pathlib.Path(__file__).parent.parent / "link_prediction" / "dashboard"
RESULTS_JSON  = DASHBOARD_DIR / "results.json"
INDEX_HTML    = DASHBOARD_DIR / "index.html"

EXPECTED_METRICS = {
  "ROC_AUC",
  "AVERAGE_PRECISION",
  "HITS_AT_10",
  "HITS_AT_50",
  "MEAN_RECIPROCAL_RANK",
  "MEAN_AVERAGE_PRECISION",
}


# ── results.json ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def results():
  if not RESULTS_JSON.exists():
    pytest.skip("results.json not found — run `uv run -m link_prediction.experiments.run_experiments` first")
  with open(RESULTS_JSON, encoding="utf-8") as f:
    return json.load(f)


@pytest.fixture(scope="module")
def meta(results):
  return results["metadata"]


@pytest.fixture(scope="module")
def rows(results):
  return results["results"]


class TestResultsJsonTopLevel:
  def test_file_exists(self):
    assert RESULTS_JSON.exists(), "results.json does not exist"

  def test_has_metadata_key(self, results):
    assert "metadata" in results

  def test_has_results_key(self, results):
    assert "results" in results

  def test_results_is_list(self, results):
    assert isinstance(results["results"], list)


class TestResultsJsonMetadata:
  def test_has_generated_at(self, meta):
    assert "generated_at" in meta
    assert meta["generated_at"]  # non-empty

  def test_has_splits_list(self, meta):
    assert "splits" in meta
    assert set(meta["splits"]) == {"train", "val", "test"}

  def test_has_predictors_list(self, meta):
    assert "predictors" in meta
    assert len(meta["predictors"]) > 0

  def test_has_datasets_list(self, meta):
    assert "datasets" in meta
    assert len(meta["datasets"]) > 0

  def test_has_predictor_info(self, meta):
    assert "predictor_info" in meta
    assert isinstance(meta["predictor_info"], dict)
    assert len(meta["predictor_info"]) > 0

  def test_has_dataset_info(self, meta):
    assert "dataset_info" in meta
    assert isinstance(meta["dataset_info"], dict)
    assert len(meta["dataset_info"]) > 0

  def test_has_metric_info(self, meta):
    assert "metric_info" in meta
    assert isinstance(meta["metric_info"], dict)
    assert len(meta["metric_info"]) > 0

  def test_predictor_info_entries_have_required_fields(self, meta):
    for key, entry in meta["predictor_info"].items():
      for field in ("name", "description", "formula"):
        assert field in entry, f"predictor_info[{key}] missing '{field}'"
        assert entry[field], f"predictor_info[{key}][{field!r}] is empty"

  def test_dataset_info_entries_have_required_fields(self, meta):
    for key, entry in meta["dataset_info"].items():
      for field in ("name", "description", "stats"):
        assert field in entry, f"dataset_info[{key}] missing '{field}'"
      assert entry["stats"], f"dataset_info[{key}]['stats'] is empty"

  def test_metric_info_entries_have_required_fields(self, meta):
    for key, entry in meta["metric_info"].items():
      for field in ("name", "description"):
        assert field in entry, f"metric_info[{key}] missing '{field}'"
        assert entry[field], f"metric_info[{key}][{field!r}] is empty"

  def test_metric_info_covers_all_expected_metrics(self, meta):
    assert set(meta["metric_info"].keys()) == EXPECTED_METRICS

  def test_predictor_info_keys_match_predictors_list(self, meta):
    assert set(meta["predictor_info"].keys()) == set(meta["predictors"])

  def test_dataset_info_keys_match_datasets_list(self, meta):
    assert set(meta["dataset_info"].keys()) == set(meta["datasets"])


class TestResultsJsonRows:
  def test_row_count_matches_combinations(self, meta, rows):
    expected = len(meta["predictors"]) * len(meta["datasets"]) * len(meta["splits"])
    assert len(rows) == expected, (
      f"Expected {expected} rows "
      f"({len(meta['predictors'])} predictors × "
      f"{len(meta['datasets'])} datasets × "
      f"{len(meta['splits'])} splits), got {len(rows)}"
    )

  def test_every_row_has_required_keys(self, rows):
    for i, row in enumerate(rows):
      for key in ("predictor", "dataset", "split", "metrics"):
        assert key in row, f"Row {i} missing '{key}'"

  def test_every_row_has_all_metrics(self, rows):
    for i, row in enumerate(rows):
      assert set(row["metrics"].keys()) == EXPECTED_METRICS, \
        f"Row {i} has unexpected metric keys: {set(row['metrics'].keys())}"

  def test_all_metric_values_are_floats(self, rows):
    for i, row in enumerate(rows):
      for metric, value in row["metrics"].items():
        assert isinstance(value, (int, float)), \
          f"Row {i}/{metric}: expected numeric, got {type(value)}"

  def test_all_metric_values_in_unit_interval(self, rows):
    for i, row in enumerate(rows):
      for metric, value in row["metrics"].items():
        if not math.isnan(float(value)):
          assert 0.0 <= float(value) <= 1.0, \
            f"Row {i}/{metric} = {value} is outside [0, 1]"

  def test_no_null_metric_values(self, rows):
    for i, row in enumerate(rows):
      for metric, value in row["metrics"].items():
        assert value is not None, f"Row {i}/{metric} is null"

  def test_predictor_values_in_metadata(self, meta, rows):
    valid_predictors = set(meta["predictors"])
    for i, row in enumerate(rows):
      assert row["predictor"] in valid_predictors, \
        f"Row {i} predictor '{row['predictor']}' not in metadata.predictors"

  def test_dataset_values_in_metadata(self, meta, rows):
    valid_datasets = set(meta["datasets"])
    for i, row in enumerate(rows):
      assert row["dataset"] in valid_datasets, \
        f"Row {i} dataset '{row['dataset']}' not in metadata.datasets"

  def test_split_values_in_metadata(self, meta, rows):
    valid_splits = set(meta["splits"])
    for i, row in enumerate(rows):
      assert row["split"] in valid_splits, \
        f"Row {i} split '{row['split']}' not in metadata.splits"

  def test_all_combinations_present(self, meta, rows):
    """Every (predictor, dataset, split) combination must have exactly one row."""
    seen = set()
    for row in rows:
      combo = (row["predictor"], row["dataset"], row["split"])
      assert combo not in seen, f"Duplicate row for combo {combo}"
      seen.add(combo)

    for predictor in meta["predictors"]:
      for dataset in meta["datasets"]:
        for split in meta["splits"]:
          assert (predictor, dataset, split) in seen, \
            f"Missing row for ({predictor}, {dataset}, {split})"


# ── index.html ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def html():
  if not INDEX_HTML.exists():
    pytest.skip("index.html not found")
  return INDEX_HTML.read_text(encoding="utf-8")


class TestIndexHtml:
  def test_file_exists(self):
    assert INDEX_HTML.exists()

  def test_chartjs_cdn_script_present(self, html):
    assert "cdn.jsdelivr.net" in html and "chart.js" in html.lower()

  def test_all_tab_data_attributes_present(self, html):
    for tab in ("chart", "table", "radar", "about"):
      assert f'data-tab="{tab}"' in html, f"Missing tab: data-tab=\"{tab}\""

  def test_bar_canvas_present(self, html):
    assert 'id="bar-canvas"' in html

  def test_radar_canvas_present(self, html):
    assert 'id="radar-canvas"' in html

  def test_filter_containers_present(self, html):
    for dim in ("predictor", "dataset", "split", "metric"):
      assert f'id="filter-{dim}"' in html, f"Missing filter container: filter-{dim}"

  def test_about_content_div_present(self, html):
    assert 'id="about-content"' in html

  def test_table_head_and_body_present(self, html):
    assert 'id="tbl-head"' in html
    assert 'id="tbl-body"' in html

  def test_no_local_script_src(self, html):
    """All <script src=...> tags should point to CDN, not local files."""
    local_scripts = re.findall(r'<script[^>]+src=["\'](?!https?://)[^"\']+["\']', html)
    assert not local_scripts, f"Found local script references: {local_scripts}"

  def test_fetch_results_json_present(self, html):
    """Dashboard must fetch results.json on startup."""
    assert "results.json" in html

  def test_select_all_and_clear_functions_defined(self, html):
    assert "function selectAll" in html
    assert "function clearAll" in html

  def test_switch_tab_function_defined(self, html):
    assert "function switchTab" in html

  def test_render_about_function_defined(self, html):
    assert "function renderAbout" in html

  def test_predictor_info_referenced_in_js(self, html):
    assert "predictor_info" in html

  def test_dataset_info_referenced_in_js(self, html):
    assert "dataset_info" in html

  def test_metric_info_referenced_in_js(self, html):
    assert "metric_info" in html
