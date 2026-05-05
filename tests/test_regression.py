"""
Numeric regression tests — golden values locked from results.json.

These tests catch silent arithmetic regressions (e.g. a sign flip in the RA
loop, a log-base change in AA) that would pass every schema or range check but
produce wrong numbers.

How golden values were obtained:
  torch.manual_seed(42) added to run_experiments.run() then regenerated.
  Values rounded to 6 decimal places by the runner.

Run:
    uv run pytest tests/test_regression.py
Skip if results.json not present (CI without cached datasets):
    pytest -m "not slow"
"""

import json
import pathlib

import pytest

RESULTS_JSON = (
  pathlib.Path(__file__).parent.parent / "link_prediction" / "dashboard" / "results.json"
)

# fmt: off
# (predictor, dataset, split, metric, expected_value)
# MEAN_RECIPROCAL_RANK rows omitted — re-lock after running experiments with the
# updated per-source MRR implementation.
GOLDEN: list[tuple[str, str, str, str, float]] = [
  # ── AdamicAdar / Cora ─────────────────────────────────────────────────────
  ("AdamicAdar", "Cora", "train", "ROC_AUC",               0.703094),
  ("AdamicAdar", "Cora", "train", "AVERAGE_PRECISION",      0.70398),
  ("AdamicAdar", "Cora", "train", "HITS_AT_10",             1.0),
  ("AdamicAdar", "Cora", "train", "HITS_AT_50",             1.0),
  ("AdamicAdar", "Cora", "train", "MEAN_AVERAGE_PRECISION", 0.507407),

  ("AdamicAdar", "Cora", "val",   "ROC_AUC",               0.709514),
  ("AdamicAdar", "Cora", "val",   "AVERAGE_PRECISION",      0.710257),
  ("AdamicAdar", "Cora", "val",   "HITS_AT_10",             1.0),
  ("AdamicAdar", "Cora", "val",   "HITS_AT_50",             1.0),
  ("AdamicAdar", "Cora", "val",   "MEAN_AVERAGE_PRECISION", 0.495004),

  ("AdamicAdar", "Cora", "test",  "ROC_AUC",               0.678039),
  ("AdamicAdar", "Cora", "test",  "AVERAGE_PRECISION",      0.679097),
  ("AdamicAdar", "Cora", "test",  "HITS_AT_10",             1.0),
  ("AdamicAdar", "Cora", "test",  "HITS_AT_50",             1.0),
  ("AdamicAdar", "Cora", "test",  "MEAN_AVERAGE_PRECISION", 0.492414),

  # ── ResourceAllocation / Cora ─────────────────────────────────────────────
  ("ResourceAllocation", "Cora", "train", "ROC_AUC",               0.703099),
  ("ResourceAllocation", "Cora", "train", "AVERAGE_PRECISION",      0.703965),
  ("ResourceAllocation", "Cora", "train", "HITS_AT_10",             1.0),
  ("ResourceAllocation", "Cora", "train", "HITS_AT_50",             1.0),
  ("ResourceAllocation", "Cora", "train", "MEAN_AVERAGE_PRECISION", 0.507407),

  ("ResourceAllocation", "Cora", "val",   "ROC_AUC",               0.709488),
  ("ResourceAllocation", "Cora", "val",   "AVERAGE_PRECISION",      0.710164),
  ("ResourceAllocation", "Cora", "val",   "HITS_AT_10",             1.0),
  ("ResourceAllocation", "Cora", "val",   "HITS_AT_50",             1.0),
  ("ResourceAllocation", "Cora", "val",   "MEAN_AVERAGE_PRECISION", 0.495004),

  ("ResourceAllocation", "Cora", "test",  "ROC_AUC",               0.678039),
  ("ResourceAllocation", "Cora", "test",  "AVERAGE_PRECISION",      0.679097),
  ("ResourceAllocation", "Cora", "test",  "HITS_AT_10",             1.0),
  ("ResourceAllocation", "Cora", "test",  "HITS_AT_50",             1.0),
  ("ResourceAllocation", "Cora", "test",  "MEAN_AVERAGE_PRECISION", 0.492414),

  # ── AdamicAdar / WikiCS ───────────────────────────────────────────────────
  ("AdamicAdar", "WikiCS", "train", "ROC_AUC",               0.971817),
  ("AdamicAdar", "WikiCS", "train", "AVERAGE_PRECISION",      0.974121),
  ("AdamicAdar", "WikiCS", "train", "HITS_AT_10",             1.0),
  ("AdamicAdar", "WikiCS", "train", "HITS_AT_50",             1.0),
  ("AdamicAdar", "WikiCS", "train", "MEAN_AVERAGE_PRECISION", 0.689018),

  ("AdamicAdar", "WikiCS", "val",   "ROC_AUC",               0.968408),
  ("AdamicAdar", "WikiCS", "val",   "AVERAGE_PRECISION",      0.971224),
  ("AdamicAdar", "WikiCS", "val",   "HITS_AT_10",             1.0),
  ("AdamicAdar", "WikiCS", "val",   "HITS_AT_50",             1.0),
  ("AdamicAdar", "WikiCS", "val",   "MEAN_AVERAGE_PRECISION", 0.491572),

  ("AdamicAdar", "WikiCS", "test",  "ROC_AUC",               0.969736),
  ("AdamicAdar", "WikiCS", "test",  "AVERAGE_PRECISION",      0.972255),
  ("AdamicAdar", "WikiCS", "test",  "HITS_AT_10",             1.0),
  ("AdamicAdar", "WikiCS", "test",  "HITS_AT_50",             1.0),
  ("AdamicAdar", "WikiCS", "test",  "MEAN_AVERAGE_PRECISION", 0.490123),

  # ── ResourceAllocation / WikiCS ───────────────────────────────────────────
  ("ResourceAllocation", "WikiCS", "train", "ROC_AUC",               0.972698),
  ("ResourceAllocation", "WikiCS", "train", "AVERAGE_PRECISION",      0.975138),
  ("ResourceAllocation", "WikiCS", "train", "HITS_AT_10",             1.0),
  ("ResourceAllocation", "WikiCS", "train", "HITS_AT_50",             1.0),
  ("ResourceAllocation", "WikiCS", "train", "MEAN_AVERAGE_PRECISION", 0.69028),

  ("ResourceAllocation", "WikiCS", "val",   "ROC_AUC",               0.969254),
  ("ResourceAllocation", "WikiCS", "val",   "AVERAGE_PRECISION",      0.972205),
  ("ResourceAllocation", "WikiCS", "val",   "HITS_AT_10",             1.0),
  ("ResourceAllocation", "WikiCS", "val",   "HITS_AT_50",             1.0),
  ("ResourceAllocation", "WikiCS", "val",   "MEAN_AVERAGE_PRECISION", 0.492037),

  ("ResourceAllocation", "WikiCS", "test",  "ROC_AUC",               0.970654),
  ("ResourceAllocation", "WikiCS", "test",  "AVERAGE_PRECISION",      0.97315),
  ("ResourceAllocation", "WikiCS", "test",  "HITS_AT_10",             1.0),
  ("ResourceAllocation", "WikiCS", "test",  "HITS_AT_50",             1.0),
  ("ResourceAllocation", "WikiCS", "test",  "MEAN_AVERAGE_PRECISION", 0.490307),
]
# fmt: on


@pytest.fixture(scope="module")
def results_json():
  if not RESULTS_JSON.exists():
    pytest.skip("results.json not found — run `uv run -m link_prediction.experiments.run_experiments` first")
  with open(RESULTS_JSON, encoding="utf-8") as f:
    return json.load(f)


@pytest.mark.parametrize("predictor,dataset,split,metric,expected", GOLDEN)
def test_golden_metric_value(results_json, predictor, dataset, split, metric, expected):
  """Each row's metric value must match the locked-in golden value within 0.001."""
  row = next(
    (
      r for r in results_json["results"]
      if r["predictor"] == predictor
      and r["dataset"] == dataset
      and r["split"] == split
    ),
    None,
  )
  assert row is not None, f"No row found for ({predictor}, {dataset}, {split})"
  assert row["metrics"][metric] == pytest.approx(expected, abs=0.001), (
    f"{predictor}/{dataset}/{split}/{metric}: "
    f"got {row['metrics'][metric]}, expected {expected}"
  )
