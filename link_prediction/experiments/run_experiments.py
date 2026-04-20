"""
Experiment runner for link predictor comparison.

Runs every (predictor, dataset) combination across train/val/test splits,
collects all metric scores, and writes the results to dashboard/results.json.

To add a new predictor: import its class below and append it to PREDICTORS.
  The class must define KEY, NAME, DESCRIPTION, and FORMULA (see BaseHeuristicPredictor).

To add a new dataset: add a member to DatasetName in utils/data.py with its
  description and stats, handle loading in Dataset.load(), then append it to DATASETS.

Usage (from repo root):
    python -m link_prediction.experiments.run_experiments
"""

import json
import os
from datetime import datetime, timezone

import torch

from link_prediction.predictors.adamic_adar_heuristics import AdamicAdarPredictor
from link_prediction.predictors.resource_allocation_heuristic import ResourceAllocationPredictor
from link_prediction.utils.data import Dataset, DatasetName
from link_prediction.utils.eval import Metric
from link_prediction.utils.pipeline import create_splits, evaluate_predictor

# ── Registry ──────────────────────────────────────────────────────────────────
# Add new predictor classes here; all metadata is read from the class itself.

PREDICTORS = [
  AdamicAdarPredictor,
  ResourceAllocationPredictor,
]

# Add new DatasetName members here after defining them in utils/data.py.

DATASETS = [
  DatasetName.CORA,
  DatasetName.WIKICS,
]

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "dashboard", "results.json")


def build_info_dicts() -> tuple[dict, dict, dict]:
  """Build predictor_info, dataset_info, and metric_info for the metadata block."""

  predictor_info = {
    cls.KEY: {
      "name": cls.NAME,
      "description": cls.DESCRIPTION,
      "formula": cls.FORMULA,
    }
    for cls in PREDICTORS
  }

  dataset_info = {
    ds.value: {
      "name": ds.value,
      "description": ds.description,
      "stats": ds.stats,
    }
    for ds in DATASETS
  }

  metric_info = {
    metric.name: {
      "name": metric.value[0],
      "description": metric.value[1],
    }
    for metric in Metric
  }

  return predictor_info, dataset_info, metric_info


def run() -> None:
  torch.manual_seed(42)
  rows = []

  for dataset_name in DATASETS:
    print(f"\n=== Loading {dataset_name.value} ===")
    dataset = Dataset(dataset_name).load()
    train_data, val_data, test_data = create_splits(dataset.data)
    splits = {"train": train_data, "val": val_data, "test": test_data}

    for cls in PREDICTORS:
      print(f"\n--- {cls.KEY} on {dataset_name.value} ---")
      predictor = cls(train_data.edge_index, train_data.num_nodes)
      split_results = evaluate_predictor(predictor, splits)

      for split_name, metrics in split_results.items():
        rows.append(
          {
            "predictor": cls.KEY,
            "dataset": dataset_name.value,
            "split": split_name,
            "metrics": {metric.name: round(value, 6) for metric, value in metrics.items()},
          }
        )

  predictor_info, dataset_info, metric_info = build_info_dicts()

  output = {
    "metadata": {
      "generated_at": datetime.now(timezone.utc).isoformat(),
      "splits": ["train", "val", "test"],
      "predictors": [cls.KEY for cls in PREDICTORS],
      "datasets": [ds.value for ds in DATASETS],
      "predictor_info": predictor_info,
      "dataset_info": dataset_info,
      "metric_info": metric_info,
    },
    "results": rows,
  }

  os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
  with open(OUTPUT_PATH, "w") as f:
    json.dump(output, f, indent=2)

  print(f"\nResults written to {os.path.normpath(OUTPUT_PATH)}")
  print(f"Total rows: {len(rows)} ({len(PREDICTORS)} predictors × {len(DATASETS)} datasets × 3 splits)")


if __name__ == "__main__":
  run()
