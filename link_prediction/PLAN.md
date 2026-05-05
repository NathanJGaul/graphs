# Link Predictor Comparison Dashboard — Plan

## Goal

Run all combinations of heuristic link predictors against multiple datasets, score them with
several metrics, and display the results in an interactive webpage. The user can filter by
predictor, dataset, and metric, and switch between chart, table, and radar views.

**Scope:** 2 predictors × 2 datasets × 6 metrics × 3 splits = 36 data points.

---

## Current State

| Component | File | Status |
|-----------|------|--------|
| Adamic-Adar predictor | `predictors/adamic_adar_heuristics.py` | Done |
| Resource Allocation predictor | `predictors/resource_allocation_heuristic.py` | Done |
| Dataset loader (Cora, WikiCS) | `utils/data.py` | Bug: `load()` doesn't return `self` |
| Evaluation metrics | `utils/eval.py` | Done |
| Pipeline utilities | `utils/pipeline.py` | Bug: `evaluate_predictor` prints but returns `None` |
| Entrypoint | `main.py` | Bug: predictors list is empty, not wired up |

---

## Target Directory Layout

```
link_prediction/
├── experiments/
│   ├── __init__.py
│   └── run_experiments.py     # Runs all 2×2 combos, writes dashboard/results.json
├── dashboard/
│   ├── index.html             # Self-contained SPA (Chart.js via CDN)
│   └── results.json           # Generated output — add to .gitignore
├── utils/
│   ├── data.py                # Fix: Dataset.load() must return self
│   ├── eval.py                # (unchanged)
│   └── pipeline.py            # Fix: evaluate_predictor must return dict
├── predictors/                # (unchanged)
├── main.py                    # Updated: delegates to run_experiments
└── PLAN.md                    # This file
```

---

## Tasks

### Step 1 — Fix existing bugs

- [x] **`utils/data.py`** — `load()` assigns `self.data` but returns `None`. Fix: `return self` at
  the end so callers can chain `.load().data`.
- [x] **`utils/pipeline.py`** — `evaluate_predictor` calls `print_metrics` and returns `None`. Fix:
  return `dict[str, dict[Metric, float]]` keyed by split name so the experiment runner can
  accumulate results without side effects.
- [x] **`main.py`** — predictors list is empty. Update to instantiate both predictors and delegate
  to the experiment runner.

### Step 2 — Experiment runner ✓

**File:** `experiments/run_experiments.py`

For each `(predictor, dataset)` pair:
1. Load dataset → create train/val/test splits via `create_splits`
2. Fit predictor on train graph
3. Evaluate on all three splits
4. Append a result row to the accumulator

Save the full results to `dashboard/results.json` when done.

**Results JSON schema:**

```json
{
  "metadata": {
    "generated_at": "2026-04-14T00:00:00",
    "splits": ["train", "val", "test"]
  },
  "results": [
    {
      "predictor": "AdamicAdar",
      "dataset": "Cora",
      "split": "test",
      "metrics": {
        "ROC_AUC": 0.85,
        "AVERAGE_PRECISION": 0.78,
        "HITS_AT_10": 0.60,
        "HITS_AT_50": 0.55,
        "MEAN_RECIPROCAL_RANK": 0.42,
        "MEAN_AVERAGE_PRECISION": 0.39
      }
    }
  ]
}
```

12 total rows: 2 predictors × 2 datasets × 3 splits.

### Step 3 — Dashboard (`dashboard/index.html`) ✓

A single self-contained HTML file. Loads `results.json` via `fetch()` on startup — serve
locally with:

```bash
python -m http.server 8080 --directory link_prediction/dashboard
# then open http://localhost:8080
```

#### Filter panel

Multi-select checkboxes for each dimension. All filters drive all views simultaneously.

| Filter | Options |
|--------|---------|
| Predictor | AdamicAdar, ResourceAllocation |
| Dataset | Cora, WikiCS |
| Split | train, val, test |
| Metric | ROC_AUC, Average Precision, Hits@10, Hits@50, MRR, MAP |

Each group has a "Select All / Clear" shortcut.

#### View switcher (tabs)

**Chart tab** — grouped bar chart (Chart.js)
- X-axis: selected metrics
- Y-axis: score (0–1)
- Each bar group = one metric; bars within group = one (predictor, dataset) combo
- Color by predictor; dataset encoded by opacity or stripe pattern
- Tooltip shows exact value on hover

**Table tab** — sortable spreadsheet
- Rows: (predictor, dataset, split) combos that pass current filters
- Columns: selected metrics (plus predictor/dataset/split identifier columns)
- Click column header to sort ascending/descending
- Cells heat-mapped green→red by value within each column

**Radar tab** — spider/radar chart (Chart.js)
- One polygon per (predictor, dataset) combo passing current filters
- Axes = selected metrics (normalized 0–1)
- Useful for seeing which predictor dominates across all dimensions at once

---

## Serving

```bash
# Generate results (from repo root)
python -m link_prediction.experiments.run_experiments

# Serve dashboard
python -m http.server 8080 --directory link_prediction/dashboard

# Open browser
start http://localhost:8080
```

---

## Out of Scope

- Neural/GNN-based predictors (future work)
- Persistent backend or database
- Authentication
- Deployment beyond local dev server
