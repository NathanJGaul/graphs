# Test Suite Gap Analysis & Plan

Current state: **192 tests** across 7 files.
Run with: `uv run pytest tests/`

---

## Coverage summary

| Dimension | Status | Notes |
|---|---|---|
| Unit | ✅ Strong | All core functions covered with happy path + key edge cases |
| Integration | ✅ Strong | Multi-component flows, runner E2E with mocked datasets |
| Contract / schema | ✅ Strong | JSON schema, HTML structure, JS field references all validated |
| End-to-end | ✅ Good | Synthetic E2E; real-dataset E2E intentionally skipped (slow) |
| Regression (numeric) | ⚠️ Partial | Range checks only; no locked golden values |
| Mutation / boundary | ⚠️ Partial | Some edge cases missing (empty graph, self-loops, type coercions) |
| Error handling | ⚠️ Minimal | Only 3 error-path tests exist across all files |
| Property-based | ❌ None | Mathematical invariants never verified over random inputs |
| Performance / smoke | ❌ None | No timing or memory assertions |
| Dashboard / UI (JS) | ❌ None | JavaScript filter, render, sort, and heat-map logic untested |

---

## Gap 1 — Regression tests (numeric golden values)

### Problem
`test_dashboard.py` checks that metric values are floats in [0, 1], but never locks in the
actual numbers produced by Cora + AdamicAdar or WikiCS + ResourceAllocation. A silent
arithmetic regression (e.g., a sign flip in the RA loop, a log-base change in AA) would pass
every existing test.

### Plan
**File:** `tests/test_regression.py`

Pull the golden values from `results.json` at the time the tests are written and hard-code
them in a `pytest.mark.parametrize` table. Each row is one `(predictor, dataset, split,
metric, expected_value)` tuple. Use `pytest.approx(abs=0.001)` tolerance to absorb
floating-point noise across platforms.

```python
GOLDEN = [
    # predictor           dataset   split    metric                   expected
    ("AdamicAdar",        "Cora",  "test",  "ROC_AUC",               0.6885),
    ("AdamicAdar",        "Cora",  "test",  "AVERAGE_PRECISION",     0.6896),
    ("ResourceAllocation","WikiCS","test",  "ROC_AUC",               0.9692),
    # ... all 72 rows (12 rows × 6 metrics)
]

@pytest.mark.parametrize("predictor,dataset,split,metric,expected", GOLDEN)
def test_golden_metric_value(results_json, predictor, dataset, split, metric, expected):
    row = next(r for r in results_json["results"]
               if r["predictor"] == predictor
               and r["dataset"] == dataset
               and r["split"] == split)
    assert row["metrics"][metric] == pytest.approx(expected, abs=0.001)
```

**Priority:** High — quick win, ~1 hour.

---

## Gap 2 — Mutation / boundary tests

### Problem
The following boundary conditions are not tested:

| Scenario | Risk | Location |
|---|---|---|
| Single-node graph (`num_nodes=1`) | `_build_adj` may produce wrong keys | `base_predictor.py:38` |
| Empty `edge_index` (0 edges) | `score_batch` returns empty tensor but no test covers the whole pipeline | `pipeline.py` |
| Self-loops in `edge_index` | Undirected conversion adds node as its own neighbour → inflated degree | `base_predictor.py:41` |
| Very large scores (`1e10`) | AP/AUROC may overflow or produce `-inf` | `eval.py:61` |
| `float64` labels + `float32` scores | Type mismatch may cause torchmetrics to raise | `eval.py:53` |
| `num_nodes` less than max node index | Silent index-out-of-bounds in `adj` dict | `base_predictor.py:38` |

### Plan
**File:** `tests/test_boundary.py`

Use `pytest.mark.parametrize` over graph shapes (empty, single-node, self-loop) and tensor
dtypes (float16, float32, float64, int64). Assert either a clean result or a clear,
informative exception — not a cryptic `RuntimeError` or silent wrong answer.

**Priority:** Medium — ~2 hours.

---

## Gap 3 — Error handling tests

### Problem
Only 3 error-path tests exist across the whole suite. The following failure modes produce
cryptic errors or silent wrong answers with no coverage:

| Failure | Current behaviour | Should be |
|---|---|---|
| `edge_index` shape `[N, 2]` instead of `[2, N]` | Wrong adjacency, silent | Raise `ValueError` with message |
| `num_nodes` = 0 or negative | Dict keyed on `range(0)` = empty adj | Raise `ValueError` |
| `results.json` missing when dashboard served | `fetch()` catch block fires | Test the Python side skips gracefully |
| `OUTPUT_PATH` directory not writable | `PermissionError` from `open()` | Should surface clearly |
| WikiCS network timeout during `load()` | PyG raises opaque urllib error | Should propagate with context |
| Dataset split ratio > 1.0 or < 0.0 | PyG internal assertion | Should fail fast with clear message |

### Plan
**File:** `tests/test_error_handling.py`

Use `monkeypatch` to inject OS errors (`PermissionError`, `FileNotFoundError`) and
`pytest.raises` with `match=` to assert the error message is human-readable.

```python
def test_edge_index_wrong_shape_raises():
    bad = torch.zeros(5, 2, dtype=torch.long)  # transposed
    with pytest.raises((ValueError, RuntimeError)):
        AdamicAdarPredictor(bad, num_nodes=5)

def test_output_path_not_writable_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("builtins.open", lambda *a, **kw: (_ for _ in ()).throw(PermissionError("denied")))
    with pytest.raises(PermissionError):
        run()
```

**Priority:** Medium — ~2 hours.

---

## Gap 4 — Property-based tests

### Problem
Mathematical invariants of the heuristics are spot-checked on 3-4 fixed graphs but never
verified over the full input space. Possible regressions include:

- `score_pair(u, v) != score_pair(v, u)` (asymmetry bug from off-by-one in loop)
- `score_pair(u, v) < 0` (sign bug in summation)
- Common-neighbour count deviating from `|N(u) ∩ N(v)|` definition
- `hits_at_k` returning > 1.0 when k is clamped

### Plan
**File:** `tests/test_properties.py`
**Dependency:** `uv add --dev hypothesis` (adds ~1 second to test run)

Use Hypothesis to generate random undirected graphs and assert invariants:

```python
from hypothesis import given, settings
from hypothesis import strategies as st

@given(st.integers(2, 30), st.integers(0, 100), st.integers(min_value=0))
@settings(max_examples=200)
def test_score_symmetry(n_nodes, n_edges, seed):
    ei = random_edge_index(n_nodes, n_edges, seed)
    pred = AdamicAdarPredictor(ei, n_nodes)
    u, v = random_pair(n_nodes, seed)
    assert pred.score_pair(u, v) == pytest.approx(pred.score_pair(v, u))

@given(...)
def test_scores_non_negative(n_nodes, n_edges, seed):
    ...

@given(...)
def test_hits_at_k_in_unit_interval(n_scores, n_positives, k, seed):
    ...
```

**Priority:** Medium — mathematically important but behaviorally the code is already correct.
~3-4 hours including writing the graph generator helpers.

---

## Gap 5 — Dashboard / UI tests (JavaScript)

### Problem
`index.html` contains ~400 lines of JavaScript covering:
- `filteredRows()` — filter logic
- `renderChart()` — bar chart dataset construction
- `renderTable()` — sort order, heat-map RGB calculation
- `renderRadar()` — split averaging
- `renderAbout()` — card building from metadata
- `switchTab()` — sidebar hide/show

None of this logic is tested. A bug in `renderTable`'s heat-map formula (lines 510-515 of
`index.html`) or an off-by-one in `renderRadar`'s average would be invisible.

### Plan

**Option A — Node.js unit tests (recommended)**
**File:** `tests/js/dashboard.test.js`
**Dependencies:** `npm init`, `jest` (or `vitest`)

Extract the pure logic functions (filter, sort, heat-map, radar average) into a separate
`dashboard/logic.js` module, then import and test them with Jest:

```js
import { filteredRows, selectedMetrics, heatMapColor } from './logic.js';

test('filteredRows excludes unselected predictors', () => {
  const rows = [{ predictor: 'AA', dataset: 'Cora', split: 'test' }];
  const filters = { predictor: new Set(['RA']), ... };
  expect(filteredRows(rows, filters)).toHaveLength(0);
});

test('heatMapColor at t=0 is white', () => {
  expect(heatMapColor(0)).toEqual({ r: 255, g: 255, b: 255 });
});
```

**Option B — Playwright E2E (if JS refactor is undesirable)**
**File:** `tests/test_ui.py`
**Dependencies:** `uv add --dev playwright`, `playwright install chromium`

```python
from playwright.sync_api import sync_playwright

def test_chart_tab_renders_canvas(tmp_path):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(f"file://{INDEX_HTML}")
        page.wait_for_selector("canvas#bar-canvas")
        browser.close()
```

**Priority:** High — the JS layer has zero coverage today. Option A requires a light refactor
but yields maintainable tests. Option B requires no refactor but is slower (~5s per test).
~4-6 hours.

---

## Gap 6 — Performance / smoke tests

### Problem
No test verifies that the code is fast enough to be usable. The pipeline on WikiCS (11K nodes,
216K edges) currently takes an unknown amount of time. There is no guard against an O(N²)
regression in adjacency building or scoring.

### Plan
**File:** `tests/test_performance.py`
**Dependency:** `uv add --dev pytest-benchmark`

```python
def test_adjacency_build_scales_linearly(benchmark):
    for n, e in [(100, 200), (1000, 2000), (10000, 20000)]:
        ei = random_ring(n)
        result = benchmark(BaseHeuristicPredictor._build_adj, ei, n)
    # pytest-benchmark records timing automatically

def test_score_batch_1000_pairs(benchmark, triangle_graph):
    ei, n = triangle_graph
    pred = AdamicAdarPredictor(ei, n)
    src = torch.zeros(1000, dtype=torch.long)
    dst = torch.ones(1000, dtype=torch.long)
    benchmark(pred.score_batch, src, dst)
```

Also add a `@pytest.mark.slow` smoke test that actually runs the experiment runner on the
cached Cora dataset and asserts it completes in under 60 seconds.

**Priority:** Low for correctness, Medium for production readiness. ~2 hours.

---

## Recommended implementation order

| # | Gap | File | Effort | Value |
|---|---|---|---|---|
| 1 | Numeric regression | `test_regression.py` | 1 h | High — catches silent math bugs |
| 2 | Boundary / mutation | `test_boundary.py` | 2 h | Medium — protects against weird inputs |
| 3 | Error handling | `test_error_handling.py` | 2 h | Medium — better UX on failure |
| 4 | Dashboard JS (Option B) | `test_ui.py` | 4 h | High — zero coverage today |
| 5 | Property-based | `test_properties.py` | 4 h | Medium — formal invariant verification |
| 6 | Performance | `test_performance.py` | 2 h | Low — nice-to-have, not blocking |

**Total estimated effort: ~15 hours to full coverage.**

---

## Dependencies to add

```bash
uv add --dev hypothesis          # property-based tests
uv add --dev pytest-benchmark    # performance tests
uv add --dev playwright          # UI tests (Option B)
# OR for Option A:
npm init && npm install --save-dev jest
```
