"""
Dashboard UI tests using Playwright.

These tests run the dashboard in a real browser (Chromium) and verify that
the JavaScript layer behaves correctly: tabs switch, filters work, charts
render, and table content appears.

The dashboard uses fetch('results.json') which is blocked by Chrome's file://
security model, so the fixture starts a minimal HTTP server on localhost.

Prerequisites:
    uv add --dev pytest-playwright
    uv run playwright install chromium

Run:
    uv run pytest tests/test_ui.py -v

Skip if results.json is missing or Playwright not installed.
"""

import functools
import http.server
import pathlib
import threading

import pytest

DASHBOARD_DIR = pathlib.Path(__file__).parent.parent / "link_prediction" / "dashboard"
INDEX_HTML = DASHBOARD_DIR / "index.html"
RESULTS_JSON = DASHBOARD_DIR / "results.json"

pytestmark = pytest.mark.slow


# ── HTTP server fixture ───────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def dashboard_url():
  """Serve the dashboard directory over HTTP so fetch() works in Chromium."""
  if not INDEX_HTML.exists():
    pytest.skip("index.html not found")
  if not RESULTS_JSON.exists():
    pytest.skip("results.json not found — run the experiment runner first")

  handler = functools.partial(
    http.server.SimpleHTTPRequestHandler,
    directory=str(DASHBOARD_DIR),
  )
  server = http.server.HTTPServer(("127.0.0.1", 0), handler)
  port = server.server_address[1]
  thread = threading.Thread(target=server.serve_forever, daemon=True)
  thread.start()
  yield f"http://127.0.0.1:{port}/index.html"
  server.shutdown()


# ── Fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def page(playwright, dashboard_url):
  """Single browser page shared across UI tests in this module."""
  browser = playwright.chromium.launch(headless=True)
  ctx = browser.new_context()
  pg = ctx.new_page()
  pg.goto(dashboard_url)
  # Wait for the fetch() to complete: filter checkboxes are populated once data loads
  pg.wait_for_selector("#filter-predictor input[type='checkbox']", timeout=15_000)
  yield pg
  ctx.close()
  browser.close()


# ── Page load ─────────────────────────────────────────────────────────────────

class TestPageLoad:
  def test_title_contains_link_predictor(self, page):
    assert "Link Predictor" in page.title()

  def test_header_visible(self, page):
    header = page.locator("header h1")
    assert header.is_visible()

  def test_no_console_errors_on_load(self, page):
    """Check that no uncaught JS errors occurred during page load."""
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    # Re-navigate to catch any fresh errors
    page.reload()
    page.wait_for_timeout(2000)
    # Filter out known benign warnings; only fail on actual errors
    fatal = [e for e in errors if "error" in e.lower() and "404" not in e.lower()]
    assert not fatal, f"Console errors on load: {fatal}"


# ── Tab switching ─────────────────────────────────────────────────────────────

class TestTabSwitching:
  def test_chart_tab_active_by_default(self, page):
    page.reload()
    page.wait_for_selector("#filter-predictor input[type='checkbox']", timeout=15_000)
    active = page.locator(".tab.active")
    assert active.count() >= 1

  def test_table_tab_shows_tbl_body(self, page):
    page.locator('[data-tab="table"]').click()
    page.wait_for_timeout(500)
    tbl = page.locator("#tbl-body")
    assert tbl.is_visible()

  def test_radar_tab_shows_canvas(self, page):
    page.locator('[data-tab="radar"]').click()
    page.wait_for_timeout(500)
    canvas = page.locator("#radar-canvas")
    assert canvas.is_visible()

  def test_about_tab_shows_about_content(self, page):
    page.locator('[data-tab="about"]').click()
    page.wait_for_timeout(500)
    about = page.locator("#about-content")
    assert about.is_visible()

  def test_chart_tab_shows_bar_canvas(self, page):
    page.locator('[data-tab="chart"]').click()
    page.wait_for_timeout(500)
    canvas = page.locator("#bar-canvas")
    assert canvas.is_visible()


# ── Sidebar / filter panel ────────────────────────────────────────────────────

class TestSidebarFilters:
  def test_sidebar_visible_on_chart_tab(self, page):
    page.locator('[data-tab="chart"]').click()
    page.wait_for_timeout(300)
    sidebar = page.locator(".sidebar")
    assert sidebar.is_visible()

  def test_sidebar_hidden_on_about_tab(self, page):
    page.locator('[data-tab="about"]').click()
    page.wait_for_timeout(300)
    sidebar = page.locator(".sidebar")
    # Sidebar should be hidden (display:none or not visible) on the About tab
    assert not sidebar.is_visible()

  def test_predictor_filter_checkboxes_present(self, page):
    page.locator('[data-tab="chart"]').click()
    page.wait_for_timeout(300)
    container = page.locator("#filter-predictor")
    checkboxes = container.locator('input[type="checkbox"]')
    assert checkboxes.count() >= 1

  def test_dataset_filter_checkboxes_present(self, page):
    page.locator('[data-tab="chart"]').click()
    page.wait_for_timeout(300)
    container = page.locator("#filter-dataset")
    checkboxes = container.locator('input[type="checkbox"]')
    assert checkboxes.count() >= 1

  def test_metric_filter_checkboxes_present(self, page):
    page.locator('[data-tab="chart"]').click()
    page.wait_for_timeout(300)
    container = page.locator("#filter-metric")
    checkboxes = container.locator('input[type="checkbox"]')
    assert checkboxes.count() >= 1


# ── Table content ─────────────────────────────────────────────────────────────

class TestTableContent:
  def test_table_has_rows_after_load(self, page):
    page.locator('[data-tab="table"]').click()
    page.wait_for_timeout(500)
    rows = page.locator("#tbl-body tr")
    assert rows.count() > 0

  def test_table_header_has_columns(self, page):
    page.locator('[data-tab="table"]').click()
    page.wait_for_timeout(500)
    headers = page.locator("#tbl-head th")
    assert headers.count() >= 3  # at minimum: predictor, dataset, split

  def test_table_contains_predictor_name(self, page):
    page.locator('[data-tab="table"]').click()
    page.wait_for_timeout(500)
    body_text = page.locator("#tbl-body").inner_text()
    assert "AdamicAdar" in body_text or "Adamic" in body_text


# ── About tab content ─────────────────────────────────────────────────────────

class TestAboutTab:
  def test_about_shows_predictor_section(self, page):
    page.locator('[data-tab="about"]').click()
    page.wait_for_timeout(500)
    content = page.locator("#about-content").inner_text()
    assert len(content) > 100  # non-trivial content was rendered

  def test_about_shows_dataset_names(self, page):
    page.locator('[data-tab="about"]').click()
    page.wait_for_timeout(500)
    content = page.locator("#about-content").inner_text()
    assert "Cora" in content or "WikiCS" in content
