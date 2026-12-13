"""Capture README screenshots from the running Temporal SNA dashboard.

Usage:  source bin/activate && python scripts/shoot_screenshots.py <base_url> <out_dir>

The script drives the real FastAPI application with Playwright so the images in
README.md always show the interface that is actually in the repository. Start
the server first:

    source bin/activate
    python run_server.py

then, in a second shell:

    source bin/activate
    python scripts/shoot_screenshots.py http://127.0.0.1:8000 docs
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

WIDTH, HEIGHT = 1680, 1180

# (route, output filename, caption)
PAGES = (
    ("/", "home_selector.png", "Entry point: the two dashboard surfaces"),
    ("/dashboard", "dashboard.png", "The traditional pipeline dashboard"),
    ("/monitor", "monitor.png", "The live monitoring dashboard"),
    ("/research", "research.png", "The asynchronous research-job console"),
    ("/injected-simulation", "injected_simulation.png", "The injected-simulation runner"),
)


def settle(page, seconds: float = 3.0) -> None:
    """Wait for the page to finish its client-side rendering."""
    page.wait_for_timeout(int(seconds * 1000))


def shot(page, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(out / name), full_page=False)
    print(f"  wrote {name}")


def dismiss_overlays(page) -> None:
    """Close any modal or popover that would otherwise cover the page."""
    for selector in (
        '[data-testid="stDialog"] button[aria-label="Close"]',
        "button[aria-label='Close']",
    ):
        try:
            locator = page.locator(selector).first
            if locator.count() and locator.is_visible():
                locator.click()
                settle(page, 1.0)
        except Exception:  # noqa: BLE001
            pass


def capture(base: str, out: Path) -> int:
    failures = 0
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(
            viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=2
        )
        for route, name, caption in PAGES:
            url = base.rstrip("/") + route
            print(f"capturing {route} -> {name} ({caption})")
            try:
                page.goto(url, wait_until="networkidle", timeout=90_000)
                settle(page, 4.0)
                dismiss_overlays(page)
                shot(page, out, name)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"  (failed: {str(exc).splitlines()[0]})")
        browser.close()
    return failures


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs").resolve()

    failures = capture(base, out)
    if failures:
        print(f"done with {failures} failure(s)")
        return 1
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
