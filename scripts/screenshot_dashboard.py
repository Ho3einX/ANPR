"""Capture headless-browser screenshots of every dashboard section (needs `pip install playwright`
and `playwright install chromium`).

    python scripts/screenshot_dashboard.py --server http://127.0.0.1:8000 --out reports/screenshots
"""
from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="reports/screenshots")
    ap.add_argument("--tabs", default="live,records,settings,stats")
    ap.add_argument("--camera", type=int, help="camera id to open in the zone editor")
    ap.add_argument("--mobile", action="store_true", help="also capture a phone-width screenshot")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-proxy-server"])
        pg = b.new_page(viewport={"width": 1440, "height": 900})
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.goto(a.server, wait_until="domcontentloaded")
        pg.wait_for_timeout(2500)
        for tab in a.tabs.split(","):
            pg.click(f"#tabs button[data-tab={tab}]")
            if tab == "settings" and a.camera:
                pg.click(f".cam[data-id='{a.camera}'] button[data-act=configure]")
                pg.wait_for_timeout(4000)
            pg.wait_for_timeout(2500)
            path = out / f"{tab}.png"
            pg.screenshot(path=str(path), full_page=True)
            print("saved", path)
        if a.mobile:
            m = b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
            m.goto(a.server + "/#stats", wait_until="domcontentloaded")
            m.wait_for_timeout(2500)
            m.screenshot(path=str(out / "mobile_stats.png"), full_page=True)
            print("saved", out / "mobile_stats.png")
        b.close()
    # MJPEG streams aborted by navigation are reported as console errors by Chromium; ignore those
    real = [e for e in errors if "ERR_ABORTED" not in e and "net::" not in e]
    print("browser errors:", real or "none")
    return 1 if real else 0


if __name__ == "__main__":
    raise SystemExit(main())
