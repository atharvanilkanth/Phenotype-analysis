"""
Keep a free Streamlit Community Cloud app from showing the "wake up" screen.

Opens the app in a headless browser. If it has gone to sleep, clicks the
"Yes, get this app back up!" button and waits for the app to load. A normal
visit also counts as traffic, which resets the 12-hour sleep timer.

Usage: python keep_awake.py https://your-app.streamlit.app
"""

import re
import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

WAKE_BUTTON = re.compile(r"get this app back up", re.I)


def main(url: str) -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(8_000)

        button = page.get_by_role("button", name=WAKE_BUTTON)
        if button.count() > 0:
            print(f"{url}: asleep, waking it up")
            button.first.click()
            page.wait_for_timeout(90_000)  # give the app time to boot
        else:
            print(f"{url}: awake")

        # The app itself renders inside an iframe on streamlit.app; look for it there.
        for frame in page.frames:
            try:
                frame.wait_for_selector("[data-testid='stApp']", timeout=30_000)
                print(f"{url}: app loaded")
                break
            except PlaywrightTimeout:
                continue
        else:
            print(f"{url}: app did not finish loading on this visit (it may still be starting)")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
