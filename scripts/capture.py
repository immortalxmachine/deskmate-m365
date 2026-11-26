"""Capture real screenshots + a demo video of the running app with Playwright.

Prerequisites: API on :8010 and Streamlit UI on :8510 are running.
    python scripts/capture.py            # screenshots 01-03 + docs/screenshots/_raw/*.webm
    python scripts/capture.py ci <url>   # screenshot of a GitHub Actions run page (05-ci.png)
"""

import shutil
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
RAW = OUT / "_raw"
UI = "http://localhost:8510"
API = "http://localhost:8010"
QUESTION = "Outlook keeps asking for my password and says trying to connect. How do I fix it?"
FOLLOW_UP = "I already tried that and Outlook still keeps prompting. What else can I do?"
ANSWER_TIMEOUT = 600_000  # local CPU models can be slow


def wait_for_answers(page, count: int) -> None:
    """Wait until `count` answers are rendered (each answer ends with a 'top retrieval score' caption)."""
    page.wait_for_function(
        f"[...document.querySelectorAll('p')].filter(p => p.innerText.includes('top retrieval score')).length >= {count}",
        timeout=ANSWER_TIMEOUT,
    )
    page.wait_for_timeout(1500)


def capture_app() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(viewport={"width": 1280, "height": 900}, record_video_dir=str(RAW),
                                      record_video_size={"width": 1280, "height": 900})
        page = context.new_page()
        page.goto(UI)
        page.wait_for_selector("text=API online", timeout=120_000)
        page.wait_for_timeout(1000)

        box = page.get_by_placeholder("Describe your Microsoft 365 problem…")
        box.click()
        box.type(QUESTION, delay=25)
        box.press("Enter")
        wait_for_answers(page, 1)
        page.screenshot(path=str(OUT / "01-chat.png"), full_page=True)

        box.click()
        box.type(FOLLOW_UP, delay=25)
        box.press("Enter")
        wait_for_answers(page, 2)
        page.get_by_role("button", name="Raise ticket").click()
        page.wait_for_selector("text=created", timeout=ANSWER_TIMEOUT)
        page.wait_for_timeout(1500)
        page.mouse.wheel(0, 3000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(OUT / "02-ticket.png"), full_page=True)
        video_path = page.video.path()
        context.close()
        shutil.move(video_path, RAW / "demo.webm")

        # Swagger UI: run POST /chat with a sample body.
        page = browser.new_page(viewport={"width": 1280, "height": 1000})
        page.goto(f"{API}/docs")
        page.click("#operations-default-chat_chat_post")
        page.click("text=Try it out")
        page.fill("#operations-default-chat_chat_post textarea.body-param__text",
                  '{\n  "message": "Teams shows Status unknown for a colleague",\n  "session_id": "swagger-demo"\n}')
        page.click("#operations-default-chat_chat_post .execute")
        page.wait_for_selector("#operations-default-chat_chat_post .response-col_status:has-text('200')",
                               timeout=ANSWER_TIMEOUT)
        page.locator("#operations-default-chat_chat_post .live-responses-table").scroll_into_view_if_needed()
        page.wait_for_timeout(800)
        page.locator("#operations-default-chat_chat_post").screenshot(path=str(OUT / "03-api-docs.png"))
        browser.close()


def capture_ci(url: str) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto(url)
        page.wait_for_timeout(4000)
        page.screenshot(path=str(OUT / "05-ci.png"))
        browser.close()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "ci":
        capture_ci(sys.argv[2])
    else:
        capture_app()
