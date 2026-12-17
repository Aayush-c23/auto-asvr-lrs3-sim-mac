"""Optional headless browser UI check (requires Playwright + Chrome/Chromium).

Run with a Python that has playwright installed:
  1) start server (fast check without voice cloning):
       SKIP_TTS=1 .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
  2) run check:
       AUTOAVSR_UI_BASE=http://127.0.0.1:8000 python tests/ui_check.py

On macOS: python3 -m pip install playwright && python3 -m playwright install chromium

Captures:
  temp/ui_preview_empty.png
  temp/ui_preview_populated.png
  temp/ui_preview_empty_mobile.png
  temp/ui_preview_populated_mobile.png
  temp/ui_preview_populated_history.png
  temp/desktop_live_job.png
  temp/ui_preview_live_speech.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "temp"
OUT.mkdir(parents=True, exist_ok=True)
BASE = os.getenv("AUTOAVSR_UI_BASE", "http://127.0.0.1:8000")


try:
    from playwright.sync_api import sync_playwright
except Exception as exc:  # pragma: no cover
    print(f"SKIP: playwright not installed ({exc})")
    sys.exit(0)


def check_overflow(page, label: str) -> None:
    overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    print(f"{label}_OVERFLOW_PX", overflow)
    assert overflow <= 2, f"horizontal overflow at {label}: {overflow}px"


def wait_health(page) -> None:
    """Wait until initial /api/health has resolved (platform tag stops saying checking…)."""
    page.wait_for_function(
        "document.querySelector('#platform-tag') && "
        "!document.querySelector('#platform-tag').textContent.includes('checking')",
        timeout=30000,
    )


def quiet_media(page) -> None:
    """Stop preview media before navigating so the browser does not abort in-flight video fetches."""
    try:
        page.evaluate(
            "() => { document.querySelectorAll('video, audio').forEach((v) => { "
            "try { v.pause(); v.removeAttribute('src'); v.load(); } catch (e) {} }); }"
        )
        page.wait_for_timeout(120)
    except Exception:
        pass


def main() -> int:
    errors: list[str] = []
    console_errors: list[str] = []
    with sync_playwright() as p:
        browser = None
        launch_attempts = [
            {"channel": "chrome"},
            {"channel": "msedge"},
            {},
        ]
        for kwargs in launch_attempts:
            try:
                browser = p.chromium.launch(headless=True, **kwargs)
                break
            except Exception:
                continue
        if browser is None:
            print("SKIP: no Chromium-based browser available")
            return 0

        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()
        page.on(
            "console",
            lambda msg: console_errors.append(f"console.{msg.type}: {msg.text}")
            if msg.type == "error"
            else None,
        )
        page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))

        def on_request_failed(req):
            failure = req.failure or ""
            # Media preview elements are deliberately cleared between test navigations;
            # the resulting ERR_ABORTED on /media/ or /samples-media/ is not an app error.
            if failure == "net::ERR_ABORTED" and ("/samples-media/" in req.url or "/media/" in req.url):
                return
            errors.append(f"requestfailed: {req.url} {failure}")

        page.on("requestfailed", on_request_failed)

        # ---------------- Empty state (desktop 1440x900) ----------------
        page.goto(BASE + "/", wait_until="domcontentloaded")
        wait_health(page)
        page.wait_for_function("document.querySelector('h1') && document.querySelector('h1').textContent.includes('READ LIPS')", timeout=15000)
        page.wait_for_function("document.querySelectorAll('.sample-btn').length >= 2", timeout=15000)
        assert "MAC" in page.locator("#hw-tag").inner_text()

        body_bg = page.evaluate("getComputedStyle(document.body).backgroundColor")
        print("BODY_BG", body_bg)
        assert body_bg == "rgb(247, 243, 232)", f"expected warm cream canvas, got {body_bg}"

        # empty-state patterns across cards
        for selector in (
            "#block1-body .empty-state",
            "#block2-body .empty-state",
            "#block3-body .empty-state",
            "#eval-empty .empty-state",
            "#voice-empty .empty-state",
        ):
            assert page.locator(selector).count() == 1, f"missing empty state: {selector}"
        assert page.locator("#voice-ready").evaluate("el => el.classList.contains('hidden')") is True
        assert page.locator("#block1-body .empty-icon").count() == 1

        page.screenshot(path=str(OUT / "ui_preview_empty.png"), full_page=True)

        # single-mode Mac UI: no hardware profile switch
        assert page.locator("#mode-laptop").count() == 0
        assert page.locator("#mode-gpu").count() == 0
        assert page.locator("#platform-tag").inner_text().strip() != "macOS · checking…"

        # voice source segmented toggle works
        page.locator(".seg-option", has_text="Upload Ref").click()
        assert page.locator('input[name="voice-source"][value="upload_ref"]').is_checked()
        page.locator(".seg-option", has_text="Clone Clip Speaker").click()
        assert page.locator('input[name="voice-source"][value="clone_input"]').is_checked()

        # ---------------- Empty state (mobile 390x844) ----------------
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(350)
        check_overflow(page, "EMPTY_MOBILE")
        page.screenshot(path=str(OUT / "ui_preview_empty_mobile.png"), full_page=True)

        # ---------------- Populated fixture (desktop 1440x900) ----------------
        quiet_media(page)
        page.set_viewport_size({"width": 1440, "height": 900})
        page.goto(BASE + "/?fixture=1", wait_until="domcontentloaded")
        wait_health(page)
        page.wait_for_selector("#fixture-banner:not(.hidden)", timeout=20000)
        page.wait_for_function(
            "document.querySelector('#card-block3 .sentence-quote') && "
            "document.querySelector('#card-block3 .sentence-quote').textContent.includes('lip-reading')",
            timeout=20000,
        )
        assert "AUDIO STRIPPED" in page.locator("#strip-badge").inner_text()
        assert "0 Audio Streams" in page.locator("#strip-badge").inner_text()
        assert "0 Audio Streams Verified" in page.locator("#strip-stamp").inner_text()
        assert page.locator("#wer-value").inner_text().strip() == "0.0%"
        assert page.locator("#match-status").inner_text().strip() == "PERFECT MATCH"

        page.wait_for_function(
            "!document.querySelector('#player-original [data-role=play]').disabled", timeout=20000
        )
        page.wait_for_function(
            "!document.querySelector('#player-recreated [data-role=play]').disabled", timeout=20000
        )
        done = page.locator("#stepper .step.done").count()
        assert done == 5, f"expected all 5 stepper stages done, got {done}"
        assert page.locator(".phoneme-chip").count() >= 4
        assert page.locator(".chip").count() >= 1
        assert page.locator("#synth-text").inner_text().strip().startswith("Hello world")
        assert page.locator("#block1-badge").inner_text().strip() != "—"
        assert page.locator("#eval-stack").evaluate("el => !el.classList.contains('hidden')") is True
        assert page.locator("#eval-empty .empty-state").count() == 0

        token_styles = page.evaluate(
            """() => {
              const cs = (sel) => getComputedStyle(document.querySelector(sel));
              return {
                workspaceShadow: cs('.workspace').boxShadow,
                workspaceRadius: cs('.workspace').borderRadius,
                workspaceBorder: cs('.workspace').borderTopWidth + ' ' + cs('.workspace').borderTopColor,
                blockShadow: cs('.block-card').boxShadow,
                blockRadius: cs('.block-card').borderRadius,
                btnPrimaryBg: cs('.btn-primary').backgroundColor,
                btnPrimaryShadow: cs('.btn-primary').boxShadow,
                waveBg: cs('.wave-player').backgroundColor,
                navBg: cs('.topnav').backgroundColor,
              };
            }"""
        )
        print("TOKEN_STYLES", json.dumps(token_styles))
        assert token_styles["workspaceShadow"].endswith("6px 6px 0px 0px"), token_styles["workspaceShadow"]
        assert token_styles["workspaceRadius"] == "24px", token_styles["workspaceRadius"]
        assert token_styles["workspaceBorder"] == "2px rgb(24, 24, 27)", token_styles["workspaceBorder"]
        assert token_styles["blockShadow"].endswith("4px 4px 0px 0px"), token_styles["blockShadow"]
        assert token_styles["blockRadius"] == "18px", token_styles["blockRadius"]
        assert token_styles["btnPrimaryBg"] == "rgb(24, 24, 27)", token_styles["btnPrimaryBg"]
        assert token_styles["btnPrimaryShadow"].endswith("3px 3px 0px 0px"), token_styles["btnPrimaryShadow"]
        assert token_styles["waveBg"] == "rgb(24, 24, 27)", token_styles["waveBg"]
        assert token_styles["navBg"] == "rgb(255, 255, 255)", token_styles["navBg"]

        page.screenshot(path=str(OUT / "ui_preview_populated.png"), full_page=True)

        # history drawer
        page.click("#history-toggle")
        page.wait_for_selector("#history-drawer:not([hidden])")
        page.wait_for_selector(".history-item", timeout=10000)
        assert page.locator(".history-item").count() >= 1
        page.screenshot(path=str(OUT / "ui_preview_populated_history.png"), full_page=True)
        page.click("#history-close")
        page.wait_for_function("document.querySelector('#history-drawer').hidden === true", timeout=5000)

        # ---------------- Populated fixture (mobile 390x844) ----------------
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(350)
        check_overflow(page, "POPULATED_MOBILE")
        page.screenshot(path=str(OUT / "ui_preview_populated_mobile.png"), full_page=True)

        # ---------------- Live job via sample clip button (real backend pipeline) ----------------
        quiet_media(page)
        page.set_viewport_size({"width": 1440, "height": 900})
        page.goto(BASE + "/", wait_until="domcontentloaded")
        wait_health(page)
        page.wait_for_selector(".sample-btn", timeout=15000)
        silent_btn = page.locator(".sample-btn", has_text="Silent")
        if silent_btn.count() == 0:
            silent_btn = page.locator(".sample-btn")
        silent_btn.first.click()
        page.wait_for_function(
            "['COMPLETED','PARTIAL','ERROR'].some(s => document.querySelector('#pipeline-status-pill').textContent.includes(s))",
            timeout=180000,
        )
        page.wait_for_timeout(600)
        status_text = page.locator("#pipeline-status-pill").inner_text()
        print("LIVE_PIPELINE_STATUS", status_text)
        assert "ERROR" not in status_text, status_text
        assert "AUDIO STREAMS: 0" in page.locator("#footer-strip").inner_text()
        assert "SILENT INPUT" in page.locator("#match-status").inner_text()
        assert "0 Audio Streams" in page.locator("#strip-badge").inner_text()
        assert page.locator("#footer-job-id").inner_text().startswith("job_")
        page.screenshot(path=str(OUT / "desktop_live_job.png"), full_page=True)

        # ---------------- Live accuracy check on a real speech sample ----------------
        quiet_media(page)
        page.goto(BASE + "/", wait_until="domcontentloaded")
        wait_health(page)
        page.wait_for_selector(".sample-btn", timeout=15000)
        speech_btn = page.locator(".sample-btn", has_text="Good News")
        if speech_btn.count() == 0:
            speech_btn = page.locator(".sample-btn").filter(has_not_text="Silent")
        speech_btn.first.click()
        page.wait_for_function(
            "['COMPLETED','PARTIAL','ERROR'].some(s => document.querySelector('#pipeline-status-pill').textContent.includes(s))",
            timeout=240000,
        )
        page.wait_for_timeout(600)
        status_text = page.locator("#pipeline-status-pill").inner_text()
        print("LIVE_SPEECH_STATUS", status_text)
        assert "ERROR" not in status_text, status_text
        wer_text = page.locator("#wer-value").inner_text().strip().replace("%", "")
        match_text = page.locator("#match-status").inner_text().strip()
        print("LIVE_SPEECH_WER", wer_text, "MATCH", match_text)
        assert wer_text and float(wer_text) <= 15.0, f"live speech WER too high: {wer_text}%"
        assert match_text in ("PERFECT MATCH", "HIGH ACCURACY"), match_text
        assert page.locator(".phoneme-chip").count() >= 15
        assert page.locator("#block2-badge").inner_text().strip() == "AUTO-AVSR CTC"
        page.screenshot(path=str(OUT / "ui_preview_live_speech.png"), full_page=True)

        ctx.close()
        browser.close()

    print("PAGE_ERRORS", json.dumps(errors, indent=2))
    print("CONSOLE_ERRORS", json.dumps(console_errors, indent=2))
    assert not errors, f"page/request errors: {errors}"
    assert not console_errors, f"console errors: {console_errors}"
    print("UI_CHECK_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
