"""Run the teacher's upload, preview and download flow in headless Edge."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.prepare_public import METHOD, public_origin
from vguard.run_state import file_sha256, write_json


def verify(origin, output):
    from playwright.sync_api import sync_playwright

    origin = public_origin(origin)
    output.mkdir(parents=True, exist_ok=False)
    errors = []
    insecure_requests = []
    started = time.monotonic()
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(channel="msedge", headless=True,
                                          args=["--autoplay-policy=no-user-gesture-required"])
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda request: insecure_requests.append(request.url)
                    if request.url.startswith("http://") else None)
            navigation = page.goto(origin + f"/#/methods/{METHOD}", wait_until="networkidle", timeout=30000)
            secure_context = page.evaluate("window.isSecureContext")
            tls = navigation.security_details()
            if origin.startswith("https://"):
                assert secure_context and tls, "Expected a browser-trusted HTTPS connection"
            page.get_by_role("heading", name="Voice Guard 语音隐私主动防御", exact=True).wait_for()
            page.screenshot(path=str(output / "method-page.png"), full_page=True)
            page.locator("#file_defend_audio").set_input_files(str(ROOT / "platform/samples" / METHOD / "input.wav"))
            page.locator("#parameter_fast_mode").check()
            page.locator("#parameter_method").select_option("vg")
            with page.expect_response(lambda response: response.url == origin + "/api/process"
                                      and response.request.method == "POST", timeout=3600000) as completed:
                page.get_by_role("button", name="开始处理", exact=True).click()
            response = completed.value
            assert response.status == 200, response.text()
            result = response.json()
            artifacts = page.locator(".artifact")
            artifacts.first.wait_for(timeout=30000)
            assert artifacts.count() == 6
            audio = page.locator(".artifact audio")
            assert audio.count() == 5
            media = []
            for index in range(audio.count()):
                player = audio.nth(index)
                player.evaluate('''async audio => {
                    await audio.play();
                    const deadline = performance.now() + 10000;
                    while (audio.currentTime === 0 && !audio.error && performance.now() < deadline)
                        await new Promise(resolve => setTimeout(resolve, 100));
                    audio.pause();
                }''')
                record = player.evaluate("audio => ({src: audio.currentSrc, duration: audio.duration, error: audio.error?.code ?? null, currentTime: audio.currentTime})")
                assert record["error"] is None and record["duration"] > 0 and record["currentTime"] > 0, record
                media.append(record)
            with page.expect_download(timeout=30000) as event:
                artifacts.nth(1).get_by_role("button", name="下载结果", exact=True).click()
            download = event.value
            assert download.suggested_filename == "defended.wav"
            destination = output / "defended.wav"
            download.save_as(str(destination))
            item = next(item for item in result["artifacts"] if item["filename"] == "defended.wav")
            from urllib.parse import urljoin
            actual = page.request.get(urljoin(origin + "/api/process", item["url"]))
            assert actual.ok and hashlib.sha256(actual.body()).hexdigest() == file_sha256(destination)
            assert not errors, errors
            if origin.startswith("https://"):
                assert not insecure_requests, insecure_requests
            page.locator(".result_panel").screenshot(path=str(output / "results.png"))
            receipt = {"checked_utc": datetime.now(timezone.utc).isoformat(),
                       "origin": origin, "browser": "Microsoft Edge", "job_id": result["meta"]["job_id"],
                       "artifacts": 6, "playable_audio": media, "downloaded": download.suggested_filename,
                       "download_sha256": file_sha256(destination), "page_errors": errors,
                       "secure_context": secure_context, "tls": tls,
                       "insecure_requests": insecure_requests,
                       "elapsed_s": round(time.monotonic() - started, 2)}
            write_json(output / "browser-verification.json", receipt)
            print(json.dumps(receipt, ensure_ascii=False, indent=2))
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.origin, args.out)
