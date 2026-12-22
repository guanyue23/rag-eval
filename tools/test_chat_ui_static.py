"""Static local manual page: route, same-origin wiring, and DOM-id checks (zero LLM API)."""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402
from rag_service.chat_app import CHAT_UI_PATH, create_chat_app  # noqa: E402


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    html = CHAT_UI_PATH.read_text(encoding="utf-8")
    for marker in ["<!doctype html>", "三库问证台", 'id="composer"', 'id="evidenceDetail"',
                   'fetch(\'/api/chat\'', 'fetch(\'/health\'', "shiftKey",
                   'localStorage', "citations", "resolved_question", "evidence"]:
        expect(marker in html, "missing page marker: " + marker)
    expect(len(html.encode("utf-8")) > 30000, "page is unexpectedly small")
    expect(not re.search(r'(?:src|href)\s*=\s*["\']https?://', html, flags=re.I),
           "page must not load external scripts/styles/assets")
    scripts = re.findall(r"<script>([\s\S]*?)</script>", html)
    expect(len(scripts) == 1, "expected exactly one inline script")
    script = scripts[0]
    expect("innerHTML" not in script, "model text must render with textContent, not innerHTML")
    ids = set(re.findall(r'id="([^"]+)"', html))
    refs = set(re.findall(r"\$\('([^']+)'\)", script))
    missing = sorted(refs - ids)
    expect(not missing, "script references absent DOM ids: " + repr(missing))
    expect("正在查看本轮证据" in script and "等你说明" in script and "资料不足" in script,
           "status wording missing from script")
    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(checkpoint_db=Path(td) / "ui.sqlite3")
        with TestClient(app) as client:
            for path in ("/", "/chat"):
                response = client.get(path)
                expect(response.status_code == 200, path + " should return 200")
                expect(response.headers.get("content-type", "").lower().startswith("text/html"),
                       path + " content type")
                expect("no-store" in response.headers.get("cache-control", ""),
                       path + " should disable browser caching")
                expect(response.text == html, path + " should serve the exact static file")
            health = client.get("/health")
            expect(health.status_code == 200 and health.json()["runtime_loaded"] is False,
                   "opening the page must not load models or call an API")
            invalid = client.post("/api/chat", json={})
            expect(invalid.status_code == 422, "existing validation response should remain")
            missing_thread = client.get("/api/chat/chat-not-there")
            expect(missing_thread.status_code == 404, "missing thread should remain 404")
    print("CHAT UI STATIC TESTS PASSED:", len(html.encode("utf-8")), "bytes,",
          len(ids), "DOM ids, zero LLM calls")


if __name__ == "__main__":
    main()
