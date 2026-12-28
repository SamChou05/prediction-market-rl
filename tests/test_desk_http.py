"""Exercise the real loopback routes with an isolated journal and offline market data."""

import csv
import io
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import httpx
import pytest

from pmrl import cli, desk

CONDITION = "0x" + "ab" * 32
MARKET = {
    "id": "41",
    "slug": "team-winner",
    "question": "Which team wins?",
    "conditionId": CONDITION,
    "outcomes": ["Gold", "Blue"],
    "clobTokenIds": ["11", "22"],
    "active": True,
    "closed": False,
    "enableOrderBook": True,
    "acceptingOrders": True,
    "orderMinSize": "5",
    "feeSchedule": {"takerOnly": True, "rate": 0.1, "exponent": 1},
}
POST = {"X-PMRL": "desk", "Content-Type": "application/json"}


def _public(request):
    assert request.method == "GET"
    if request.url.path == "/markets/42":
        raise httpx.ReadTimeout("upstream details")
    data = {
        "/markets": [MARKET],
        "/book": {
            "market": CONDITION,
            "asset_id": request.url.params.get("token_id"),
            "timestamp": str(time.time_ns() // 1_000_000),
            "tick_size": "0.01",
            "min_order_size": "5",
            "bids": [{"price": "0.46", "size": "10"}],
            "asks": [{"price": "0.50", "size": "10"}],
        },
        "/markets/41": MARKET
        | {"closed": True, "resolutionStatus": "resolved", "outcomePrices": ["0", "1"]},
        f"/markets/{CONDITION}": {
            "market_slug": MARKET["slug"],
            "condition_id": CONDITION,
            "closed": True,
            "tokens": [
                {"token_id": "11", "price": 0, "winner": False, "outcome": "Gold"},
                {"token_id": "22", "price": 1, "winner": True, "outcome": "Blue"},
            ],
        },
    }
    return httpx.Response(200, json=data[request.url.path])


@pytest.fixture
def local(tmp_path):
    with httpx.Client(transport=httpx.MockTransport(_public)) as source:
        app = desk.Desk(source, tmp_path / "forecasts.sqlite3")
        with ThreadingHTTPServer(("127.0.0.1", 0), desk.handler(app)) as server:
            thread = Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
            )
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                with httpx.Client(base_url=url, trust_env=False, headers={"Origin": url}) as client:
                    yield client
            finally:
                server.shutdown()
                thread.join()


def test_page_and_local_only_requests(local):
    page = local.get("/").raise_for_status()
    assert page.headers["content-type"].startswith("text/html")
    assert "/forecasts.csv" in page.text and 'id="save"' in page.text
    assert page.headers["cache-control"] == "no-store"
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert local.get("/favicon.ico").status_code == 204
    for invalid in [
        {"Host": "elsewhere.invalid"},
        {"Origin": "https://elsewhere.invalid"},
        {"Sec-Fetch-Site": "cross-site"},
    ]:
        assert local.get("/api/journal", headers=invalid).status_code == 403
        assert local.post("/api/resolve", headers=POST | invalid, json={}).status_code == 403
    for headers in [{}, {"X-PMRL": "unknown"}, POST | {"Content-Type": "text/plain"}]:
        assert local.post("/api/save", headers=headers, json={}).status_code == 403


def test_price_log_resolve_and_export(local):
    [market] = local.get("/api/markets").raise_for_status().json()
    assert market["id"] == "41"
    snap = local.get("/api/book?id=41&index=1").raise_for_status().json()
    assert snap["book"]["token_id"] == "22"
    assert snap["ladder"][0]["cost"] == 2.625
    assert snap["ladder"][-1]["cost"] is None
    entry = {"ticket": snap["ticket"], "shares": 5, "probability": 0.6, "note": "Blue, café"}
    quote = local.post("/api/quote", headers=POST, json=entry).raise_for_status().json()
    assert quote["buy"]["cash"] == 2.625 and quote["expected_pnl"] == 0.375
    assert local.get("/api/journal").json()["open"] == 0
    saved = local.post("/api/save", headers=POST, json=entry).raise_for_status().json()
    assert saved["open"] == 1 and saved["open_cost"] == 2.625
    assert local.post("/api/save", headers=POST, json=entry).status_code == 400

    result = local.post("/api/resolve", headers=POST, json={}).raise_for_status().json()
    assert result["checked"] == result["confirmed"] == 1
    assert result["report"]["pnl"] == 2.375
    assert result["report"] == local.get("/api/journal").json()
    export = local.get("/forecasts.csv").raise_for_status()
    assert export.headers["content-type"].startswith("text/csv")
    assert 'attachment; filename="paper-forecasts.csv"' == export.headers["content-disposition"]
    [row] = csv.DictReader(io.StringIO(export.content.decode("utf-8-sig")))
    assert (row["market_id"], row["outcome"], row["note"]) == ("41", "Blue", entry["note"])
    assert row["result"] == "1" and float(row["pnl"]) == 2.375


def test_malformed_requests_and_unavailable_data(local):
    for body in (b"", b"{", b"[]", b"{}" + b" " * 5000):
        bad = local.post("/api/resolve", headers=POST, content=body)
        assert bad.status_code == 400 and bad.json()["error"]
    assert local.post("/api/save", headers=POST, json={"ticket": "bad"}).status_code == 400
    assert local.get("/api/book?id=41&index=bad").status_code == 400
    assert local.get("/unknown").status_code == 404
    assert local.post("/api/unknown", headers=POST, json={}).status_code == 404
    failure = local.get("/api/markets?q=42")
    assert failure.status_code == 502 and "upstream details" not in failure.text
    assert local.get("/api/journal").json()["items"] == []


def test_desk_cli_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(desk, "serve", lambda *args: calls.append(args))
    cli.main(["desk"])
    cli.main(["desk", "--journal", "local.db", "--port", "0", "--open"])
    assert calls == [
        (Path("runs/desk/forecasts.sqlite3"), 8765, False),
        (Path("local.db"), 0, True),
    ]


def test_journal_exit_uses_original_position_and_leaves_it_open(local, monkeypatch):
    local.get("/api/markets").raise_for_status()
    snap = local.get("/api/book?id=41").raise_for_status().json()
    request = {"market_id": "41", "shares": 1, "index": 1}
    assert local.post("/api/mark", headers=POST, json=request).status_code == 400
    entry = {"ticket": snap["ticket"], "shares": 5, "probability": 0.4}
    saved = local.post("/api/save", headers=POST, json=entry).raise_for_status().json()

    def mark(client, original):
        assert original["index"] == 0 and original["quote"]["shares"] == 5
        return {"market_id": original["market"]["id"], "proceeds": 2.5}

    monkeypatch.setattr(desk, "mark_open", mark)
    response = local.post("/api/mark", headers=POST, json=request).raise_for_status()
    assert response.json() == {"market_id": "41", "proceeds": 2.5}
    assert local.get("/api/journal").json() == saved
    local.post("/api/resolve", headers=POST, json={}).raise_for_status()
    assert local.post("/api/mark", headers=POST, json=request).status_code == 400


def test_scanner_routes_are_local_and_separate_from_personal_forecasts(local):
    assert 'href="/scanner"' in local.get("/").text
    page = local.get("/scanner").raise_for_status()
    assert "Mispricing scanner" in page.text and "/scanner.csv" in page.text
    state = local.get("/api/scanner").raise_for_status().json()
    assert state["enabled"] is False and state["observations"] == 0
    assert state["stats"]["pnl"] is None
    assert local.post("/api/scanner", headers=POST, json={"enabled": "true"}).status_code == 400
    assert local.post("/api/scanner", json={"enabled": True}).status_code == 403
    headers = POST | {"Origin": "https://other.invalid"}
    assert local.post("/api/scanner", headers=headers, json={"enabled": True}).status_code == 403
    for switch in [True, False]:
        action = local.post(
            "/api/scanner", headers=POST, json={"enabled": switch}
        ).raise_for_status()
        assert action.json()["enabled"] is switch
        assert local.get("/api/scanner").json()["enabled"] is switch
    assert local.get("/api/journal").json()["items"] == []
    assert (
        local.get("/scanner.csv").headers["content-disposition"]
        == 'attachment; filename="paper-scanner.csv"'
    )


def test_scanner_cli_enables_automation(monkeypatch):
    seen = []
    monkeypatch.setattr(
        desk, "serve", lambda path, port, launch, scan: seen.append((path, port, launch, scan))
    )
    cli.main(["desk", "--scan", "--open"])
    assert seen == [(Path("runs/desk/forecasts.sqlite3"), 8765, True, True)]
