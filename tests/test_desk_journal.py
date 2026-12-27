"""Exercise the desk with a temporary journal, a controllable clock and no network."""

import csv
import io
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from pmrl import desk
from pmrl.desk_journal import Journal


@pytest.fixture
def local(tmp_path, monkeypatch):
    state = SimpleNamespace(
        now=1_800_000_000_000,
        path=tmp_path / "desk" / "paper.db",
        market={},
        book={},
        outcomes={},
        checks=[],
    )

    def discover(client, limit, query):
        n = int(query)
        return [
            {
                "id": query,
                "condition_id": f"0x{n:064x}",
                "tokens": [str(n * 2), str(n * 2 + 1)],
                "slug": f"example-{query}",
                "question": f"Question {query}?",
                "url": "",
                "outcomes": ["Up", "Down"],
                "min_size": 5,
                "fee_rate": 0.10,
                **deepcopy(state.market),
            }
        ]

    def fetch(client, market, index):
        return {
            "token_id": market["tokens"][index],
            "bids": [[0.4, 10]],
            "asks": [[0.5, 2], [0.6, 3]],
            "min_size": 1,
            "tick": 0.01,
            "received_ms": state.now,
            "source_ms": state.now - 100,
            **deepcopy(state.book),
        }

    def check(client, market, index):
        state.checks.append((market["id"], index))
        value = state.outcomes.get(market["id"])
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(desk, "_now", lambda: state.now)
    monkeypatch.setattr(desk, "discover_markets", discover)
    monkeypatch.setattr(desk, "fetch_book", fetch)
    monkeypatch.setattr(desk, "check_outcome", check)
    state.app = desk.Desk(object(), state.path)
    return state


def ticket(local, market_id="10", index=1, **updates):
    local.app.search(market_id)
    snap = local.app.snapshot(market_id, index)
    return {"ticket": snap["ticket"], "shares": 5, "probability": 0.8, **updates}


def test_record_uses_server_depth_and_locks_both_outcomes_across_restarts(local):
    data = ticket(
        local,
        note="  original  ",
        quote={"buy": {"cash": 0}},
        book={"asks": [[0.01, 100]]},
        market={"fee_rate": 0},
    )
    data["index"] = 0  # Ignore submitted market fields and use the server's ticket.
    report = local.app.price(data, save=True)
    assert report["open"] == 1 and report["open_cost"] == pytest.approx(2.922)
    assert report["pnl"] is report["brier"] is report["mid_brier"] is None
    entry = local.app.journal.pending()[0]
    assert entry["book"]["asks"] == [[0.5, 2], [0.6, 3]]
    assert entry["market"]["tokens"][entry["index"]] == entry["book"]["token_id"] == "21"
    assert entry["note"] == "original" and entry["saved_ms"] == local.now
    assert entry["quote"]["buy"]["fee"] == pytest.approx(0.122)
    assert entry["quote"]["expected_pnl"] == pytest.approx(1.078)
    with pytest.raises(ValueError):
        local.app.price({**data, "probability": 0.1}, save=True)
    local.app = desk.Desk(object(), local.path)
    with pytest.raises(ValueError):
        local.app.price(data, save=True)  # Tickets do not survive a restart.
    with pytest.raises(ValueError):
        local.app.price(ticket(local, index=0), save=True)
    assert local.app.journal.report() == report


def test_bad_inputs_never_leave_entries(local):
    data = ticket(local)
    for changes in [
        {"ticket": "unknown"},
        {"ticket": None},
        {"shares": True},
        {"shares": 5.0},
        {"shares": 1_000_001},
        {"probability": True},
        {"probability": float("nan")},
        {"probability": 50},
        {"note": "a" * 501},
        {"note": []},
    ]:
        with pytest.raises(ValueError):
            local.app.price({**data, **changes}, save=True)
    assert not local.app.journal.report()["items"]


@pytest.mark.parametrize(
    "market,book,request_edits",
    [
        ({"fee_rate": None}, {}, {}),
        ({}, {"bids": []}, {}),
        ({}, {"asks": []}, {}),
        ({}, {"asks": [[0.5, 4.99]]}, {}),
        ({}, {}, {"shares": 4}),
        ({}, {"min_size": 6}, {}),
        ({}, {}, {"probability": None}),
    ],
)
def test_ineligible_quote_previews_but_cannot_save(local, market, book, request_edits):
    local.market.update(market)
    local.book.update(book)
    data = ticket(local, **request_edits)
    preview = local.app.price(data)
    assert preview["reason"]
    with pytest.raises(ValueError):
        local.app.price(data, save=True)
    assert not local.app.journal.report()["items"]


def test_entry_needs_bid_for_benchmark_but_not_full_exit_liquidity(local):
    local.market["fee_rate"] = 0
    local.book["bids"] = [[0.4, 1]]
    data = ticket(local, probability=0)
    preview = local.app.price(data)
    assert not preview["reason"] and preview["roundtrip_loss"] is None
    report = local.app.price(data, save=True)
    assert report["items"][0]["expected_pnl"] == pytest.approx(-2.8)


@pytest.mark.parametrize("age,remaining", [(0, 30_000), (40_000, 20_000), (59_999, 1)])
def test_earlier_of_source_age_and_ticket_expiry_is_exclusive(local, age, remaining):
    local.book["source_ms"] = local.now - age
    data = ticket(local)
    assert local.app.price(data)["remaining_ms"] == remaining
    local.now += remaining - 1
    assert not local.app.price(data)["reason"]
    local.now += 1
    preview = local.app.price(data)
    assert preview["reason"] and preview["remaining_ms"] == 0
    with pytest.raises(ValueError):
        local.app.price(data, save=True)
    assert not local.app.journal.pending()


@pytest.mark.parametrize("source_offset,elapsed", [(1001, 0), (0, -1), (-60_001, 0)])
def test_source_time_and_clock_disagreement_fail_closed(local, source_offset, elapsed):
    local.book["source_ms"] = local.now + source_offset
    data = ticket(local)
    local.now += elapsed
    assert local.app.price(data)["reason"]
    with pytest.raises(ValueError):
        local.app.price(data, save=True)


def test_snapshot_checks_token_and_revalidates_old_identity(local):
    local.app.search("10")
    local.book["token_id"] = "999"
    with pytest.raises(ValueError):
        local.app.snapshot("10", 1)
    local.book.clear()
    local.now += 60_001
    local.market["tokens"] = ["111", "222"]
    with pytest.raises(ValueError):
        local.app.snapshot("10", 1)


def test_recheck_unresolved_and_error_entries_only_and_score_each_forecast_once(local):
    for market_id, side, p in [("10", 1, 0.8), ("11", 0, 0.3), ("12", 0, 0.9)]:
        local.app.price(ticket(local, market_id, side, probability=p), save=True)
        local.now += 100
    local.outcomes = {"10": 1, "11": httpx.ReadTimeout("offline"), "12": None}
    first = local.app.resolve()
    assert first["checked"] == 3 and first["confirmed"] == 1 and first["errors"] == ["11"]
    assert local.checks == [("10", 1), ("11", 0), ("12", 0)]
    report = first["report"]
    assert report["settled"] == 1 and report["open"] == 2
    assert report["open_cost"] == pytest.approx(2 * 2.922)
    assert report["brier"] == pytest.approx(0.04)
    assert report["pnl"] == pytest.approx(5 - 2.922)
    assert all(item["checked_ms"] == local.now for item in report["items"])
    assert report["items"][0]["pnl"] is report["items"][0]["brier"] is None

    local.now += 3000
    local.checks.clear()
    local.outcomes = {"10": 0, "11": 0, "12": ValueError("resolution mismatch")}
    second = local.app.resolve()
    assert second["checked"] == 2 and second["confirmed"] == 1 and second["errors"] == ["12"]
    assert local.checks == [("11", 0), ("12", 0)]
    report = second["report"]
    assert report["settled"] == 2 and report["open"] == 1
    assert report["open_cost"] == pytest.approx(2.922)
    assert report["pnl"] == pytest.approx(5 - 2 * 2.922)
    assert report["brier"] == pytest.approx((0.2**2 + 0.3**2) / 2)
    assert report["mid_brier"] == pytest.approx((0.55**2 + 0.45**2) / 2)
    assert report["items"][-1]["outcome"] == "Down"
    assert [item["result"] for item in report["items"]] == [None, 0, 1]
    journal = Journal(local.path)
    journal.check(f"0x{10:064x}", 0, local.now)
    assert journal.report() == report
    local.outcomes["12"] = 1
    final = local.app.resolve()
    assert final["checked"] == final["confirmed"] == 1
    assert final["report"]["open_cost"] == final["report"]["open"] == 0
    assert local.app.resolve()["checked"] == 0


def test_pending_batch_prioritizes_never_checked_and_limits_work(local):
    for number in range(1, 14):
        local.app.price(ticket(local, str(number)), save=True)
        local.now += 1
    assert local.app.resolve()["checked"] == 12
    assert len(local.checks) == 12
    local.now += 10
    local.app.resolve()
    assert local.checks[12] == ("13", 1)


def test_nonbinary_payouts_leave_pending_row_untouched(local):
    local.app.price(ticket(local), save=True)
    initial = local.app.journal.report()
    for invalid in (True, 0.0, "1", -1, 2):
        with pytest.raises(ValueError):
            local.app.journal.check(f"0x{10:064x}", invalid, local.now)
    assert local.app.journal.report() == initial


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@"])
def test_csv_literal_text_and_multiline_quoting_do_not_change_storage(local, prefix):
    with pytest.raises(ValueError):
        local.app.journal.export()
    question = f" \t{prefix}Question?"
    note = f'{prefix}Text, "line one"\nline two é'
    local.market.update(question=question, outcomes=["Up", f"{prefix}Down"])
    original = local.app.price(ticket(local, note=note, probability=0), save=True)
    buffer = io.StringIO(local.app.journal.export().decode("utf-8-sig"), newline="")
    [row] = list(csv.DictReader(buffer))
    assert row["question"] == "'" + question
    assert row["outcome"] == "'" + prefix + "Down"
    assert row["note"] == "'" + note
    assert float(row["expected_pnl"]) == pytest.approx(-2.922)
    assert row["result"] == row["pnl"] == ""
    assert local.app.journal.report() == original


def test_condition_identity_ignores_hex_case(local):
    local.market["condition_id"] = "0x" + "Ab" * 32
    local.app.price(ticket(local), save=True)
    local.market["condition_id"] = local.market["condition_id"].lower()
    with pytest.raises(ValueError, match="locked"):
        local.app.price(ticket(local, index=0), save=True)
    local.outcomes["10"] = 1
    assert local.app.resolve()["report"]["settled"] == 1
