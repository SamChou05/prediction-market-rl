"""Check published summaries and payout evidence in an offline checkout."""

import csv
import hashlib
import json
from importlib import import_module
from pathlib import Path
from statistics import fmean

import pytest

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results/metrics"
STREAM = METRICS / "stream"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_resolution_extracts_match_original_labels_and_input_hashes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    verify = import_module("experiments.resolve").verify
    primary = _read(STREAM / "summary.json")
    records = _read(STREAM / "resolutions.json")
    for attempt in primary["attempts"]:
        hour = str(attempt["hour"])
        record = records[hour]
        result = verify(record["gamma"], record["clob"], attempt["start"], attempt["token_id"])
        assert result == record["verified"]
        digest = hashlib.sha256((json.dumps(result, indent=2) + "\n").encode()).hexdigest()
        assert digest == record["original_outcome_sha256"]
        assert digest == primary["sha256"]["inputs"][hour + ".outcome.json"]
        if attempt["status"] == "admitted":
            assert result["settlement"] == attempt["settlement"]


def test_every_stream_case_reconciles_at_the_last_available_mark():
    report = _read(STREAM / "summary.json")
    capped = _read(STREAM / "clock-sensitivity.json")
    digest = hashlib.sha256((STREAM / "summary.json").read_bytes()).hexdigest()
    assert digest == capped["original_summary_sha256"]
    tape = STREAM / "sessions.csv"
    assert hashlib.sha256(tape.read_bytes()).hexdigest() == report["sha256"][tape.name]
    with tape.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    eligible = {a["hour"]: a["settlement"] for a in report["attempts"] if a["status"] == "admitted"}
    for group in report["groups"]:
        sample = [
            r for r in rows if all(r[k] == str(group[k]) for k in ("policy", "rule", "latency_ms"))
        ]
        assert len(sample) == len(eligible)
        assert {int(r["hour"]): int(r["settlement"]) for r in sample} == eligible
        for row in sample:
            change = (float(row["settlement"]) - float(row["last_mid"])) * int(row["inventory"])
            assert float(row["settled_pnl"]) == pytest.approx(float(row["marked_pnl"]) + change)
            net = int(row["buy_fills"]) - int(row["sell_fills"])
            assert int(row["inventory"]) == net * report["order_size"]
        for key, value in group.items():
            if key.startswith("mean_"):
                assert value == pytest.approx(fmean(float(r[key[5:]]) for r in sample))


def test_field_credits_only_the_observed_token_and_reconciles_cash():
    for record in _read(METRICS / "field.json").values():
        g, c = record["gamma"], record["clob"]
        market = record["report"]
        assert g["condition_id"] == c["condition_id"] and g["slug"] == c["market_slug"]
        assert g["closed"] is c["closed"] is True and g["status"] == "resolved"
        assert g["outcomes"] == ["Yes", "No"] and sorted(g["prices"]) == ["0", "1"]
        assert g["tokens"][0] == market["tape"]["token_id"]
        assert int(g["prices"][0]) == record["verified_yes_payout"]
        for i, token in enumerate(g["tokens"]):
            [item] = [t for t in c["tokens"] if t["token_id"] == token]
            assert item["outcome"] == g["outcomes"][i]
            assert item["price"] == int(g["prices"][i])
            assert item["winner"] is bool(item["price"])
        assert market["tape"]["snapshots"] + len(record["rejected_polls"]) == record["attempts"]
        for case in market["scenarios"]:
            for policy in case["policies"].values():
                q, cash = policy["inventory"], policy["pnl_if_zero"]
                assert policy["marked_pnl"] == pytest.approx(cash + q * case["mark"])
                assert policy["pnl_if_one"] == pytest.approx(cash + q)
