"""Use only tiny invented tapes, labels and predictors. No study data or fitting."""

import csv
import hashlib
import json
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from pmrl.agents import baseline
from pmrl.replay import replay
from pmrl.spec import Action, BookSnapshot

START = 1_767_225_600_000
BTC = "btc-updown-5m-1767225600"
ETH = "eth-updown-5m-1767225600"
DOGE = "doge-updown-5m-1767225600"


@pytest.fixture
def scorer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("experiments.archive_score")


class Recorder:
    def __init__(self, action=Action.JOIN, algorithm="q", seed=11):
        self.action = action
        self.states = []
        self.metadata = {"algorithm": algorithm, "seed": seed, "actual_steps": 1_048_576}

    def act(self, observation):
        self.states.append(observation)
        return self.action


def _reference(token_id, settlement):
    return {
        "session_start_ms": START,
        "session_end_ms": START + 300_000,
        "token_id": token_id,
        "settlement": settlement,
    }


@pytest.fixture
def tiny(scorer, tmp_path, monkeypatch):
    markets = {BTC: _reference("1", 1), ETH: _reference("2", 0), DOGE: _reference("3", 0)}
    segments = []

    def add(slug, start, bids):
        path = tmp_path / f"segment-{len(segments)}.jsonl"
        with path.open("w") as f:
            for i, bid in enumerate(bids):
                book = BookSnapshot(
                    START + (start + i) * 1000,
                    markets[slug]["token_id"],
                    bid / 100,
                    (bid + 2) / 100,
                    1,
                    1,
                )
                f.write(json.dumps(asdict(book)) + "\n")
        segments.append(
            {
                "market_slug": slug,
                "path": path.name,
                "start_ms": START + 1000 * start,
                "end_ms": START + 1000 * (start + len(bids) - 1),
                "rows": len(bids),
                "tick_size": 0.01,
            }
        )

    # A price jump at an adjacent second crosses the old ask, but the segment changed.
    add(BTC, 60, [48, 44])
    add(BTC, 62, [52, 52])
    add(ETH, 150, [50] * 150)
    manifest = {
        "markets": markets,
        "tapes": segments,
        "counts": {"written_rows": 154, "segments": 3},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(scorer, "_COUNTS", (3, 2))
    return manifest


def test_session_clock_and_single_settlement_even_across_adjacent_breaks(scorer, tiny, tmp_path):
    ref = tiny["markets"][BTC]
    books = scorer._books(tmp_path, tiny["tapes"][:2], ref)
    assert [b.gap_before for b in books] == [False, False, True, False]
    policy = Recorder()
    result = scorer._measure(books, policy, ref)
    states = np.array(policy.states)
    np.testing.assert_allclose(states[:, 3], np.array([240, 239, 238, 237]) / 300)
    np.testing.assert_allclose(states[:, 4], [0, -0.04, 0, 0])
    np.testing.assert_allclose(states[:, 2], [0, 0.2, 0.2, 0.2])
    assert result["fills"] == 1
    assert result["inventory"] == 1
    assert result["marked_pnl"] == pytest.approx(0.05)
    assert result["settled_pnl"] == pytest.approx(0.52)
    assert result["settled_pnl_with_fee"] == pytest.approx(0.515)
    assert result["eligible_quotes"] == 4 and result["quotes"] == 8
    assert result["quoted_pairs"] == 2

    other = Recorder()
    flipped = scorer._measure(books, other, {**ref, "settlement": 0})
    np.testing.assert_array_equal(other.states, states)
    assert flipped["settled_pnl"] == pytest.approx(-0.48)
    assert flipped["marked_pnl"] == result["marked_pnl"]


def test_same_account_across_elapsed_gaps_and_signed_short_exposure(scorer):
    books = [
        BookSnapshot(START + t * 1000, "1", bid, ask, 10, 10, gap_before=t == 295)
        for t, bid, ask in [
            (2, 0.48, 0.5),
            (3, 0.52, 0.54),
            (295, 0.45, 0.47),
            (296, 0.45, 0.47),
        ]
    ]
    policy = Recorder(Action.ASK)
    result = scorer._measure(books, policy, _reference("1", 1))
    assert result["inventory"] == -1 and result["abs_inventory"] == 1
    assert result["settled_pnl"] == pytest.approx(-0.5)
    assert result["marked_pnl"] == pytest.approx(0.04)
    assert result["eligible_quotes"] == result["quoted_pairs"] == 2
    assert policy.states[2][3] == pytest.approx(5 / 300)
    assert policy.states[2][4] == 0


def test_no_cross_market_carry_and_equal_weight_after_averaging_fits(scorer, tiny, tmp_path):
    join, idle = Recorder(), Recorder(Action.IDLE, seed=29)
    models = {"q-1048576-11": join, "q-1048576-29": idle}
    coverage, raw, averages = scorer._evaluate(tmp_path, tiny, models)
    assert len(coverage) == 3 and len(raw) == 10 and len(averages) == 8
    assert join.states[4][2] == 0
    assert all(r["settled_pnl"] == r["fills"] == 0 for r in raw if r["market_slug"] == ETH)
    assert all(r["market_slug"] != DOGE for r in raw)
    stats = scorer._summarize(coverage, averages)
    assert stats["coverage"] == {"markets": 3, "included": 2, "omitted": 1}
    assert stats["all"]["windows"] == 1
    assert stats["all"]["usable_pairs"] == 151
    assert stats["retained_150"]["markets"] == 1
    assert stats["retained_150"]["policies"]["fixed"]["no_fill_share"] == 1
    assert stats["by_asset"]["doge"]["omitted"] == 1
    assert stats["by_asset"]["doge"]["policies"] == {}
    assert stats["by_asset"]["btc"]["policies"]["q"]["mean_settled_pnl"] == pytest.approx(0.26)
    fixed = stats["all"]["policies"]["fixed"]
    assert fixed["total_quotes"] == 308 and fixed["total_eligible_quotes"] == 302
    assert fixed["total_quoted_pairs"] == 151
    assert fixed["mean_settled_pnl"] == pytest.approx(
        0.26
    )  # 4-row and 150-row markets weigh equally.
    learned = stats["all"]["policies"]["q"]
    assert learned["mean_settled_pnl"] == pytest.approx(0.13)
    assert learned["delta_settled_pnl"] == pytest.approx(-0.13)
    assert learned["no_fill_share"] == pytest.approx(0.75)
    assert learned["mean_abs_inventory"] == pytest.approx(0.25)
    assert learned["mean_settled_pnl_with_fee"] == pytest.approx(0.515 / 4)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        scorer._summarize(coverage, averages + [averages[0]])


def test_latency_boundary_is_mechanical(scorer, tiny, tmp_path):
    ref = tiny["markets"][BTC]
    books = scorer._books(tmp_path, tiny["tapes"][:2], ref)
    fills = [
        replay(
            books,
            baseline("fixed"),
            scorer._CONFIG,
            session_ms=(START, START + 300_000),
            latency_ms=delay,
        )["fills"]
        for delay in (0, 999, 1000)
    ]
    assert fills == [1, 1, 0]


@pytest.mark.parametrize(
    ("field", "value"),
    [("source_ms", 0), ("tick_size", 0.001), ("token_id", "4"), ("gap_before", True)],
)
def test_reject_incompatible_tapes(scorer, tiny, tmp_path, field, value):
    path = tmp_path / tiny["tapes"][0]["path"]
    rows = path.read_text().splitlines()
    rows = [json.dumps({**json.loads(row), field: value}) for row in rows]
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="Invalid Up tape"):
        scorer._evaluate(tmp_path, tiny, {})


def test_reject_missing_market_or_out_of_sequence_segments(scorer, tiny, tmp_path):
    with pytest.raises(ValueError, match="coverage"):
        scorer._coverage({**tiny, "tapes": tiny["tapes"][:2]})
    tiny["tapes"].reverse()
    with pytest.raises(ValueError, match="overlapping"):
        scorer._evaluate(tmp_path, tiny, {})


def test_cli_offline_with_all_fits_and_provenance(scorer, tiny, tmp_path, monkeypatch):
    def prepare(root, *, offline):
        assert root == tmp_path and offline is True
        return tiny

    def frozen(root, budgets):
        assert root == tmp_path and budgets == (1048576,)
        models = {
            f"{name}-1048576-{seed}": Recorder(Action.IDLE, name, seed)
            for name in ("q", "dqn", "ppo")
            for seed in (11, 29, 47, 71, 97)
        }
        return models, {}, {}

    monkeypatch.setattr(scorer.archive, "prepare", prepare)
    monkeypatch.setattr(scorer.score, "_models", frozen)
    out = tmp_path / "results"
    argv = ["--archive", str(tmp_path), "--root", str(tmp_path), "--out", str(out)]
    scorer.main(argv)
    report = json.loads((out / "summary.json").read_text())
    assert report["all"]["policies"]["dqn"]["fits"] == 5
    assert report["source"] == {"counts": tiny["counts"]}
    for name, count in (("coverage", 3), ("fits", 36), ("markets", 12)):
        data = (out / f"{name}.csv").read_bytes()
        assert report["sha256"][f"{name}.csv"] == hashlib.sha256(data).hexdigest()
        rows = list(csv.DictReader(data.decode().splitlines()))
        assert len(rows) == count
        if name == "fits":
            btc_dqn = [r for r in rows if r["market_slug"] == BTC and r["algorithm"] == "dqn"]
            assert {int(r["training_seed"]) for r in btc_dqn} == {11, 29, 47, 71, 97}
    with pytest.raises(SystemExit, match="2"):
        scorer.main(argv)


def test_optional_converter_round_trip_on_invented_parquet(scorer, tmp_path, monkeypatch):
    duckdb = pytest.importorskip("duckdb")
    archive = scorer.archive
    path = tmp_path / "raw" / archive.FILENAME
    path.parent.mkdir()
    with duckdb.connect(":memory:") as db:
        db.execute(
            """
            COPY (
              SELECT 'btc-updown-5m-1767225600' AS market_slug, 'btc' AS coin,
                  '5m' AS contract_length, 'Up' AS outcome, '1' AS token_id,
                  to_timestamp(1767225900) AS market_end_at,
                  to_timestamp(1767225600+t) AS captured_at, 300-t AS seconds_to_close,
                  [bid::DOUBLE] AS bid_prices, [1] AS bid_sizes,
                  [ask::DOUBLE] AS ask_prices, [1] AS ask_sizes,
                  bid::DOUBLE AS best_bid, ask::DOUBLE AS best_ask, false AS crossed
              FROM (VALUES (60,0.48,0.50),(61,0.44,0.46),(150,0.52,0.54),(151,0.52,0.54))
              AS s(t,bid,ask) ORDER BY t
            ) TO ? (FORMAT parquet)
            """,
            [str(path)],
        )
    markets = {BTC: {**_reference("1", 1), "market_id": "10", "event_id": "11"}}
    data = json.dumps(markets, sort_keys=True, separators=(",", ":")).encode()
    monkeypatch.setattr(archive, "SIZE", path.stat().st_size)
    monkeypatch.setattr(archive, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(archive, "REFERENCE_SHA256", hashlib.sha256(data).hexdigest())
    with monkeypatch.context() as patch:
        patch.setattr(archive, "_markets", lambda *args: markets)
        archive.prepare(tmp_path, offline=True)
    monkeypatch.setattr(scorer, "_COUNTS", (1, 1))
    monkeypatch.setattr(scorer.score, "_models", lambda *args: ({}, {}, {}))
    out = tmp_path / "scores"
    scorer.run(tmp_path, tmp_path, out)
    report = json.loads((out / "summary.json").read_text())
    assert report["all"]["usable_pairs"] == 2
    assert report["all"]["policies"]["fixed"]["mean_settled_pnl"] == pytest.approx(0.52)
    assert report["retained_150"]["markets"] == 0
    # The pinned conversion must reject any subsequent change to a tape.
    next((tmp_path / "tapes").glob("*.jsonl")).write_text("invalid")
    with pytest.raises(FileExistsError):
        scorer.run(tmp_path, tmp_path, tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()


def test_transfer_reuses_controls_once_and_keeps_reward_modes_separate(scorer, tiny, tmp_path):
    transfer = import_module("experiments.transfer")
    models = {
        f"{mode}-{s}": Recorder(action=action, algorithm="ppo", seed=s)
        for mode, action in (("binary", Action.JOIN), ("innovation", Action.IDLE))
        for s in transfer.replicate_fit.SEEDS
    }
    results, rows = transfer.compare(tmp_path, tiny, models)
    assert len(rows) == 2 * (24 + len(scorer._RULES))
    assert len({(r["market_slug"], r["policy"]) for r in rows}) == len(rows)
    for treatment, expected in (("binary", 0.26), ("innovation", 0.0)):
        report = results[treatment]
        assert len(report["fits"]) == 12
        assert all(v["settled_pnl"] == pytest.approx(expected) for v in report["fits"].values())
        assert report["all"]["policies"]["ppo"]["mean_settled_pnl"] == pytest.approx(expected)
        assert report["retained_150"]["policies"]["ppo"]["mean_settled_pnl"] == 0
