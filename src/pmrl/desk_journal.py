"""Local, append-only forecasts. Only a verified resolution can change their status."""

import csv
import io
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean


class Journal:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS forecasts(
                condition TEXT PRIMARY KEY,
                saved_ms INTEGER NOT NULL,
                entry TEXT NOT NULL,
                payout INTEGER CHECK(payout IN (0, 1)),
                checked_ms INTEGER
                )"""
            )

    def add(self, entry: dict):
        """Keep one original forecast per contract, including the observed depth."""
        with closing(sqlite3.connect(self.path)) as db, db:
            try:
                db.execute(
                    "INSERT INTO forecasts(condition, saved_ms, entry) VALUES (?,?,?)",
                    (
                        entry["market"]["condition_id"].lower(),
                        entry["saved_ms"],
                        json.dumps(entry, allow_nan=False),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    "This market already has a forecast. The original is locked."
                ) from exc

    def open_entry(self, market_id: str) -> dict:
        """Only a saved, still open position can be marked to the current bids."""
        if not isinstance(market_id, str) or not market_id.isdecimal():
            raise ValueError("Select an open forecast from the journal.")
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                """SELECT entry FROM forecasts WHERE payout IS NULL
                AND json_extract(entry, '$.market.id')=?""",
                (market_id,),
            ).fetchone()
        if row is None:
            raise ValueError("No open forecast found for this market.")
        return json.loads(row[0])

    def pending(self) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                """SELECT entry FROM forecasts WHERE payout IS NULL
                ORDER BY checked_ms, saved_ms LIMIT 12"""
            )
            return [json.loads(entry) for (entry,) in rows]

    def check(self, condition: str, payout: int | None, now: int):
        if payout is not None and (type(payout) is not int or payout not in (0, 1)):
            raise ValueError("Expected a binary outcome")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "UPDATE forecasts SET checked_ms=?, payout=? WHERE condition=? AND payout IS NULL",
                (now, payout, condition.lower()),
            )

    def report(self) -> dict:
        items = []
        with closing(sqlite3.connect(self.path)) as db:
            for text, payout, checked in db.execute(
                "SELECT entry, payout, checked_ms FROM forecasts ORDER BY saved_ms DESC"
            ):
                entry = json.loads(text)
                q = entry["quote"]
                market = entry["market"]
                mid = (q["bid"] + q["ask"]) / 2
                items.append(
                    {
                        "saved_utc": datetime.fromtimestamp(
                            entry["saved_ms"] / 1000, UTC
                        ).isoformat(),
                        "market_id": market["id"],
                        "question": market["question"],
                        "url": market["url"],
                        "outcome": market["outcomes"][entry["index"]],
                        "probability": q["probability"],
                        "midpoint": mid,
                        "shares": q["shares"],
                        "vwap": q["buy"]["vwap"],
                        "fee": q["buy"]["fee"],
                        "cost": q["buy"]["cash"],
                        "breakeven": q["breakeven"],
                        "expected_pnl": q["expected_pnl"],
                        "result": payout,
                        "checked_ms": checked,
                        "pnl": q["shares"] * payout - q["buy"]["cash"]
                        if payout is not None
                        else None,
                        "brier": (q["probability"] - payout) ** 2 if payout is not None else None,
                        "mid_brier": (mid - payout) ** 2 if payout is not None else None,
                        "book_ms": entry["book"]["source_ms"],
                        "note": entry["note"],
                    }
                )
        scored = [r for r in items if r["result"] is not None]
        return {
            "items": items,
            "settled": len(scored),
            "open": len(items) - len(scored),
            "open_cost": sum(r["cost"] for r in items if r["result"] is None),
            "pnl": sum(r["pnl"] for r in scored) if scored else None,
            "brier": fmean(r["brier"] for r in scored) if scored else None,
            "mid_brier": fmean(r["mid_brier"] for r in scored) if scored else None,
        }

    def export(self) -> bytes:
        items = self.report()["items"]
        if not items:
            raise ValueError("No forecasts to export yet.")
        stream = io.StringIO(newline="")
        output = csv.writer(stream)
        output.writerow(items[0])
        for row in items:
            # A spreadsheet should treat public questions and user notes as literal text.
            output.writerow(
                "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
                for v in row.values()
            )
        return stream.getvalue().encode("utf-8-sig")
