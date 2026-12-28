"""One immutable forward observation per symbol and start. Settlement is write-once."""

import csv
import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from pmrl.scan_engine import BANKROLL, MAX_OPEN, VERSION, now_ms
from pmrl.scan_stats import summary, trajectory


def _encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _item(data, result, checked, error):
    signal = data.get("signal", {})
    fill = data.get("recheck", {})
    market = data.get("market", {})
    reference = data.get("reference", {})
    entered = data["status"] == "trade"
    cost = fill["cost"] if entered else None
    return {
        "symbol": data["symbol"],
        "start": data["start"],
        "market_id": market.get("id"),
        "url": market.get("url", ""),
        "status": data["status"],
        "reason": data["reason"],
        "version": data["version"],
        "began_ms": data["began_ms"],
        "ticker_ms": reference.get("source_ms"),
        "decision_ms": data.get("decision_ms"),
        "book_ms": signal.get("source_ms"),
        "recheck_ms": fill.get("source_ms"),
        "recheck_received_ms": fill.get("received_ms"),
        "finished_ms": data["finished_ms"],
        "spot": reference.get("spot"),
        "anchor": reference.get("anchor"),
        "sigma": reference.get("sigma"),
        "forecast_sd": reference.get("forecast_sd"),
        "up": reference.get("up"),
        "fee_rate": market.get("fee_rate"),
        "bid": signal.get("bid"),
        "initial_vwap": signal.get("vwap"),
        "recheck_ask": fill.get("ask"),
        "side": signal.get("side"),
        "probability": signal.get("probability"),
        "midpoint": signal.get("midpoint"),
        "ask": signal.get("ask"),
        "edge": signal.get("edge"),
        "confirmed_edge": fill.get("edge"),
        "vwap": fill.get("vwap") if entered else None,
        "shares": data["shares"],
        "cost": cost,
        "gross_pnl": None if result is None else data["shares"] * (result - fill["vwap"]),
        "expected_pnl": fill["edge"] * data["shares"] if entered else None,
        "fee": fill.get("fee") if entered else None,
        "buffer": fill.get("buffer") if entered else None,
        "result": result,
        "pnl": None if result is None else result * data["shares"] - cost,
        "checked_ms": checked,
        "check_error": error,
    }


class Ledger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS observations(
              symbol TEXT NOT NULL, start INTEGER NOT NULL,
              detail TEXT NOT NULL, cost REAL, shares INTEGER,
              result INTEGER CHECK(result IN (0,1)),
              checked_ms INTEGER, error TEXT,
              PRIMARY KEY(symbol,start)
            );
            CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)
            db.execute("INSERT OR IGNORE INTO settings VALUES('version',?)", (VERSION,))
            if (
                db.execute("SELECT value FROM settings WHERE key='version'").fetchone()[0]
                != VERSION
            ):
                raise ValueError("Choose a separate file for this scanner version.")

    def enabled(self):
        with closing(sqlite3.connect(self.path)) as db:
            return bool(
                db.execute("SELECT 1 FROM settings WHERE key='enabled' AND value='1'").fetchone()
            )

    def enable(self, enabled):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO settings VALUES('enabled',?)", ("1" if enabled else "0",)
            )

    def seen(self, start):
        with closing(sqlite3.connect(self.path)) as db:
            return {
                row[0]
                for row in db.execute("SELECT symbol FROM observations WHERE start=?", (start,))
            }

    def record(self, data):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            cost = None
            if data["status"] == "trade":
                price = data["recheck"]["cost"]
                if not 0 < price <= data["shares"]:
                    raise ValueError("Invalid simulated fill")
                paid, received, exposure = db.execute("""
                    SELECT coalesce(sum(cost),0), coalesce(sum(shares*result),0),
                    coalesce(sum(CASE WHEN result IS NULL THEN cost ELSE 0 END),0)
                    FROM observations WHERE cost IS NOT NULL""").fetchone()
                if price > BANKROLL + received - paid or price + exposure > MAX_OPEN:
                    data = {**data, "status": "skip", "reason": "Paper capital limit"}
                else:
                    cost = price
            inserted = db.execute(
                """
                INSERT OR IGNORE INTO observations(symbol,start,detail,cost,shares)
                VALUES(?,?,?,?,?)""",
                (data["symbol"], data["start"], _encode(data), cost, data["shares"]),
            )
            return inserted.rowcount == 1

    def pending(self):
        now = now_ms()
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                """
                SELECT detail FROM observations WHERE result IS NULL AND cost IS NOT NULL
                AND start*1000+330000<=? AND (checked_ms IS NULL OR checked_ms<=?)
                ORDER BY checked_ms, start LIMIT 12""",
                (now, now - 60_000),
            )
            return [json.loads(text) for (text,) in rows]

    def settle(self, symbol, start, result, error=None):
        if result is not None and (type(result) is not int or result not in (0, 1)):
            raise ValueError("Unsupported payout")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """UPDATE observations SET result=?, checked_ms=?, error=?
                WHERE symbol=? AND start=? AND result IS NULL AND cost IS NOT NULL""",
                (result, now_ms(), error, symbol, start),
            )

    def rows(self):
        with closing(sqlite3.connect(self.path)) as db:
            return [
                _item(json.loads(detail), result, checked, error)
                for detail, result, checked, error in db.execute(
                    "SELECT detail,result,checked_ms,error FROM observations ORDER BY start DESC,symbol"
                )
            ]

    def report(self):
        rows = self.rows()
        trades = [r for r in rows if r["status"] == "trade"]
        stats = summary(trades)
        first = rows[-1]["start"] if rows else None
        cutoff = first + 168 * 3600 if first is not None else None
        cohort = [r for r in rows if r["start"] < cutoff]
        review = (
            stats
            if len(cohort) == len(rows)
            else summary([r for r in cohort if r["status"] == "trade"])
        )
        return {
            "review": {"stats": review, "cutoff": cutoff, "observations": len(cohort)},
            "curve": trajectory(trades),
            "observations": len(rows),
            "trades": len(trades),
            "stats": stats,
            "cash": BANKROLL + (stats["pnl"] or 0) - stats["open_cost"],
            "recent": rows[:24],
            "positions": trades[:30],
            "pending_errors": sum(bool(r["check_error"]) for r in trades if r["result"] is None),
            "first_start": rows[-1]["start"] if rows else None,
        }

    def export(self):
        stream = io.StringIO(newline="")
        rows = self.rows()
        if rows:
            writer = csv.writer(stream)
            writer.writerow(rows[0])
            for row in rows:
                writer.writerow(
                    "'" + v
                    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                    for v in row.values()
                )
        return stream.getvalue().encode("utf-8-sig")
