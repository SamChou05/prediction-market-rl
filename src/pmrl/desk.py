"""Loopback-only pre-trade research and paper forecasting with public books."""

import json
import math
import secrets
import sqlite3
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx

from pmrl.desk_cost import quote, size_ladder
from pmrl.desk_feed import discover_markets, fetch_book
from pmrl.desk_journal import Journal
from pmrl.desk_mark import mark_open
from pmrl.desk_outcome import check_outcome
from pmrl.scanner import Scanner, scanner_path

MAX_AGE_MS = 60_000
TICKET_MS = 30_000


def _now():
    return time.time_ns() // 1_000_000


class Desk:
    """Only quotes created by this process can become paper entries."""

    def __init__(self, client: httpx.Client, path: Path):
        self.client = client
        self.journal = Journal(path)
        self.scanner = Scanner(client, scanner_path(path))
        self.markets = {}
        self.tickets = {}
        self.lock = threading.Lock()
        self.check_lock = threading.Lock()

    def search(self, query: str):
        if not isinstance(query, str) or len(query) > 500:
            raise ValueError("Use a shorter search or a market ID.")
        markets = discover_markets(self.client, limit=15, query=query.strip())
        with self.lock:
            for market in markets:
                self.markets[market["id"]] = (_now(), market)
            while len(self.markets) > 500:
                del self.markets[next(iter(self.markets))]
        return markets

    def snapshot(self, market_id: str, index: int):
        if type(index) is not int or index not in (0, 1):
            raise ValueError("Select one of the two outcomes.")
        with self.lock:
            seen, market = self.markets.get(market_id, (0, None))
        if market is None:
            raise ValueError("Search for the market again.")
        if _now() - seen > 60_000:
            [updated] = self.search(market_id)
            if any(updated[k] != market[k] for k in ("id", "condition_id", "tokens", "outcomes")):
                raise ValueError("Contract details changed. Search again.")
            market = updated
        book = fetch_book(self.client, market, index)
        if book["token_id"] != market["tokens"][index]:
            raise ValueError("The outcome token differs from the book.")
        book["min_size"] = max(market["min_size"], book["min_size"])
        ticket = secrets.token_urlsafe(18)
        record = {"book": book, "market": market, "index": index}
        with self.lock:
            self.tickets[ticket] = record
            while len(self.tickets) > 100:
                del self.tickets[next(iter(self.tickets))]
        return {**record, "ticket": ticket, "ladder": size_ladder(book, market["fee_rate"])}

    def price(self, data: dict, *, save=False):
        ticket = data.get("ticket")
        if not isinstance(ticket, str):
            raise ValueError("Load a book first.")
        with self.lock:
            record = self.tickets.get(ticket)
        if record is None:
            raise ValueError("Refresh the book before continuing.")
        book = record["book"]
        probability = data.get("probability")
        if probability is not None and (
            type(probability) not in (int, float)
            or not 0 <= probability <= 1
            or not math.isfinite(probability)
        ):
            raise ValueError("Enter a probability from 0 to 100%.")
        shares = data.get("shares")
        if type(shares) is not int or not 1 <= shares <= 1_000_000:
            raise ValueError("Enter 1 to 1,000,000 whole shares.")
        result = quote(book, shares, record["market"]["fee_rate"], probability)
        now = _now()
        age = now - book["source_ms"]
        valid_until = min(book["received_ms"] + TICKET_MS, book["source_ms"] + MAX_AGE_MS)
        reason = ""
        if book["source_ms"] > book["received_ms"] + 1000 or now < book["received_ms"]:
            reason = "Clock mismatch. Refresh to check the source time."
        elif now >= valid_until:
            reason = "This snapshot is too old to log. Refresh the book."
        elif not book["asks"] or not book["bids"]:
            reason = "A two-sided book is required for a benchmark."
        elif result["fee_rate"] is None:
            reason = "Fee schedule unavailable. All-in estimates are disabled."
        elif shares < book["min_size"]:
            reason = f"Minimum size is {book['min_size']:g} shares."
        elif result["buy"]["cash"] is None:
            reason = "Insufficient asks for this size."
        elif probability is None:
            reason = "Enter your own probability to log a forecast."
        if save:
            if reason:
                raise ValueError(reason)
            note = data.get("note", "")
            if not isinstance(note, str) or len(note) > 500:
                raise ValueError("Use a note up to 500 characters.")
            self.journal.add({**record, "quote": result, "saved_ms": now, "note": note.strip()})
            return self.journal.report()
        return {
            **result,
            "reason": reason,
            "remaining_ms": max(0, valid_until - now),
            "age_ms": age,
        }

    def resolve(self):
        if not self.check_lock.acquire(blocking=False):
            raise ValueError("An outcome check is already in progress.")
        try:
            resolved = 0
            errors = []
            pending = self.journal.pending()
            for entry in pending:
                market = entry["market"]
                try:
                    payout = check_outcome(self.client, market, entry["index"])
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    errors.append(market["id"])
                    payout = None
                self.journal.check(market["condition_id"], payout, _now())
                resolved += int(payout is not None)
            return {
                "report": self.journal.report(),
                "checked": len(pending),
                "confirmed": resolved,
                "errors": errors,
            }
        finally:
            self.check_lock.release()


def handler(desk: Desk):
    class LocalHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Avoid writing user search terms to the terminal.

        def _send(self, status, body, kind="application/json", filename="paper-forecasts.csv"):
            if kind == "application/json":
                body = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            if kind == "text/csv":
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def _dispatch(self):
            host = f"127.0.0.1:{self.server.server_port}"
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin", "http://" + host) != "http://" + host
            ):
                return self._send(403, {"error": "Use the local desk address."})
            url = urlsplit(self.path)
            if self.command == "GET" and url.path == "/":
                return self._send(
                    200, files("pmrl").joinpath("desk.html").read_bytes(), "text/html"
                )
            if self.command == "GET" and url.path == "/scanner":
                return self._send(
                    200, files("pmrl").joinpath("scanner.html").read_bytes(), "text/html"
                )
            if self.command == "GET" and url.path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
                return self._send(403, {"error": "Open the local desk directly."})
            if self.command == "GET":
                query = parse_qs(url.query, max_num_fields=4)
                if url.path == "/api/scanner":
                    return self._send(200, desk.scanner.status())
                if url.path == "/scanner.csv":
                    return self._send(
                        200, desk.scanner.ledger.export(), "text/csv", "paper-scanner.csv"
                    )
                if url.path == "/api/markets":
                    return self._send(200, desk.search(query.get("q", [""])[0]))
                if url.path == "/api/book":
                    return self._send(
                        200,
                        desk.snapshot(query.get("id", [""])[0], int(query.get("index", ["0"])[0])),
                    )
                if url.path == "/api/journal":
                    return self._send(200, desk.journal.report())
                if url.path == "/forecasts.csv":
                    return self._send(200, desk.journal.export(), "text/csv")
            elif self.command == "POST":
                if (
                    self.headers.get("Content-Type") != "application/json"
                    or self.headers.get("X-PMRL") != "desk"
                ):
                    return self._send(403, {"error": "Only the local desk can submit forecasts."})
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 5000:
                    raise ValueError("Unexpected request length.")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object.")
                if url.path == "/api/scanner":
                    desk.scanner.toggle(data.get("enabled"))
                    return self._send(200, desk.scanner.status())
                if url.path in ("/api/quote", "/api/save"):
                    return self._send(200, desk.price(data, save=url.path == "/api/save"))
                if url.path == "/api/mark":
                    entry = desk.journal.open_entry(data.get("market_id"))
                    return self._send(200, mark_open(desk.client, entry))
                if url.path == "/api/resolve":
                    return self._send(200, desk.resolve())
            return self._send(404, {"error": "Unknown route."})

        def do_GET(self):
            try:
                self._dispatch()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except ValueError as exc:
                self._send(400, {"error": str(exc)[:240]})
            except sqlite3.Error:
                self._send(
                    500,
                    {
                        "error": "Cannot access the local forecast file. Check the journal before retrying."
                    },
                )
            except httpx.HTTPError:
                self._send(
                    502, {"error": "Public data unavailable. Try again or choose another market."}
                )
            except (KeyError, TypeError, OverflowError):
                self._send(502, {"error": "The market returned incomplete data."})

        do_POST = do_GET

    return LocalHandler


def serve(path: Path, port: int, launch: bool, *, scan: bool = False):
    if not 0 <= port <= 65535:
        raise ValueError("Choose a port from 0 to 65535.")
    with httpx.Client(timeout=6, follow_redirects=False, trust_env=False) as client:
        desk = Desk(client, path)
        with ThreadingHTTPServer(("127.0.0.1", port), handler(desk)) as server:
            address = f"http://127.0.0.1:{server.server_port}/"
            if scan:
                desk.scanner.toggle(True)
                address += "scanner"
            desk.scanner.start()
            print(f"Paper desk at {address} · Ctrl+C to stop", flush=True)
            if launch:
                webbrowser.open(address)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                desk.scanner.close()
