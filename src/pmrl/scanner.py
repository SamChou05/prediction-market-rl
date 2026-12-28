"""Local paper-only scanner. One timed decision per market, no catch-up entries."""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from pmrl.desk_outcome import check_outcome
from pmrl.scan_engine import (
    BANKROLL,
    BUFFER,
    DELAY,
    FIRST,
    LAST,
    MAX_OPEN,
    MAX_SPREAD,
    MIN_EDGE,
    SHARES,
    SYMBOLS,
    VERSION,
    now_ms,
    observe,
)
from pmrl.scan_ledger import Ledger


def scanner_path(journal: Path) -> Path:
    return journal.with_name(journal.stem + ".scanner.sqlite3")


class Scanner:
    def __init__(self, client: httpx.Client, path: Path):
        self.client = client
        self.ledger = Ledger(path)
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.error = ""
        self.last_ms = None
        self._cached = None
        self._cache_lock = threading.Lock()

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="pmrl-paper", daemon=True)
            self.thread.start()

    def toggle(self, active):
        if type(active) is not bool:
            raise ValueError("Expected a scanner switch")
        self.ledger.enable(active)
        self.wake.set()

    def close(self):
        self.stop.set()
        self.wake.set()
        if self.thread:
            self.thread.join()

    def _run(self):
        while not self.stop.is_set():
            self.wake.clear()
            delay = 30
            try:
                if self.ledger.enabled():
                    self.tick()
                    delay = max(1, min(delay, self.next_scan() - now_ms() / 1000))
                self.error = ""
            except Exception as exc:
                # Keep the service available after transient database or upstream failures.
                self.error = f"Scanner cycle failed ({type(exc).__name__}). Retrying in 30 seconds."
            self.wake.wait(delay)

    def next_scan(self):
        now = now_ms() // 1000
        start = now // 300 * 300
        if now - start >= LAST or self.ledger.seen(start).issuperset(SYMBOLS):
            start += 300
        return start + FIRST

    def tick(self, *, once=False):
        if not self.lock.acquire(blocking=False):
            return
        try:
            if self.stop.is_set() or not (once or self.ledger.enabled()):
                return
            now = now_ms() // 1000
            start = now // 300 * 300
            if FIRST <= now - start < LAST:
                seen = self.ledger.seen(start)
                remaining = [s for s in SYMBOLS if s not in seen]
                if remaining:
                    with ThreadPoolExecutor(max_workers=len(SYMBOLS)) as pool:
                        futures = [
                            pool.submit(observe, self.client, symbol, start) for symbol in remaining
                        ]
                        for future in futures:
                            data = future.result()
                            if self.stop.is_set() or not (once or self.ledger.enabled()):
                                return
                            self.ledger.record(data)
                            with self._cache_lock:
                                self._cached = None
            for row in self.ledger.pending():
                if self.stop.is_set() or not (once or self.ledger.enabled()):
                    return
                error = None
                try:
                    result = check_outcome(self.client, row["market"], row["signal"]["index"])
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    result = None
                    error = "Resolution unavailable or inconsistent"
                if self.stop.is_set() or not (once or self.ledger.enabled()):
                    return
                self.ledger.settle(row["symbol"], row["start"], result, error)
                with self._cache_lock:
                    self._cached = None
            self.last_ms = now_ms()
        finally:
            self.lock.release()

    def status(self):
        with self._cache_lock:
            if self._cached is None:
                self._cached = self.ledger.report()
            report = self._cached
        return {
            **report,
            "enabled": self.ledger.enabled(),
            "busy": self.lock.locked(),
            "next_ms": self.next_scan() * 1000,
            "last_ms": self.last_ms,
            "error": self.error,
            "settings": {
                "version": VERSION,
                "symbols": SYMBOLS,
                "shares": SHARES,
                "buffer": BUFFER,
                "threshold": MIN_EDGE,
                "max_spread": MAX_SPREAD,
                "delay": DELAY,
                "bankroll": BANKROLL,
                "max_open": MAX_OPEN,
                "first": FIRST,
                "last": LAST,
            },
        }
