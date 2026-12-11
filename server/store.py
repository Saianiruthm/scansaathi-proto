"""Mock systems of record: ticketing, inventory, incident register, audit log. One SQLite file.

Every write goes through here, so swapping in Firestore, Jira or ServiceNow means reimplementing this class only.
"""
import json
import sqlite3
import threading
import time
from pathlib import Path

SEED_STOCK = [
    ("iohexol 350, 100 mL vial", 7, 6, "vial"),
    ("power injector syringe", 12, 10, "piece"),
    ("IV cannula 20G", 40, 15, "piece"),
    ("IV cannula 18G", 25, 10, "piece"),
    ("saline flush 100 mL", 18, 8, "bag"),
]


class Store:
    def __init__(self, path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._listeners = []
        self._init()

    # ------------------------------------------------------------------ schema
    def _init(self):
        with self._lock, self._db:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS tickets(id TEXT PRIMARY KEY, kind TEXT, title TEXT, queue TEXT, status TEXT,
                    payload TEXT, history TEXT, session_id TEXT, draft_id TEXT UNIQUE, created REAL, updated REAL);
                CREATE TABLE IF NOT EXISTS stock(item TEXT PRIMARY KEY, qty INTEGER, min_qty INTEGER, unit TEXT);
                CREATE TABLE IF NOT EXISTS incidents(id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, details TEXT,
                    payload TEXT, session_id TEXT, draft_id TEXT UNIQUE, created REAL);
                CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, session_id TEXT, event TEXT, data TEXT);
                CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value INTEGER);
                """
            )
            if not self._db.execute("SELECT 1 FROM stock LIMIT 1").fetchone():
                self._db.executemany("INSERT INTO stock VALUES(?,?,?,?)", SEED_STOCK)
            self._db.execute("INSERT OR IGNORE INTO counters VALUES('ticket', 2290)")

    def reset(self):
        with self._lock, self._db:
            for t in ("tickets", "stock", "incidents", "audit", "counters"):
                self._db.execute(f"DELETE FROM {t}")
        self._init()
        self._notify()

    # --------------------------------------------------------------- listeners
    def subscribe(self, fn):
        self._listeners.append(fn)

    def unsubscribe(self, fn):
        if fn in self._listeners:
            self._listeners.remove(fn)

    def _notify(self):
        for fn in list(self._listeners):
            try:
                fn()
            except Exception:
                pass

    # ----------------------------------------------------------------- tickets
    def _next_ticket_id(self) -> str:
        self._db.execute("UPDATE counters SET value = value + 1 WHERE name='ticket'")
        return f"RAD-{self._db.execute('SELECT value FROM counters WHERE name=?', ('ticket',)).fetchone()[0]}"

    def create_ticket(self, kind, title, queue, payload, session_id, draft_id=None, status="Open") -> dict:
        """Idempotent on draft_id: committing the same draft twice returns the first ticket."""
        with self._lock, self._db:
            if draft_id:
                row = self._db.execute("SELECT * FROM tickets WHERE draft_id=?", (draft_id,)).fetchone()
                if row:
                    return self._ticket(row) | {"duplicate": True}
            tid, now = self._next_ticket_id(), time.time()
            hist = [{"ts": now, "status": status, "note": f"Created by ScanSaathi, sent to {queue}"}]
            self._db.execute("INSERT INTO tickets VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                             (tid, kind, title, queue, status, json.dumps(payload), json.dumps(hist), session_id, draft_id, now, now))
            row = self._db.execute("SELECT * FROM tickets WHERE id=?", (tid,)).fetchone()
        self._notify()
        return self._ticket(row)

    def update_ticket(self, ticket_id, status, note) -> dict | None:
        with self._lock, self._db:
            row = self._db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
            if not row:
                return None
            hist = json.loads(row["history"]) + [{"ts": time.time(), "status": status, "note": note}]
            self._db.execute("UPDATE tickets SET status=?, history=?, updated=? WHERE id=?",
                             (status, json.dumps(hist), time.time(), ticket_id))
            row = self._db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        self._notify()
        return self._ticket(row)

    @staticmethod
    def _ticket(row) -> dict:
        d = dict(row)
        d["payload"] = json.loads(d["payload"])
        d["history"] = json.loads(d["history"])
        return d

    # ------------------------------------------------------------------- stock
    def find_stock(self, query: str) -> list[dict]:
        words = [w for w in (query or "").lower().replace(",", " ").split() if len(w) > 1]
        with self._lock:
            rows = [dict(r) for r in self._db.execute("SELECT * FROM stock ORDER BY item")]
        if not words:
            return rows
        scored = [(sum(1 for w in words if w in r["item"].lower()), r) for r in rows]
        best = max((s for s, _ in scored), default=0)
        return [r for s, r in scored if s == best and s > 0]

    def adjust_stock(self, item: str, delta: int) -> dict:
        with self._lock, self._db:
            row = self._db.execute("SELECT * FROM stock WHERE item=?", (item,)).fetchone()
            if not row:
                raise KeyError(item)
            qty = row["qty"] + delta
            if qty < 0:
                raise ValueError(f"only {row['qty']} {row['unit']}(s) of {item} on hand")
            self._db.execute("UPDATE stock SET qty=? WHERE item=?", (qty, item))
        self._notify()
        return {"item": item, "qty": qty, "min_qty": row["min_qty"], "unit": row["unit"], "below_minimum": qty < row["min_qty"]}

    # --------------------------------------------------------------- incidents
    def add_incident(self, kind, details, payload, session_id, draft_id=None) -> dict:
        with self._lock, self._db:
            if draft_id:
                row = self._db.execute("SELECT * FROM incidents WHERE draft_id=?", (draft_id,)).fetchone()
                if row:
                    return dict(row) | {"duplicate": True}
            cur = self._db.execute("INSERT INTO incidents(kind, details, payload, session_id, draft_id, created) VALUES(?,?,?,?,?,?)",
                                   (kind, details, json.dumps(payload), session_id, draft_id, time.time()))
            row = self._db.execute("SELECT * FROM incidents WHERE id=?", (cur.lastrowid,)).fetchone()
        self._notify()
        return dict(row)

    # ------------------------------------------------------------------- audit
    def audit(self, session_id, event, data=None):
        with self._lock, self._db:
            self._db.execute("INSERT INTO audit(ts, session_id, event, data) VALUES(?,?,?,?)",
                             (time.time(), session_id, event, json.dumps(data or {}, default=str)))

    def audit_rows(self, session_id=None, limit=200) -> list[dict]:
        q = "SELECT * FROM audit" + (" WHERE session_id=?" if session_id else "") + " ORDER BY id DESC LIMIT ?"
        with self._lock:
            rows = self._db.execute(q, ((session_id, limit) if session_id else (limit,))).fetchall()
        return [dict(r) | {"data": json.loads(r["data"])} for r in rows]

    # ------------------------------------------------------------------- board
    def board(self) -> dict:
        with self._lock:
            tickets = [self._ticket(r) for r in self._db.execute("SELECT * FROM tickets ORDER BY created DESC LIMIT 12")]
            stock = [dict(r) for r in self._db.execute("SELECT * FROM stock ORDER BY item")]
            incidents = [dict(r) for r in self._db.execute("SELECT id, kind, details, created FROM incidents ORDER BY id DESC LIMIT 6")]
        return {"tickets": tickets, "stock": stock, "incidents": incidents}
