import json
import sqlite3
import threading
import time
from collections import Counter, defaultdict


class TransitionStore:
    """
    Thread-safe SQLite store for persisted BPE tokenizers and n-gram transition tables.
    """

    def __init__(self, db_path="markov_models.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS models (
                    name TEXT PRIMARY KEY,
                    max_order INTEGER NOT NULL,
                    bpe_json TEXT NOT NULL,
                    unigrams_json TEXT NOT NULL,
                    starts_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS transitions (
                    model_name TEXT NOT NULL,
                    order_m INTEGER NOT NULL,
                    context TEXT NOT NULL,
                    next_token TEXT NOT NULL,
                    count INTEGER NOT NULL,
                    PRIMARY KEY (model_name, order_m, context, next_token)
                )
            """)
            self._conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_transitions_lookup
                ON transitions (model_name, order_m, context)
            """)

    def save_model(self, name, engine):
        bpe_json = json.dumps(engine.tokenizer.to_dict())
        unigrams_json = json.dumps(dict(engine.unigrams))
        starts_json = json.dumps([list(s) for s in engine.starts])

        rows = []
        for m, ctx_map in engine.transitions.items():
            for ctx_tuple, counter in ctx_map.items():
                ctx_key = "\x1f".join(ctx_tuple)
                for next_tok, count in counter.items():
                    rows.append((name, m, ctx_key, next_tok, count))

        with self._lock, self._conn:
            self._conn.execute("""
                INSERT OR REPLACE INTO models (name, max_order, bpe_json, unigrams_json, starts_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (name, engine.max_order, bpe_json, unigrams_json, starts_json, time.time()))

            self._conn.execute("DELETE FROM transitions WHERE model_name = ?", (name,))
            self._conn.executemany("""
                INSERT INTO transitions (model_name, order_m, context, next_token, count)
                VALUES (?, ?, ?, ?, ?)
            """, rows)

    def load_model(self, name):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM models WHERE name = ?", (name,)
            ).fetchone()
            if not row:
                return None

            trans_rows = self._conn.execute(
                "SELECT order_m, context, next_token, count FROM transitions WHERE model_name = ?",
                (name,)
            ).fetchall()

        max_order = row["max_order"]
        transitions = {m: defaultdict(Counter) for m in range(1, max_order + 1)}
        for r in trans_rows:
            ctx_tuple = tuple(r["context"].split("\x1f"))
            transitions[r["order_m"]][ctx_tuple][r["next_token"]] = r["count"]

        return {
            "name": row["name"],
            "max_order": max_order,
            "bpe": json.loads(row["bpe_json"]),
            "unigrams": Counter(json.loads(row["unigrams_json"])),
            "starts": [tuple(s) for s in json.loads(row["starts_json"])],
            "transitions": transitions,
            "updated_at": row["updated_at"],
        }

    def list_models(self):
        with self._lock:
            rows = self._conn.execute(
                "SELECT name, max_order, updated_at FROM models ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]
