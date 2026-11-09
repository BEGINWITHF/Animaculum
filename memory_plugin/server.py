"""
A small, dependency-free memory plugin for an LLM harness.

This is the fast product line, not Animaculum's perceptual memory.  The
existing `MemoryPipeline` stores descriptors and episodes with no text; an
LLM harness needs text it can retrieve.  This server keeps the *principles*
that matter (salience, recency, access, decay, sleep, forgetting) and stores
short text memories in SQLite.

It speaks MCP over stdio, so OpenCode (or any MCP client) can load it as a
local server.  Tools:

    memory_write    store one memory
    memory_search   rank memories by relevance + importance + recency
    memory_recent   newest memories
    memory_context  a ready-to-paste block for a prompt
    memory_forget   delete one id
    memory_sleep    merge duplicates, decay, prune
    memory_status   counts and health

No embeddings, no network, no API key: the first version is deliberately
inspectable.  A vector backend can be added behind `MemoryStore.search`
without changing the MCP surface.
"""

import argparse
import json
import math
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone

DEFAULT_DB = os.path.join("data", "memory_plugin", "memory.sqlite3")
MAX_CONTENT = 8000

TOOLS = [
    {
        "name": "memory_write",
        "description": (
            "Store one durable memory. Use for facts, decisions, user "
            "preferences, and episode summaries that should survive this "
            "conversation. Keep each memory short and self-contained."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string",
                            "description": "The memory, one or two sentences."},
                "kind": {"type": "string",
                         "enum": ["episodic", "semantic", "procedural"],
                         "default": "episodic"},
                "importance": {"type": "number", "minimum": 0, "maximum": 1,
                               "default": 0.5},
                "tags": {"type": "array", "items": {"type": "string"}},
                "salience": {"type": "number", "minimum": 0, "maximum": 1,
                             "default": 0.5},
            },
            "required": ["content"],
        },
    },
    {
        "name": "memory_search",
        "description": (
            "Search durable memories. Returns the best matches with id, "
            "content, kind, tags, and scores. Call this before answering "
            "questions about the user, prior decisions, or earlier work."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20,
                          "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_recent",
        "description": "Return the newest durable memories.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 50,
                          "default": 10},
            },
        },
    },
    {
        "name": "memory_context",
        "description": (
            "Return a compact text block of relevant memories that can be "
            "inserted into a system or user prompt."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20,
                          "default": 6},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_forget",
        "description": "Delete one memory by id.",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
        },
    },
    {
        "name": "memory_sleep",
        "description": (
            "Run one consolidation pass: merge exact duplicates, decay "
            "importance with age, and prune memories that are both old and "
            "unimportant."),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "memory_status",
        "description": "Counts, kinds, database path, and memory health.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _clamp(value, low=0.0, high=1.0, default=0.5):
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def _now():
    return time.time()


def _iso(stamp):
    return datetime.fromtimestamp(float(stamp), tz=timezone.utc).isoformat(
        timespec="seconds")


class MemoryStore:
    """SQLite-backed text memory with the project's decay/forget rules."""

    def __init__(self, path=DEFAULT_DB):
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS memories ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "kind TEXT NOT NULL DEFAULT 'episodic',"
            "content TEXT NOT NULL,"
            "tags TEXT NOT NULL DEFAULT '',"
            "importance REAL NOT NULL DEFAULT 0.5,"
            "salience REAL NOT NULL DEFAULT 0.5,"
            "created_at REAL NOT NULL,"
            "last_used REAL NOT NULL,"
            "access_count INTEGER NOT NULL DEFAULT 0)")
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS memories_created "
            "ON memories(created_at)")
        self.db.commit()

    @staticmethod
    def _tags(tags):
        if isinstance(tags, str):
            tags = [part.strip() for part in tags.split(",") if part.strip()]
        if not isinstance(tags, (list, tuple)):
            return ""
        return ",".join(str(tag).strip() for tag in tags
                        if str(tag).strip())[:400]

    def write(self, content, kind="episodic", importance=0.5,
              tags=None, salience=0.5):
        text = str(content or "").strip()
        if not text:
            raise ValueError("content is empty")
        text = text[:MAX_CONTENT]
        kind = str(kind or "episodic").strip().lower()
        if kind not in ("episodic", "semantic", "procedural"):
            kind = "episodic"
        tag_text = self._tags(tags)
        importance = _clamp(importance)
        salience = _clamp(salience)
        now = _now()
        row = self.db.execute(
            "SELECT id, importance, access_count FROM memories "
            "WHERE content = ? ORDER BY id LIMIT 1", (text,)).fetchone()
        if row is not None:
            self.db.execute(
                "UPDATE memories SET importance = ?, salience = ?, "
                "last_used = ?, access_count = ?, tags = ? WHERE id = ?",
                (max(float(row["importance"]), importance),
                 salience, now, int(row["access_count"]) + 1,
                 tag_text or "", int(row["id"])))
            self.db.commit()
            return {"id": int(row["id"]), "updated": True}
        cursor = self.db.execute(
            "INSERT INTO memories "
            "(kind, content, tags, importance, salience, created_at, "
            " last_used, access_count) VALUES (?,?,?,?,?,?,?,0)",
            (kind, text, tag_text, importance, salience, now, now))
        self.db.commit()
        return {"id": int(cursor.lastrowid), "updated": False}

    def _row(self, row):
        return {
            "id": int(row["id"]),
            "kind": row["kind"],
            "content": row["content"],
            "tags": [tag for tag in str(row["tags"]).split(",") if tag],
            "importance": round(float(row["importance"]), 3),
            "salience": round(float(row["salience"]), 3),
            "created_at": _iso(row["created_at"]),
            "last_used": _iso(row["last_used"]),
            "access_count": int(row["access_count"]),
        }

    def search(self, query, limit=5, now=None):
        query = str(query or "").strip()
        limit = max(1, min(20, int(limit or 5)))
        now = _now() if now is None else float(now)
        terms = [term for term in query.replace(",", " ").split() if term][:8]
        if terms:
            clauses = []
            values = []
            for term in terms:
                clauses.append("(content LIKE ? OR tags LIKE ?)")
                values.extend(["%" + term + "%", "%" + term + "%"])
            rows = self.db.execute(
                "SELECT * FROM memories WHERE " + " OR ".join(clauses) +
                " ORDER BY created_at DESC LIMIT 400", values).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM memories ORDER BY created_at DESC LIMIT 200"
            ).fetchall()
        scored = []
        for row in rows:
            hits = sum(1 for term in terms
                       if term.lower() in (row["content"] + " " +
                                          row["tags"]).lower())
            content_hits = (hits / float(len(terms))) if terms else 0.0
            age_days = max(0.0, (now - float(row["created_at"])) / 86400.0)
            recency = math.exp(-age_days / 7.0)
            access = min(1.0, int(row["access_count"]) / 10.0)
            score = (0.55 * float(row["importance"])
                     + 0.20 * recency
                     + 0.15 * access
                     + 0.10 * content_hits)
            scored.append((score, row))
        scored.sort(key=lambda pair: (pair[0], pair[1]["created_at"]),
                    reverse=True)
        chosen = scored[:limit]
        ids = [int(row["id"]) for _score, row in chosen]
        if ids:
            marks = ",".join("?" for _ in ids)
            self.db.execute(
                "UPDATE memories SET last_used = ?, "
                "access_count = access_count + 1 WHERE id IN (" + marks + ")",
                [now] + ids)
            self.db.commit()
        return [dict(self._row(row), score=round(float(score), 4))
                for score, row in chosen]

    def recent(self, limit=10):
        limit = max(1, min(50, int(limit or 10)))
        rows = self.db.execute(
            "SELECT * FROM memories ORDER BY created_at DESC LIMIT ?",
            (limit,)).fetchall()
        return [self._row(row) for row in rows]

    def forget(self, ident):
        cursor = self.db.execute("DELETE FROM memories WHERE id = ?",
                                 (int(ident),))
        self.db.commit()
        return {"deleted": bool(cursor.rowcount), "id": int(ident)}

    def sleep(self, now=None):
        """Merge exact duplicates, decay by age, prune old and weak."""
        now = _now() if now is None else float(now)
        merged = 0
        groups = self.db.execute(
            "SELECT content, COUNT(*) AS n, MIN(id) AS keep_id, "
            "MAX(importance) AS importance, SUM(access_count) AS accesses, "
            "MIN(created_at) AS created, MAX(last_used) AS used "
            "FROM memories GROUP BY content HAVING n > 1").fetchall()
        for group in groups:
            self.db.execute(
                "UPDATE memories SET importance = ?, access_count = ?, "
                "created_at = ?, last_used = ? WHERE id = ?",
                (float(group["importance"]), int(group["accesses"]),
                 float(group["created"]), float(group["used"]),
                 int(group["keep_id"])))
            self.db.execute(
                "DELETE FROM memories WHERE content = ? AND id != ?",
                (group["content"], int(group["keep_id"])))
            merged += int(group["n"]) - 1
        rows = self.db.execute(
            "SELECT id, importance, created_at FROM memories").fetchall()
        decayed = pruned = 0
        for row in rows:
            age_days = max(0.0, (now - float(row["created_at"])) / 86400.0)
            importance = float(row["importance"]) * math.pow(0.995, age_days)
            if age_days > 7.0 and importance < 0.05:
                self.db.execute("DELETE FROM memories WHERE id = ?",
                                (int(row["id"]),))
                pruned += 1
            elif abs(importance - float(row["importance"])) > 1e-9:
                self.db.execute(
                    "UPDATE memories SET importance = ? WHERE id = ?",
                    (importance, int(row["id"])))
                decayed += 1
        self.db.commit()
        return {"merged": merged, "decayed": decayed, "pruned": pruned,
                "remaining": self.status()["count"]}

    def status(self):
        rows = self.db.execute(
            "SELECT COUNT(*) AS n, AVG(importance) AS avg, "
            "MIN(created_at) AS oldest, MAX(created_at) AS newest "
            "FROM memories").fetchone()
        kinds = {row["kind"]: int(row["n"]) for row in self.db.execute(
            "SELECT kind, COUNT(*) AS n FROM memories GROUP BY kind")}
        return {
            "count": int(rows["n"] or 0),
            "average_importance": round(float(rows["avg"] or 0.0), 3),
            "kinds": kinds,
            "oldest": _iso(rows["oldest"]) if rows["oldest"] else None,
            "newest": _iso(rows["newest"]) if rows["newest"] else None,
            "path": self.path,
        }

    def close(self):
        self.db.close()


def _text_result(payload, is_error=False):
    return {"content": [{"type": "text",
                         "text": json.dumps(payload, ensure_ascii=False,
                                            indent=2)}],
            "isError": bool(is_error)}


def call_tool(store, name, arguments):
    arguments = arguments or {}
    if name == "memory_write":
        return _text_result(store.write(
            arguments.get("content"),
            kind=arguments.get("kind", "episodic"),
            importance=arguments.get("importance", 0.5),
            tags=arguments.get("tags"),
            salience=arguments.get("salience", 0.5)))
    if name == "memory_search":
        return _text_result(store.search(
            arguments.get("query", ""),
            limit=arguments.get("limit", 5)))
    if name == "memory_recent":
        return _text_result(store.recent(arguments.get("limit", 10)))
    if name == "memory_context":
        hits = store.search(arguments.get("query", ""),
                            limit=arguments.get("limit", 6))
        if not hits:
            return _text_result({"context": "", "memories": []})
        lines = ["Relevant durable memories:"]
        for hit in hits:
            lines.append("- [%s] %s" % (hit["id"], hit["content"]))
        return _text_result({"context": "\n".join(lines), "memories": hits})
    if name == "memory_forget":
        return _text_result(store.forget(arguments.get("id")))
    if name == "memory_sleep":
        return _text_result(store.sleep())
    if name == "memory_status":
        return _text_result(store.status())
    return _text_result({"error": "unknown tool: %s" % name}, is_error=True)


def handle(store, request):
    """One JSON-RPC request -> response dict, or None for a notification."""
    method = request.get("method")
    ident = request.get("id")
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        params = request.get("params") or {}
        return {"jsonrpc": "2.0", "id": ident, "result": {
            "protocolVersion": params.get("protocolVersion", "2025-11-25"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "animaculum-memory", "version": "0.1.0"},
            "instructions": (
                "Use memory_search before questions about prior work, the "
                "user, or decisions. Use memory_write for durable facts and "
                "decisions. Do not store secrets."),
        }}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": ident, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": ident, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = request.get("params") or {}
        name = params.get("name")
        try:
            result = call_tool(store, name, params.get("arguments"))
        except Exception as exc:          # noqa: BLE001 - a tool must not kill the server
            result = _text_result({"error": "%s: %s"
                                   % (type(exc).__name__, exc)}, is_error=True)
        return {"jsonrpc": "2.0", "id": ident, "result": result}
    if method in ("shutdown", "exit"):
        return {"jsonrpc": "2.0", "id": ident, "result": {}}
    return {"jsonrpc": "2.0", "id": ident,
            "error": {"code": -32601, "message": "unknown method: %s" % method}}


def serve(store, stdin=None, stdout=None):
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            continue
        response = handle(store, request)
        if response is None:
            continue
        stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        stdout.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=os.environ.get("ANIMACULUM_MEMORY_DB",
                                                       DEFAULT_DB))
    args = parser.parse_args()
    store = MemoryStore(args.db)
    try:
        serve(store)
    finally:
        store.close()


if __name__ == "__main__":
    main()
