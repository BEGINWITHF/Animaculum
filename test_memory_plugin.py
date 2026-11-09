"""Tests for the standalone memory plugin (MCP over stdio)."""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from memory_plugin.server import MemoryStore, handle   # noqa: E402


def _store(tmp_path):
    return MemoryStore(str(tmp_path / "memory.sqlite3"))


def test_write_search_and_dedupe(tmp_path):
    store = _store(tmp_path)

    first = store.write("The user prefers short answers.",
                        kind="semantic", importance=0.8,
                        tags=["preference"])
    second = store.write("The user prefers short answers.",
                         kind="semantic", importance=0.9,
                         tags=["style"])
    hits = store.search("prefers answers")

    assert first["id"] == second["id"]
    assert second["updated"] is True
    assert hits
    assert hits[0]["content"] == "The user prefers short answers."
    assert hits[0]["importance"] == 0.9
    assert "style" in hits[0]["tags"]
    store.close()


def test_memories_survive_reopening(tmp_path):
    path = str(tmp_path / "memory.sqlite3")
    first = MemoryStore(path)
    first.write("The project is called Animaculum.", kind="semantic",
                importance=0.9)
    first.close()

    second = MemoryStore(path)
    hits = second.search("Animaculum")

    assert len(hits) == 1
    assert hits[0]["kind"] == "semantic"
    second.close()


def test_sleep_merges_duplicates_and_prunes_weak_old_rows(tmp_path):
    store = _store(tmp_path)
    now = time.time()
    # Bypass the write dedupe to create a duplicate on purpose.
    for importance, age in ((0.6, 0), (0.4, 0)):
        store.db.execute(
            "INSERT INTO memories (kind, content, tags, importance, salience,"
            " created_at, last_used, access_count) VALUES (?,?,?,?,?,?,?,0)",
            ("episodic", "duplicate", "", importance, 0.5,
             now - age, now - age))
    store.db.execute(
        "INSERT INTO memories (kind, content, tags, importance, salience,"
        " created_at, last_used, access_count) VALUES (?,?,?,?,?,?,?,0)",
        ("episodic", "old and weak", "", 0.02, 0.5,
         now - 30 * 86400, now - 30 * 86400))
    store.db.commit()

    report = store.sleep(now=now)

    assert report["merged"] >= 1
    assert report["pruned"] >= 1
    assert report["remaining"] == 1
    store.close()


def test_mcp_handshake_lists_tools_and_calls_one(tmp_path):
    store = _store(tmp_path)

    init = handle(store, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                          "params": {"protocolVersion": "2025-11-25"}})
    listed = handle(store, {"jsonrpc": "2.0", "id": 2,
                            "method": "tools/list"})
    called = handle(store, {
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "memory_write",
                   "arguments": {"content": "remember this"}}})

    assert init["result"]["serverInfo"]["name"] == "animaculum-memory"
    names = [tool["name"] for tool in listed["result"]["tools"]]
    assert "memory_write" in names
    assert "memory_search" in names
    assert called["result"]["isError"] is False
    payload = json.loads(called["result"]["content"][0]["text"])
    assert payload["id"] >= 1
    store.close()


def test_unknown_method_and_tool_are_errors(tmp_path):
    store = _store(tmp_path)

    unknown = handle(store, {"jsonrpc": "2.0", "id": 1,
                             "method": "nope"})
    bad_tool = handle(store, {
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "nope", "arguments": {}}})

    assert unknown["error"]["code"] == -32601
    assert bad_tool["result"]["isError"] is True
    store.close()


def test_memory_context_is_ready_to_paste(tmp_path):
    store = _store(tmp_path)
    store.write("The bot lives in a small room.", kind="semantic")

    response = handle(store, {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "memory_context",
                   "arguments": {"query": "room"}}})
    payload = json.loads(response["result"]["content"][0]["text"])

    assert "Relevant durable memories" in payload["context"]
    assert "small room" in payload["context"]
    store.close()
