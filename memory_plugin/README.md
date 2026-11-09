# Animaculum Memory Plugin

A standalone **text memory** MCP server for an LLM harness.

This is the fast product line, separate from Animaculum's sensorimotor
memory.  It keeps the principles that make a memory useful to an agent:

- salience / importance at write time;
- recency and access in retrieval;
- sleep: merge duplicates, decay by age, prune old and weak rows;
- explicit forgetting;
- no hidden text in a vector store you cannot inspect.

It is SQLite, standard library only, and speaks MCP over stdio.

## Tools

| Tool | Purpose |
| --- | --- |
| `memory_write` | store one durable memory |
| `memory_search` | rank memories by relevance, importance, recency, access |
| `memory_recent` | newest memories |
| `memory_context` | a ready-to-paste prompt block |
| `memory_forget` | delete one id |
| `memory_sleep` | consolidate, decay, prune |
| `memory_status` | counts, kinds, database path |

## OpenCode / DeepSeek harness

The repository's `opencode.jsonc` already registers it:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "animaculum-memory": {
        "type": "local",
        "command": ["python", "memory_plugin/server.py"],
        "cwd": ".",
        "environment": {
          "ANIMACULUM_MEMORY_DB": "data/memory_plugin/memory.sqlite3"
        },
        "codemode": false
      }
    }
  }
}
```

If the tools do not appear in an existing session, run `/reload` or open a
new session.  The server's instructions tell the model to search before
questions about prior work and to write durable decisions.

## Five-minute demo

1. In a session: “记住：这个项目叫 Animaculum，记忆插件用 SQLite。”
   The model should call `memory_write`.
2. Ask: “我们之前说这个项目叫什么？”
   The model should call `memory_search` and answer from the memory.
3. Restart the harness, open a new session, ask the same question.
   The answer should still be there, because the database is on disk.
4. Call `memory_status` to show counts and the database path.
5. Call `memory_sleep` to show merge/decay/prune counts.

## Run it directly (debug)

MCP is stdio; a terminal run waits for JSON-RPC lines:

```sh
python memory_plugin/server.py --db data/memory_plugin/memory.sqlite3
```

Then paste one JSON-RPC request per line:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
```

## Retrieval score

```
0.55 * importance
+ 0.20 * exp(-age_days / 7)
+ 0.15 * min(access_count / 10, 1)
+ 0.10 * keyword_hit_ratio
```

No embeddings in v0.1.  A vector backend can replace `MemoryStore.search`
without changing the MCP surface.

## What this is not

- It is not Animaculum's perceptual memory.  That pipeline stores
  descriptors and episodes, not text.
- It does not auto-capture every turn yet.  The model must call
  `memory_write`; a harness hook can add automatic capture later.
- It does not summarize.  `memory_sleep` merges exact duplicates and decays;
  semantic summarization is a later layer.
- It does not store secrets.  The server instruction says so; the caller
  must still follow it.
