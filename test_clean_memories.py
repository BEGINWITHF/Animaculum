"""
tests for clean_memories.py - the tool that deletes everything.

The point of these tests is that the *preview* and the *backup* really are
what they say: a dry run must not touch the disk, and a backup must leave a
readable copy of what was deleted.  The tool is destructive on purpose, so
the only defensible thing to test is that it is not destructive by accident.
"""

import os

import clean_memories


def make_data(root):
    path = root / "data" / "memory"
    path.mkdir(parents=True)
    (path / "pipeline_state.json").write_text('{"ok": true}', encoding="utf-8")
    (root / "data" / "senses").mkdir()
    (root / "data" / "senses" / "sensory_state.json").write_text(
        "{}", encoding="utf-8")


def test_a_dry_run_changes_nothing(tmp_path, monkeypatch):
    make_data(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert clean_memories.clean_all(dry_run=True) == 0
    assert (tmp_path / "data" / "memory" / "pipeline_state.json").exists()
    assert (tmp_path / "data" / "senses" / "sensory_state.json").exists()


def test_a_backup_survives_the_wipe(tmp_path, monkeypatch):
    make_data(tmp_path)
    monkeypatch.chdir(tmp_path)

    removed = clean_memories.clean_all(backup=True)
    assert removed == 2
    assert not (tmp_path / "data").exists()

    backups = sorted(tmp_path.glob("data-backup-*"))
    assert len(backups) == 1
    kept = backups[0] / "memory" / "pipeline_state.json"
    assert kept.read_text(encoding="utf-8") == '{"ok": true}'


def test_nothing_to_clean_is_not_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert clean_memories.clean_all() == 0
