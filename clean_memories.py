"""
Clean all memories - with a look first, a confirmation, and a backup.

The old version asked "yes/no" and then removed data/ (and a list of stale
paths that no longer exist).  That is not enough for a bot that may be
running: the process holds the same state in memory and writes it back on its
next save, so a wipe under a live process is undone ten minutes later.

    python clean_memories.py             show what would go, then ask
    python clean_memories.py --dry-run   show what would go, change nothing
    python clean_memories.py --backup    copy data/ to data-backup-<stamp>
    python clean_memories.py --yes       no prompt (scripts only)

Nothing outside data/ is touched: configs, logs and the code stay.
"""

import argparse
import os
import shutil
from datetime import datetime

DATA = "data"


def files_under(root=DATA):
    found = []
    for base, _dirs, names in os.walk(root):
        for name in names:
            found.append(os.path.join(base, name))
    return sorted(found)


def clean_all(dry_run=False, backup=False):
    """
    Remove data/.  Returns how many files went (0 in a dry run).

    `dry_run` prints the same list and changes nothing; `backup` copies the
    tree beside it first, so the wipe is reversible.
    """
    if not os.path.isdir(DATA):
        print("nothing to clean: %s/ does not exist" % DATA)
        return 0

    files = files_under()
    if dry_run:
        print("would delete %d file(s) under %s/:" % (len(files), DATA))
        for path in files:
            print("  " + path)
        return 0

    if backup:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dest = "data-backup-%s" % stamp
        shutil.copytree(DATA, dest)
        print("backup: %s (%d files)" % (dest, len(files)))

    shutil.rmtree(DATA)
    return len(files)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Delete every memory under data/ - preview, confirm, "
                    "or back up first.")
    parser.add_argument("--dry-run", action="store_true",
                        help="list what would be deleted and stop")
    parser.add_argument("--backup", action="store_true",
                        help="copy data/ to data-backup-<stamp> before deleting")
    parser.add_argument("--yes", action="store_true",
                        help="do not ask (for scripts)")
    args = parser.parse_args(argv)

    print("=" * 40)
    print("CLEAN ALL MEMORIES")
    print("=" * 40)

    if args.dry_run:
        clean_all(dry_run=True)
        return 0

    if not args.yes:
        print("This deletes everything under data/ - memories, episodes,")
        print("the vocabulary and the body's state.  Configs stay.")
        print()
        print("If the bot is running, stop it first: it holds the same state")
        print("in memory and will write it back on its next save.")
        print()
        answer = input("Delete ALL memories? (yes/no): ").strip().lower()
        if answer not in ("yes", "y"):
            print("Cancelled.")
            return 1

    cleaned = clean_all(backup=args.backup)
    print()
    print("Cleaned %d item(s)" % cleaned)
    print("All memories erased.")
    print("AI starts fresh - like a newborn baby.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
