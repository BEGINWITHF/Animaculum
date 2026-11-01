"""
Category induction: one rule for both senses (OPEN-22 D8), with the
developmental plasticity boundary (OPEN-29).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import categories


def _move_after(seen):
    ledger = {"0": {"simulation": [0.0] * 4, "times_seen": seen}}
    categories.induct([0.2] * 4, ledger, 1, tau=0.0)
    return ledger["0"]["simulation"][0]


def test_a_familiar_category_drifts_less_than_a_new_one():
    new_move = _move_after(1)
    old_move = _move_after(100)

    assert old_move < new_move          # experience stabilises the prototype
    assert old_move > 0.0               # but never freezes it


def test_a_mature_category_still_accepts_strong_evidence():
    ledger = {"0": {"simulation": [0.0] * 4, "times_seen": 1000}}
    categories.induct([0.2] * 4, ledger, 1, tau=0.0)

    assert 0.0 < ledger["0"]["simulation"][0] < 1.0
    assert ledger["0"]["simulation"][0] > 0.005
