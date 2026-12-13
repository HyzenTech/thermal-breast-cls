"""v3 split assignment: deterministic, about 60/20/20 per number band, one split per patient."""
from collections import Counter

from src.v3 import BANDS, assign


def test_assign_deterministic_and_complete():
    pids = list(range(150, 251, 2))
    a, b = assign(pids, seed=0), assign(pids, seed=0)
    assert a == b and set(a) == set(pids)
    assert set(a.values()) == {"Training", "Validation", "Testing"}


def test_assign_fractions_per_band():
    pids = list(range(150, 251))
    a = assign(pids, seed=0)
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        c = Counter(v for p, v in a.items() if lo <= p < hi)
        n = sum(c.values())
        assert abs(c["Testing"] - 0.2 * n) <= 1 and abs(c["Validation"] - 0.2 * n) <= 1
