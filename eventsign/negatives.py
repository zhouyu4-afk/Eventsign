"""Sec. 6.3: synthesized same-password negatives from training writers' single characters.

Characters keep their original coordinates and internal timing; consecutive characters are
joined by a linear bridge with max(2, ceil(d / s)) intervals, where d is the endpoint gap,
s the median nonzero step of the two characters and the bridge period their median sampling
interval. Each negative writer is assigned to one of the three enrollment slots, so the
leave-one-out folds hold out the negatives of the held-out slot.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict

import numpy as np

from . import config as C


class CharLibrary:
    def __init__(self, path=C.CHAR_LIBRARY):
        with np.load(path) as f:
            self.points = f["points"]; self.offsets = f["offsets"]
            self.writers = f["writer"].astype(str); self.chars = f["char"].astype(str)
        self.index = defaultdict(list)                      # (writer, char) -> sample ids
        for i, (w, c) in enumerate(zip(self.writers, self.chars)):
            self.index[(w, c)].append(i)
        self.by_char = defaultdict(list)
        for (w, c), ids in self.index.items():
            self.by_char[c].append(w)

    def sample(self, i: int) -> np.ndarray:
        return self.points[self.offsets[i]:self.offsets[i + 1]].astype(np.float64)


def compose(characters: list[np.ndarray]) -> np.ndarray:
    """Concatenate character trajectories (x, y, t_seconds) with linear bridges."""
    out = [characters[0].copy()]
    shift = characters[0][-1, 2]
    for prev, chunk in zip(characters[:-1], characters[1:]):
        steps = np.r_[np.linalg.norm(np.diff(prev[:, :2], axis=0), axis=1), np.linalg.norm(np.diff(chunk[:, :2], axis=0), axis=1)]
        nonzero = steps[steps > 1e-5]
        step = float(np.median(nonzero)) if len(nonzero) else 1.0
        distance = float(np.linalg.norm(chunk[0, :2] - prev[-1, :2]))
        intervals = max(2, int(math.ceil(distance / max(step, 1e-5))))
        periods = np.r_[np.diff(prev[:, 2]), np.diff(chunk[:, 2])]
        period = float(np.median(periods[periods > 0]))
        a = np.arange(1, intervals)[:, None] / intervals
        bridge = np.column_stack([(1 - a) * prev[-1, :2] + a * chunk[0, :2], shift + a[:, 0] * intervals * period])
        shifted = chunk.copy(); shifted[:, 2] = chunk[:, 2] - chunk[0, 2] + shift + intervals * period
        out += [bridge, shifted]
        shift = shifted[-1, 2]
    return np.concatenate(out)


def synthetic_negatives(library: CharLibrary, password: str, per_slot: int = C.NEGATIVE_WRITERS_PER_SLOT,
                        exclude_writers: set[str] = frozenset()) -> list[list[np.ndarray]]:
    """Return 3 slots, each a list of synthesized trajectories (x, y, t) of `password`."""
    missing = sorted({c for c in password if c not in library.by_char})
    if missing:
        raise ValueError(f"no training trajectories for characters {missing}; cannot synthesize negatives")
    seed = int.from_bytes(hashlib.sha256(("eventsign-negatives:" + password).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    writers = sorted({w for c in set(password) for w in library.by_char[c]} - set(exclude_writers))
    coverage = {w: sum((w, c) in library.index for c in set(password)) for w in writers}
    # Prefer writers who wrote every character; break ties by a password-keyed random order.
    order = rng.permutation(len(writers))
    ranked = [writers[i] for i in sorted(order, key=lambda i: -coverage[writers[i]])]
    chosen = ranked[:3 * per_slot]
    slots = [[], [], []]
    for k, writer in enumerate(chosen):
        parts = []
        for c in password:
            ids = library.index.get((writer, c))
            if not ids:                                     # borrow a missing character from another writer
                donor = library.by_char[c][int(rng.integers(len(library.by_char[c])))]
                ids = library.index[(donor, c)]
            parts.append(library.sample(int(ids[int(rng.integers(len(ids)))])))
        slots[k % 3].append(compose(parts))
    return slots
