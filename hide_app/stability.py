"""Hysteresis on the number of hands, so the interface does not flicker."""
from .config import ENTER_MS, EXIT_MS


class StableCount:
    """Enter fast, exit slowly. Dips that recover are counted as absorbed dropouts."""

    def __init__(self):
        self.stable = 0
        self.pending = None
        self.since = 0.0
        self.dropouts = 0

    def update(self, raw, now):
        if raw == self.stable:
            if self.pending is not None and self.pending < self.stable:
                self.dropouts += 1
            self.pending = None
            return self.stable
        if self.pending != raw:
            self.pending, self.since = raw, now
        need = ENTER_MS if raw > self.stable else EXIT_MS
        if (now - self.since) * 1000 >= need:
            self.stable, self.pending = raw, None
        return self.stable

    def force(self, n):
        """Skip the enter delay (used when a reach is detected)."""
        if n > self.stable:
            self.stable, self.pending = n, None

    def progress(self, now):
        if self.pending is None:
            return 0.0
        need = ENTER_MS if self.pending > self.stable else EXIT_MS
        return min(1.0, (now - self.since) * 1000 / need)
