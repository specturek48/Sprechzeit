"""Estimate quiet intervals from uncompressed 20 ms RMS frames, before ASR trimming."""

import numpy as np


def timing(level, seconds):
    # A quiet-room floor and a bounded noise estimate reduce false stops.
    floor, high = np.percentile(level, [10, 95])
    threshold = max(55, min(floor * 2.8, high * 0.30), high * 0.045)
    voiced = level > threshold
    # Ignore isolated clicks. Require at least 60 ms of activity nearby.
    counts = np.convolve(voiced.astype(int), np.ones(5), mode="same")
    active = np.flatnonzero(voiced & (counts >= 3))
    if len(active) < 6:
        return None
    gaps = []
    for before, after in zip(active, active[1:]):
        frames = int(after - before - 1)
        if frames >= 30:
            gaps.append([round(float(before + 1) / 50, 2), round(float(after) / 50, 2)])
    return dict(
        start=round(float(active[0]) / 50, 2),
        end=round(float(active[-1] + 1) / 50, 2),
        seconds=round(seconds, 2),
        gaps=gaps,
    )
