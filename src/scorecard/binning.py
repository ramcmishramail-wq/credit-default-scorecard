"""Monotonic weight-of-evidence (WOE) binning, written from scratch.

WOE of a bin is ln(share of goods in the bin / share of bads in the bin), so a higher
WOE is safer. Bins start as quantiles and are merged until the default rate moves in
one direction and every bin is large enough to trust.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FeatureBinning:
    """Bins of one feature. Bin ``i`` holds ``edges[i-1] < x <= edges[i]``."""

    name: str
    edges: tuple[float, ...]
    woe: tuple[float, ...]
    count: tuple[int, ...]
    bad_rate: tuple[float, ...]
    iv: float

    def __post_init__(self) -> None:
        if len(self.woe) != len(self.edges) + 1:
            raise ValueError("a binning needs exactly one more bin than it has edges")
        if any(b <= a for a, b in zip(self.edges, self.edges[1:], strict=False)):
            raise ValueError("bin edges must increase")

    @property
    def direction(self) -> int:
        """+1 when defaults rise with the feature, -1 when they fall, 0 for a single bin."""
        return int(np.sign(self.bad_rate[-1] - self.bad_rate[0]))

    def assign(self, x) -> np.ndarray:
        """Bin index of each value. Missing values are refused rather than guessed."""
        x = np.asarray(x, dtype=float)
        if np.isnan(x).any():
            raise ValueError(f"{self.name} contains missing values")
        return np.searchsorted(self.edges, x, side="left")

    def transform(self, x) -> np.ndarray:
        return np.asarray(self.woe)[self.assign(x)]


def _merge(stats: np.ndarray, edges: list[float], i: int) -> np.ndarray:
    """Merge bin i with bin i + 1."""
    stats[i] += stats[i + 1]
    del edges[i]
    return np.delete(stats, i + 1, axis=0)


def _direction(x: np.ndarray, y: np.ndarray) -> int:
    """+1 when defaults rise with x, -1 when they fall."""
    order = np.unique(x, return_inverse=True)[1].astype(float)
    return 1 if np.cov(order, y)[0, 1] >= 0 else -1


def fit_binning(
    name: str, x, y, max_bins: int = 6, min_share: float = 0.03, prebins: int = 40
) -> FeatureBinning:
    """Fit monotonic bins of ``x`` against ``y`` (1 = default)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=int)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be one-dimensional and equally long")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains missing or infinite values")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("y must contain both 0 and 1")
    if max_bins < 1 or not 0 < min_share < 1:
        raise ValueError("max_bins must be at least 1 and min_share between 0 and 1")

    cuts = np.unique(np.quantile(x, np.linspace(0, 1, prebins + 1)[1:-1], method="lower"))
    edges = [float(c) for c in cuts if c < x.max()]
    which = np.searchsorted(edges, x, side="left")
    size = np.bincount(which, minlength=len(edges) + 1)
    bad = np.bincount(which, weights=y, minlength=len(edges) + 1)
    stats = np.column_stack([size, bad]).astype(float)
    sign = _direction(x, y)

    # 1. Merge neighbours that break the direction (pool adjacent violators).
    i = 0
    while i < len(edges):
        rate = stats[:, 1] / stats[:, 0]
        if sign * (rate[i + 1] - rate[i]) <= 0:
            stats = _merge(stats, edges, i)
            i = max(i - 1, 0)
        else:
            i += 1

    # 2. Merge bins that are too small, then the most alike neighbours. Merging
    #    neighbours of an ordered sequence keeps it ordered.
    def closest(candidates: list[int]) -> int:
        rate = (stats[:, 1] + 0.5) / (stats[:, 0] + 1)
        return min(candidates, key=lambda j: abs(rate[j + 1] - rate[j]))

    total = stats[:, 0].sum()
    while edges:
        few = (stats[:, 0] < min_share * total) | (stats[:, 1] == 0) | (stats[:, 1] == stats[:, 0])
        if few.any():
            j = int(np.flatnonzero(few)[np.argmin(stats[few, 0])])
            stats = _merge(stats, edges, closest([k for k in (j - 1, j) if 0 <= k < len(edges)]))
        elif len(stats) > max_bins:
            stats = _merge(stats, edges, closest(list(range(len(edges)))))
        else:
            break

    return _from_counts(name, edges, stats[:, 0], stats[:, 1])


def _from_counts(name: str, edges, size: np.ndarray, bads: np.ndarray) -> FeatureBinning:
    goods = size - bads
    good_share, bad_share = goods / goods.sum(), bads / bads.sum()
    woe = np.log(good_share / bad_share)
    return FeatureBinning(
        name=name,
        edges=tuple(edges),
        woe=tuple(float(w) for w in woe),
        count=tuple(int(n) for n in size),
        bad_rate=tuple(float(r) for r in bads / size),
        iv=float(((good_share - bad_share) * woe).sum()),
    )


def merge_equal(binning: FeatureBinning, points) -> tuple[FeatureBinning, tuple[int, ...]]:
    """Join neighbouring bins that are worth the same points."""
    points = np.asarray(points)
    starts = np.flatnonzero(np.r_[True, points[1:] != points[:-1]])
    size = np.asarray(binning.count, dtype=float)
    bads = np.rint(size * np.asarray(binning.bad_rate))
    merged = _from_counts(
        binning.name,
        [binning.edges[i - 1] for i in starts[1:]],
        np.add.reduceat(size, starts),
        np.add.reduceat(bads, starts),
    )
    return merged, tuple(int(p) for p in points[starts])
