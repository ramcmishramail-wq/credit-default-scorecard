"""Fit a points-based scorecard and score accounts with it."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from .binning import FeatureBinning, fit_binning, merge_equal
from .features import DESCRIPTIONS, RISK_DIRECTION, format_range

FORMAT = 3
FORMS = ("classic", "ranges", "ceiling")

# Left out on purpose, whatever the data says. The fairness audit shows why.
EXCLUDED = {"credit_limit": "left out by choice: it widens gaps between groups and adds little"}


@dataclass(frozen=True)
class Scaling:
    """How points translate into a probability of default (PD).

    A score of ``base_score`` means ``base_odds`` good clients for each defaulter. For safe
    clients, every ``pdo`` more points halves the risk. For risky ones the PD levels off and
    never passes ``ceiling``.
    """

    base_score: float = 600
    base_odds: float = 20
    pdo: float = 40
    ceiling: float = 1.0

    def __post_init__(self) -> None:
        if not 1 / (1 + self.base_odds) < self.ceiling <= 1:
            raise ValueError("ceiling must be at most 1 and above the PD at the base score")

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def _odds_at_base(self) -> float:
        """Odds, before the ceiling is applied, that give the promised PD at ``base_score``."""
        return self.ceiling * (1 + self.base_odds) - 1

    def pd_from_score(self, score) -> np.ndarray:
        doublings = (np.asarray(score, float) - self.base_score) / self.pdo
        return self.ceiling / (1 + self._odds_at_base * 2.0**doublings)

    def score_from_pd(self, pd_) -> np.ndarray:
        pd_ = np.asarray(pd_, float)
        if not ((pd_ > 0) & (pd_ < self.ceiling)).all():
            raise ValueError(f"no score has this PD: it must lie between 0 and {self.ceiling:.3f}")
        return self.base_score + self.pdo * np.log2((self.ceiling / pd_ - 1) / self._odds_at_base)


@dataclass(frozen=True)
class Scorecard:
    """Whole-number points per bin. The points are the model: nothing else is needed."""

    base_points: int
    points: dict[str, tuple[int, ...]]
    binnings: dict[str, FeatureBinning]
    average_points: dict[str, float]  # mean over the training sample
    scaling: Scaling
    dropped: dict[str, str]

    @property
    def features(self) -> list[str]:
        return list(self.points)

    def contributions(self, features: pd.DataFrame) -> pd.DataFrame:
        """Points each feature gives each account."""
        missing = [f for f in self.features if f not in features.columns]
        if missing:
            raise ValueError(f"missing features: {', '.join(missing)}")
        return pd.DataFrame(
            {f: np.asarray(self.points[f])[self.binnings[f].assign(features[f])]
             for f in self.features},
            index=features.index,
        )

    def score(self, features: pd.DataFrame) -> np.ndarray:
        return self.base_points + self.contributions(features).sum(axis=1).to_numpy()

    def predict_pd(self, features: pd.DataFrame) -> np.ndarray:
        """Probability of default, read off the rounded score so the two always agree."""
        return self.scaling.pd_from_score(self.score(features))

    def reasons(self, features: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        """Main reasons a score is low: points lost against the average client."""
        names = self.features
        average = np.array([self.average_points[f] for f in names])
        gap = self.contributions(features)[names].to_numpy(float) - average
        values = features[names].to_numpy(float)
        worst = np.argsort(gap, axis=1, kind="stable")[:, :top]
        return [
            [
                {
                    "feature": names[j],
                    "description": DESCRIPTIONS.get(names[j], names[j]),
                    "value": float(values[i, j]),
                    "points_vs_average": round(float(gap[i, j]), 1),
                }
                for j in row
                if gap[i, j] <= -0.5
            ]
            for i, row in enumerate(worst)
        ]

    def cutoff(self, break_even_pd: float) -> int:
        """Lowest score whose PD does not exceed ``break_even_pd``.

        When even the riskiest clients are worth keeping, this is the lowest score there is.
        """
        if break_even_pd >= self.scaling.ceiling:
            return self.base_points
        exact = float(self.scaling.score_from_pd(break_even_pd))
        return max(self.base_points, int(np.ceil(exact - 1e-9)))

    def recalibrate(self, features: pd.DataFrame, default_rate: float) -> Scorecard:
        """Same ranking, new level: shift every score so the mean PD matches ``default_rate``.

        Use it when the book being scored defaults more or less often than the clients the
        scorecard was built on. The shift is a whole number of points, so the match is close
        rather than exact.
        """
        ceiling = self.scaling.ceiling
        if not 0 < default_rate < ceiling:
            raise ValueError(f"default_rate must lie between 0 and the ceiling of {ceiling:.3f}")
        score = self.score(features)
        low, high = -100 * self.scaling.pdo, 100 * self.scaling.pdo
        for _ in range(60):
            middle = (low + high) / 2
            if self.scaling.pd_from_score(score + middle).mean() > default_rate:
                low = middle
            else:
                high = middle
        return replace(self, base_points=self.base_points + int(np.rint(low)))

    def table(self) -> pd.DataFrame:
        """The scorecard as people read it: one row per bin."""
        return pd.DataFrame([
            {
                "feature": f,
                "description": DESCRIPTIONS.get(f, f),
                "range": format_range(f, b.edges, i),
                "clients": b.count[i],
                "default_rate": b.bad_rate[i],
                "points": self.points[f][i],
            }
            for f, b in self.binnings.items()
            for i in range(len(b.woe))
        ])

    def save(self, path: Path | str) -> None:
        body = {"format": FORMAT, **asdict(self)}
        Path(path).write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> Scorecard:
        """Read a scorecard from JSON. No pickle, so loading a file cannot run code."""
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        if body.pop("format", None) != FORMAT:
            raise ValueError(f"{path} is not a scorecard this version can read")
        tuples = ("edges", "woe", "count", "bad_rate")
        body["binnings"] = {
            f: FeatureBinning(**{k: tuple(v) if k in tuples else v for k, v in b.items()})
            for f, b in body["binnings"].items()
        }
        body["points"] = {f: tuple(p) for f, p in body["points"].items()}
        body["scaling"] = Scaling(**body["scaling"])
        for f, p in body["points"].items():
            if len(p) != len(body["binnings"][f].woe):
                raise ValueError(f"{path}: {f} needs one points value per bin")
        return cls(**body)


def _fit_steps(
    binnings: dict[str, FeatureBinning],
    features: pd.DataFrame,
    y: np.ndarray,
    ceiling: bool,
    start: float = 0.1,
) -> tuple[float, dict[str, np.ndarray], float]:
    """Give every bin its own weight, while a riskier bin can never look safer.

    A classic scorecard gives each feature one weight, which stretches all its bins alike and
    leaves some of them systematically too harsh or too kind. Here the model is

        z = a + sum over features of (steps up to the client's bin)
        PD = c / (1 + exp(-z))

    where bins are ordered from safest to riskiest and every step is at least 0. ``c`` is the
    ceiling that risk levels off at; it stays 1 unless ``ceiling`` is set. ``start`` is the
    first guess for every step. Returns ``a``, each bin's share of ``z``, and ``c``.
    """
    ranks, sizes = [], []
    for f, b in binnings.items():
        n = len(b.edges)
        i = b.assign(features[f])
        ranks.append(i if b.direction >= 0 else n - i)
        sizes.append(n)
    # Clients in the same bins throughout are interchangeable, so fit on distinct patterns.
    pattern, which = np.unique(np.column_stack(ranks), axis=0, return_inverse=True)
    size = np.bincount(which.ravel())
    bad = np.bincount(which.ravel(), weights=y)
    x = np.column_stack(
        [np.ones(len(pattern))]
        + [(pattern[:, [j]] >= np.arange(1, n + 1)) for j, n in enumerate(sizes)]
    ).astype(float)

    def loss(beta):
        """Average negative log likelihood and its gradient."""
        z, c = x @ beta[:-1], beta[-1]
        risk = 1 / (1 + np.exp(-z))
        p = np.clip(c * risk, 1e-12, 1 - 1e-12)
        value = -(bad * np.log(p) + (size - bad) * np.log1p(-p)).sum() / len(y)
        slope = (size * p - bad) / (p * (1 - p)) / len(y)  # with respect to p
        by_step = x.T @ (slope * c * risk * (1 - risk))
        return value, np.r_[by_step, slope @ risk if ceiling else 0.0]

    c = 0.9 if ceiling else 1.0
    first = np.full(x.shape[1] + 1, start)
    first[0], first[-1] = np.log(y.mean() / (c - y.mean())) - start * sum(sizes) / 2, c
    fit = minimize(
        loss, first, jac=True, method="L-BFGS-B",
        bounds=[(None, None)] + [(0, None)] * sum(sizes) + [(y.mean(), 1) if ceiling
                                                            else (1, 1)],
        options={"maxiter": 5000, "maxfun": 20_000, "ftol": 1e-14, "gtol": 1e-8},
    )
    weights, position = {}, 1
    for (f, b), n in zip(binnings.items(), sizes, strict=True):
        by_risk = np.r_[0, np.cumsum(fit.x[position : position + n])]
        weights[f] = by_risk if b.direction >= 0 else by_risk[::-1]
        position += n
    return float(fit.x[0]), weights, float(fit.x[-1])


def fit_scorecard(
    features: pd.DataFrame,
    y,
    scaling: Scaling | None = None,
    min_iv: float = 0.01,
    max_correlation: float = 0.8,
    max_bins: int = 6,
    form: str = "ceiling",
    exclude: Iterable[str] = tuple(EXCLUDED),
) -> Scorecard:
    """Bin, select, fit and scale. Uses only the sample it is given.

    A feature is dropped when it carries little information, moves against its expected
    direction, repeats a stronger one, or would earn points for riskier behaviour once the
    other features are known.

    ``form`` is "ceiling" for the full model, "ranges" to let risk rise all the way to 1, or
    "classic" for the textbook scorecard with one weight per feature. Features named in
    ``exclude`` are not considered.
    """
    if form not in FORMS:
        raise ValueError(f"form must be one of: {', '.join(FORMS)}")
    scaling = scaling or Scaling()
    y = np.asarray(y, dtype=int)
    exclude = [f for f in exclude if f in features]
    candidates = [f for f in features if f not in exclude]
    binnings = {f: fit_binning(f, features[f], y, max_bins=max_bins) for f in candidates}
    woe = pd.DataFrame({f: b.transform(features[f]) for f, b in binnings.items()})
    dropped = {f: EXCLUDED.get(f, "excluded by the caller") for f in exclude}
    kept: list[str] = []
    for f in sorted(binnings, key=lambda f: -binnings[f].iv):
        if binnings[f].iv < min_iv:
            dropped[f] = f"information value {binnings[f].iv:.3f} is below {min_iv}"
            continue
        if binnings[f].direction != RISK_DIRECTION.get(f, binnings[f].direction):
            dropped[f] = "default rate moves against the expected direction"
            continue
        clash = next((k for k in kept if abs(woe[f].corr(woe[k])) > max_correlation), None)
        if clash:
            dropped[f] = f"correlation {woe[f].corr(woe[clash]):.2f} with {clash}"
        else:
            kept.append(f)

    while True:
        if not kept:
            raise ValueError("no feature carries enough information to build a scorecard")
        model = LogisticRegression(max_iter=1000).fit(woe[kept], y)
        weights = -model.coef_[0]  # log odds of being good per unit of WOE
        if weights.min() > 0:
            break
        worst = kept[int(weights.argmin())]
        dropped[worst] = "its effect turns around next to the other features"
        kept.remove(worst)

    if form == "classic":
        intercept = model.intercept_[0]
        log_odds = {f: -w * np.asarray(binnings[f].woe) for f, w in zip(kept, weights, strict=True)}
    else:
        intercept, log_odds, ceiling = _fit_steps(
            {f: binnings[f] for f in kept}, features, y, ceiling=form == "ceiling"
        )
        scaling = replace(scaling, ceiling=ceiling)

    # Shift each feature so that its worst bin is worth 0 points.
    base = scaling.base_score - scaling.factor * (intercept + np.log(scaling._odds_at_base))
    points = {}
    for f, risk in log_odds.items():
        base -= scaling.factor * risk.max()
        rounded = np.rint(scaling.factor * (risk.max() - risk))
        binnings[f], points[f] = merge_equal(binnings[f], rounded)
    return Scorecard(
        base_points=int(np.rint(base)),
        points=points,
        binnings={f: binnings[f] for f in kept},
        average_points={
            f: float(np.average(points[f], weights=binnings[f].count)) for f in kept
        },
        scaling=scaling,
        dropped=dropped,
    )
