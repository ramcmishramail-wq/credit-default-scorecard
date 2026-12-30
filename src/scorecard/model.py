"""Fit a points-based scorecard and score accounts with it."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .binning import FeatureBinning, fit_binning
from .features import DESCRIPTIONS, RISK_DIRECTION

FORMAT = 1


@dataclass(frozen=True)
class Scaling:
    """``base_score`` means ``base_odds`` good:bad; every ``pdo`` points doubles the odds."""

    base_score: float = 600
    base_odds: float = 20
    pdo: float = 40

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    def pd_from_score(self, score) -> np.ndarray:
        log_odds = (np.asarray(score, float) - self.base_score) / self.factor
        return 1 / (1 + self.base_odds * np.exp(log_odds))

    def score_from_pd(self, pd_) -> np.ndarray:
        pd_ = np.asarray(pd_, float)
        return self.base_score + self.factor * np.log((1 - pd_) / pd_ / self.base_odds)


@dataclass(frozen=True)
class Scorecard:
    """Whole-number points per bin. The points are the model: nothing else is needed."""

    base_points: int
    points: dict[str, tuple[int, ...]]
    binnings: dict[str, FeatureBinning]
    average_points: dict[str, float]  # mean over the training sample
    coefficients: dict[str, float]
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
        contributions = self.contributions(features)
        gap = contributions - pd.Series(self.average_points)
        result = []
        for (_, row), (_, values) in zip(
            gap[self.features].iterrows(), features.iterrows(), strict=True
        ):
            worst = row[row <= -0.5].sort_values(kind="stable").head(top)
            result.append([
                {
                    "feature": f,
                    "description": DESCRIPTIONS.get(f, f),
                    "value": float(values[f]),
                    "points_vs_average": round(float(loss), 1),
                }
                for f, loss in worst.items()
            ])
        return result

    def table(self) -> pd.DataFrame:
        """The scorecard as people read it: one row per bin."""
        return pd.DataFrame([
            {
                "feature": f,
                "description": DESCRIPTIONS.get(f, f),
                "range": b.label(i),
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


def fit_scorecard(
    features: pd.DataFrame,
    y,
    scaling: Scaling | None = None,
    min_iv: float = 0.02,
    max_correlation: float = 0.75,
    min_weight: float = 0.1,
    max_bins: int = 6,
) -> Scorecard:
    """Bin, select, fit and scale. Uses only the sample it is given.

    A feature is dropped when it carries little information, moves against its expected
    direction, repeats a stronger one, or adds almost nothing (or the wrong sign) once the
    other features are known.
    """
    scaling = scaling or Scaling()
    y = np.asarray(y, dtype=int)
    binnings = {f: fit_binning(f, features[f], y, max_bins=max_bins) for f in features}
    woe = pd.DataFrame({f: b.transform(features[f]) for f, b in binnings.items()})
    dropped: dict[str, str] = {}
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
        if weights.min() >= min_weight:
            break
        worst = kept[int(weights.argmin())]
        dropped[worst] = f"weight {weights.min():.3f} is below {min_weight} next to the others"
        kept.remove(worst)

    raw = {f: scaling.factor * w * np.asarray(binnings[f].woe)
           for f, w in zip(kept, weights, strict=True)}
    # Shift each feature so that its worst bin is worth 0 points.
    base = scaling.base_score - scaling.factor * (model.intercept_[0] + np.log(scaling.base_odds))
    points = {}
    for f, p in raw.items():
        base += p.min()
        points[f] = tuple(int(v) for v in np.rint(p - p.min()))
    return Scorecard(
        base_points=int(np.rint(base)),
        points=points,
        binnings={f: binnings[f] for f in kept},
        average_points={
            f: float(np.average(points[f], weights=binnings[f].count)) for f in kept
        },
        coefficients={f: float(w) for f, w in zip(kept, weights, strict=True)},
        scaling=scaling,
        dropped=dropped,
    )
