"""Check how decisions and errors differ between groups the model never sees."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import auc

GROUPS = {
    "sex": {1: "male", 2: "female"},
    "education": {1: "graduate school", 2: "university", 3: "high school", 4: "other"},
    "marriage": {1: "married", 2: "single", 3: "other"},
}
AGE_BANDS = ([0, 29, 39, 49, 120], ["under 30", "30 to 39", "40 to 49", "50 and over"])


def group_labels(clients: pd.DataFrame) -> pd.DataFrame:
    out = {name: clients[name].map(codes) for name, codes in GROUPS.items()}
    out["age"] = pd.cut(clients["age"], AGE_BANDS[0], labels=AGE_BANDS[1]).astype(str)
    return pd.DataFrame(out)


def audit(clients: pd.DataFrame, y, pd_, approved, min_clients: int = 100) -> pd.DataFrame:
    """One row per group. ``impact_ratio`` compares approval with the best-treated group.

    ``good_approval_rate`` is approval among clients who did not default, so it is not
    affected by groups having different default rates.
    """
    frame = group_labels(clients).assign(
        y=np.asarray(y), pd=np.asarray(pd_), ok=np.asarray(approved, bool)
    )
    rows = []
    for attribute in ["sex", "age", "education", "marriage"]:
        part = []
        for group, g in frame.groupby(attribute):
            if len(g) < min_clients or g["y"].nunique() < 2:
                continue
            part.append({
                "attribute": attribute,
                "group": group,
                "clients": len(g),
                "default_rate": g["y"].mean(),
                "predicted_pd": g["pd"].mean(),
                "approval_rate": g["ok"].mean(),
                "good_approval_rate": g.loc[g["y"] == 0, "ok"].mean(),
                "auc": auc(g["y"], g["pd"]),
            })
        best = max((r["approval_rate"] for r in part), default=np.nan)
        rows += [{**r, "impact_ratio": r["approval_rate"] / best} for r in part]
    return pd.DataFrame(rows)
