"""Write the scorecard as one self-contained web page that works without a server."""

from __future__ import annotations

import json
from importlib.resources import files

import numpy as np

from .features import DESCRIPTIONS, format_range
from .model import Scorecard


def render_calculator(card: Scorecard) -> str:
    data = {
        "base_points": card.base_points,
        "base_score": card.scaling.base_score,
        "base_odds": card.scaling.base_odds,
        "pdo": card.scaling.pdo,
        "ceiling": card.scaling.ceiling,
        "features": [
            {
                "name": f,
                "description": DESCRIPTIONS.get(f, f),
                "labels": [format_range(f, b.edges, i) for i in range(len(b.woe))],
                "edges": list(b.edges),
                "points": list(card.points[f]),
                "average": round(card.average_points[f], 3),
                "usual": int(np.argmax(b.count)),
            }
            for f, b in card.binnings.items()
        ],
    }
    page = files("scorecard").joinpath("calculator.html").read_text(encoding="utf-8")
    # "<" is escaped so that no text in the data can close the script element.
    return page.replace("__CARD__", json.dumps(data).replace("<", "\\u003c"))
