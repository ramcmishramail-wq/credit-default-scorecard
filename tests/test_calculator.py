"""Run the page's own scoring code in Node and compare it with Python."""

import itertools
import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from conftest import ROOT
from scorecard.calculator import render_calculator
from scorecard.features import build_features
from scorecard.model import Scorecard
from scorecard.policy import Economics


@pytest.fixture(scope="module")
def page():
    return render_calculator(Scorecard.load(ROOT / "models/scorecard.json"))


def run_core(page: str, expression: str):
    """Evaluate a JavaScript expression with the page's own functions in scope."""
    core = page.split("// <core>")[1].split("\n", 1)[1].split("// </core>")[0]
    script = f"{core}\nconsole.log(JSON.stringify({expression}));"
    run = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, check=True)
    return json.loads(run.stdout)


def test_committed_page_is_current(page):
    assert (ROOT / "docs/calculator.html").read_text(encoding="utf-8") == page


def test_page_loads_nothing_from_elsewhere(page):
    assert not re.search(r"https?://|src=|@import", page)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_no_real_client_is_called_contradictory(page, parts):
    card = Scorecard.load(ROOT / "models/scorecard.json")
    x = build_features(parts.train)
    assigned = [card.binnings[f].assign(x[f]) for f in card.features]
    bins = np.unique(np.column_stack(assigned), axis=0)
    size = [len(card.points[f]) for f in card.features]
    # Late now, yet never late; and missed payments next to a large smallest payment.
    at = {f: i for i, f in enumerate(card.features)}
    never_late, missed = [0] * len(size), [0] * len(size)
    never_late[at["months_late_now"]] = 1
    missed[at["missed_payments"]], missed[at["paid_smallest"]] = 1, 1
    out = run_core(page, f"[{bins.tolist()}.map(conflictOf), "
                         f"{json.dumps([never_late, missed])}.map(conflictOf)]")
    assert set(out[0]) == {None}
    assert all(out[1])


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_page_scores_like_python(page):
    card = Scorecard.load(ROOT / "models/scorecard.json")
    sizes = [len(card.points[f]) for f in card.features]
    bins = list(itertools.product(*map(range, sizes)))[::7]
    costs = [(0.75, 0.15), (0.6, 0.02), (1.0, 0.9)]
    out = run_core(page, f"""{{
      scores: {json.dumps(bins)}.map((b) => [scoreOf(b), pdOf(scoreOf(b))]),
      cutoffs: {json.dumps(costs)}.map((c) => cutoffOf(...c)),
    }}""")
    scores = np.array([
        card.base_points + sum(card.points[f][i] for f, i in zip(card.features, b, strict=True))
        for b in bins
    ])
    assert [s for s, _ in out["scores"]] == scores.tolist()
    assert [p for _, p in out["scores"]] == pytest.approx(card.scaling.pd_from_score(scores))
    assert out["cutoffs"] == [
        int(np.ceil(card.scaling.score_from_pd(Economics(*c).break_even_pd))) for c in costs
    ]
