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
    assert (ROOT / "docs/index.html").read_text(encoding="utf-8") == page


def test_page_loads_nothing_from_elsewhere(page):
    assert not re.search(r"src=|@import|url\(|fetch\(|<link (?!rel=\"icon\" href=\"data:)", page)
    # The only address to follow is the link to this project.
    links = set(re.findall(r"https?://[^\"' ]+", page)) - {"http://www.w3.org/2000/svg"}
    assert links == {"https://github.com/ramcmishramail-wq/credit-default-scorecard"}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_no_real_client_is_called_contradictory(page, parts):
    card = Scorecard.load(ROOT / "models/scorecard.json")
    x = build_features(parts.train)
    assigned = [card.binnings[f].assign(x[f]) for f in card.features]
    bins = np.unique(np.column_stack(assigned), axis=0)
    size = [len(card.points[f]) for f in card.features]
    top = dict(zip(card.features, [n - 1 for n in size], strict=True))
    # Each of these picks the highest range of some features and the lowest of the others.
    impossible = [
        ({"months_late_now", "months_billed"}, "behind now"),
        ({"missed_payments", "months_billed", "paid_smallest", "paid_avg", "paid_recent"},
         "missed a payment"),
        ({"missed_payments"}, "month with a bill"),
        ({"utilisation_avg"}, "no bills"),
        ({"paid_smallest", "paid_avg", "months_billed"}, "smallest payment cannot"),
        ({"paid_recent", "months_billed"}, "last 2 payments"),
    ]
    picked = [[top[f] if f in high else 0 for f in card.features] for high, _ in impossible]
    real, made_up = run_core(
        page, f"[{bins.tolist()}.map(conflictOf), {json.dumps(picked)}.map(conflictOf)]"
    )
    assert set(real) == {None}
    for answer, (high, words) in zip(made_up, impossible, strict=True):
        assert answer and words in answer, high


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_page_scores_like_python(page):
    card = Scorecard.load(ROOT / "models/scorecard.json")
    sizes = [len(card.points[f]) for f in card.features]
    bins = list(itertools.product(*map(range, sizes)))[::7]
    costs = [(0.75, 0.15), (0.6, 0.02), (1.0, 0.9), (0.2, 0.9)]  # the last keeps everyone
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
    assert out["cutoffs"] == [card.cutoff(Economics(*c).break_even_pd) for c in costs]
    assert out["cutoffs"][-1] == card.base_points
