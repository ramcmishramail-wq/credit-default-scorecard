import json

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from scorecard.cli import main
from scorecard.evaluate import run_study
from scorecard.model import Scorecard
from scorecard.policy import Economics
from scorecard.report import write_report


@pytest.fixture(autouse=True)
def in_repo(monkeypatch):
    monkeypatch.chdir(ROOT)


def test_committed_model_is_what_the_code_produces(card):
    saved = Scorecard.load("models/scorecard.json")
    assert saved.features == card.features
    # Points may differ by 1 where a platform's arithmetic lands on the other side of a half.
    assert saved.base_points == pytest.approx(card.base_points, abs=1)
    for f in card.features:
        assert saved.points[f] == pytest.approx(card.points[f], abs=1), f
    assert {f: b.edges for f, b in saved.binnings.items()} == {
        f: b.edges for f, b in card.binnings.items()
    }


def test_score_command(tmp_path):
    out = tmp_path / "scores.csv"
    assert main(["score", "examples/accounts.csv", "--out", str(out)]) == 0
    t = pd.read_csv(out)
    assert list(t.columns) == ["id", "score", "pd", "decision", "reasons"]
    cutoff = Scorecard.load("models/scorecard.json").cutoff(Economics().break_even_pd)
    assert ((t["score"] >= cutoff) == (t["decision"] == "keep")).all()
    assert t["decision"].nunique() == 2


def test_source_column_names_also_work(raw, tmp_path):
    # Same six clients, under the names used by UCI.
    import gzip
    import io

    text = gzip.decompress((ROOT / "data/uci_credit_default.csv.gz").read_bytes())
    ids = pd.read_csv("examples/accounts.csv")["id"]
    uci = pd.read_csv(io.BytesIO(text)).set_index("ID", drop=False).loc[ids]
    uci.to_csv(tmp_path / "uci.csv", index=False)
    for source, out in ((tmp_path / "uci.csv", "a.csv"), ("examples/accounts.csv", "b.csv")):
        assert main(["score", str(source), "--out", str(tmp_path / out)]) == 0
    assert (tmp_path / "a.csv").read_text() == (tmp_path / "b.csv").read_text()


def test_bad_input_gives_a_message_not_a_traceback(tmp_path, capsys):
    path = tmp_path / "bad.csv"
    path.write_text("limit\n100\n")
    assert main(["score", str(path)]) == 1
    assert "missing columns" in capsys.readouterr().err


def test_whatif_command(capsys):
    assert main(["whatif", "examples/accounts.csv", "--scenario", "misses", "--months", "2"]) == 0
    out = capsys.readouterr().out
    assert "misses" in out and "pays in full" not in out


def test_recalibrate_command(tmp_path, parts, capsys):
    accounts, out = tmp_path / "a.csv", tmp_path / "new.json"
    parts.valid.to_csv(accounts, index=False)
    assert main(["recalibrate", str(accounts), "--default-rate", "0.05", "--out", str(out)]) == 0
    assert Scorecard.load(out).base_points > Scorecard.load("models/scorecard.json").base_points
    assert main(["recalibrate", str(accounts), "--default-rate", "2", "--out", str(out)]) == 1


def test_monitor(parts, tmp_path, capsys):
    path = tmp_path / "new.csv"
    parts.valid.to_csv(path, index=False)
    assert main(["monitor", str(path)]) == 0
    out = capsys.readouterr().out
    assert "shifted" not in out
    # The file says who defaulted, so predictions are checked against it.
    assert "predicted" in out and f"{parts.valid['default'].mean():.1%}" in out
    parts.valid.drop(columns="default").assign(status_1=2).to_csv(path, index=False)
    assert main(["monitor", str(path)]) == 0
    out = capsys.readouterr().out
    assert "shifted" in out and "predicted" not in out
    assert main(["monitor", "examples/accounts.csv"]) == 1


def test_report_matches_the_committed_numbers(parts, tmp_path):
    study = run_study(parts, draws=20, refits=2, repeats=1)
    write_report(study, tmp_path)
    assert {p.name for p in (tmp_path / "figures").iterdir()} == {
        "roc.png", "calibration.png", "scores.png", "profit.png", "losses.png"
    }
    new = json.loads((tmp_path / "results.json").read_text())
    old = json.loads((ROOT / "docs/results.json").read_text())
    assert new["policy"]["cutoff"] == old["policy"]["cutoff"]
    # Another platform may round a few points differently, which moves a few clients.
    assert new["policy"] == pytest.approx(old["policy"], abs=0.01, rel=0.01)
    for model in ("scorecard", "challenger"):
        assert new[model]["test"] == pytest.approx(old[model]["test"], abs=0.005)
    assert np.isfinite(new["challenger"]["auc_gain"])
