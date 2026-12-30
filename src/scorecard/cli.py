"""Build, use and check the credit default scorecard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .data import DEFAULT_PATH, TARGET, clean, load_raw, read_accounts, split
from .features import build_features, format_value
from .metrics import auc, calibration_error, calibration_noise, calibration_table, psi
from .model import Scorecard
from .policy import Economics
from .whatif import SCENARIOS, score_path

MODEL = Path("models/scorecard.json")
MIN_MONITOR = 500  # below this, PSI is mostly noise


def _report(args) -> None:
    from .evaluate import run_study
    from .report import write_report

    parts = split(clean(load_raw(args.data)))
    study = run_study(parts, Economics(args.lgd, args.margin))
    args.model.parent.mkdir(parents=True, exist_ok=True)
    study.scorecard.save(args.model)
    write_report(study, args.out)
    s = study.results["scorecard"]["test"]
    print(f"Test AUC {s['auc']:.3f}, cutoff {study.cutoff}.")
    print(f"Wrote {args.model} and {args.out / 'results.md'}.")


def _score(args) -> None:
    card = Scorecard.load(args.model)
    accounts = read_accounts(args.accounts)
    features = build_features(accounts)
    cutoff = args.cutoff
    if cutoff is None:
        cutoff = card.cutoff(Economics().break_even_pd)
    score = card.score(features)
    out = accounts[["id"]].copy() if "id" in accounts else accounts[[]].copy()
    out["score"] = score
    out["pd"] = card.scaling.pd_from_score(score).round(4)
    out["decision"] = np.where(score >= cutoff, "keep", "review")
    out["reasons"] = [
        "; ".join(
            f"{r['description']}: {format_value(r['feature'], r['value'])} "
            f"({r['points_vs_average']:+.0f})"
            for r in reasons
        )
        for reasons in card.reasons(features, args.reasons)
    ]
    out.to_csv(args.out or sys.stdout, index=False)


def _whatif(args) -> None:
    card = Scorecard.load(args.model)
    accounts = read_accounts(args.accounts)
    names = accounts["id"] if "id" in accounts else accounts.index
    print("Score now and after each month")
    for scenario in args.scenario or SCENARIOS:
        path = score_path(card, accounts, scenario, args.months, args.spending)
        print(f"\n{scenario}")
        print(path.set_axis(names).rename_axis(None).to_string())


def _recalibrate(args) -> None:
    card = Scorecard.load(args.model)
    features = build_features(read_accounts(args.accounts))
    new = card.recalibrate(features, args.default_rate)
    new.save(args.out)
    print(f"Shifted every score by {new.base_points - card.base_points:+d}. Average PD is now "
          f"{new.predict_pd(features).mean():.2%}. Wrote {args.out}.")


def _monitor(args) -> None:
    """Compare new accounts with the clients the scorecard was built on.

    When the file says who defaulted, compare that with what was predicted as well.
    """
    card = Scorecard.load(args.model)
    reference = build_features(split(clean(load_raw(args.data))).train)
    accounts = read_accounts(args.accounts)
    new = build_features(accounts)
    if len(new) < MIN_MONITOR:
        raise ValueError(f"need at least {MIN_MONITOR} accounts to compare, got {len(new)}")
    print(f"{'':<22}PSI")
    for name, a, b in [
        ("score", card.score(reference), card.score(new)),
        *((f, reference[f], new[f]) for f in card.features),
    ]:
        value = psi(a, b)
        verdict = "stable" if value < 0.1 else "watch" if value < 0.25 else "shifted"
        print(f"{name:<22}{value:.3f}  {verdict}")

    if TARGET in accounts:
        y, p = accounts[TARGET], card.predict_pd(new)
        print(f"\n{'clients, safest first':<24}{'predicted':>9}{'actual':>9}")
        for i, row in enumerate(calibration_table(y, p, 5).itertuples(), start=1):
            print(f"{f'group {i} ({row.clients:,})':<24}{row.predicted:>9.1%}{row.observed:>9.1%}")
        print(f"{'all':<24}{p.mean():>9.1%}{y.mean():>9.1%}")
        print(f"\nAUC {auc(y, p):.3f}. Average gap {calibration_error(y, p) * 100:.1f} points; "
              f"a perfect model would show about {calibration_noise(p) * 100:.1f} by chance.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scorecard", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("report", help="fit the scorecard and write the full report")
    p.add_argument("--data", type=Path, default=DEFAULT_PATH)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--out", type=Path, default=Path("docs"))
    p.add_argument("--lgd", type=float, default=Economics.loss_given_default)
    p.add_argument("--margin", type=float, default=Economics.margin)
    p.set_defaults(run=_report)

    p = commands.add_parser("score", help="score a CSV of accounts, with reasons")
    p.add_argument("accounts", type=Path)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--cutoff", type=int, help="default: break-even under the stated economics")
    p.add_argument("--reasons", type=int, default=3)
    p.add_argument("--out", type=Path, help="default: print to the terminal")
    p.set_defaults(run=_score)

    p = commands.add_parser("whatif", help="roll accounts forward and show how scores respond")
    p.add_argument("accounts", type=Path)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--scenario", choices=SCENARIOS, action="append", help="default: all")
    p.add_argument("--months", type=int, default=6)
    p.add_argument("--spending", type=float,
                   help="new purchases each month; default: as in the client's own history")
    p.set_defaults(run=_whatif)

    p = commands.add_parser("recalibrate", help="shift scores to a different default rate")
    p.add_argument("accounts", type=Path)
    p.add_argument("--default-rate", type=float, required=True)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_recalibrate)

    p = commands.add_parser("monitor", help="check whether new accounts still look like training")
    p.add_argument("accounts", type=Path)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--data", type=Path, default=DEFAULT_PATH)
    p.set_defaults(run=_monitor)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
