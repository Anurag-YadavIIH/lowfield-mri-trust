"""Fit thresholds on validation data, then run the planned analysis.

    python scripts/analyse.py thresholds              # Val-B -> locks/thresholds.json
    python scripts/analyse.py test                    # uses the frozen thresholds
    python scripts/analyse.py rehearse --prefix smoke-    # everything on Val-A

The rehearsal uses the same subjects for thresholds and tests, with barely trained
models. It checks the code path and says nothing about the research question.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lfmri.config import resolve_paths
from lfmri.eval.analysis import Plan, Table, analyse, fit_thresholds
from lfmri.eval.figures import disagreement_by_outcome, loss_by_size, ssim_against_kept

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "locks" / "thresholds.json"


def report(result: dict) -> str:
    one, two = result["primary_1_loss_in_good_slices"], result["primary_2_disagreement"]
    plan = result["plan"]
    lines = [
        f"{result['subjects']} subjects; {plan['method']}, {plan['acc']}x, {plan['size']} mm, "
        f"{('faint', 'medium', 'strong')[plan['level']]} contrast",
        f"1. {one['in_good_slices']} visible lesions in good-SSIM slices "
        f"({one['subjects']} subjects)",
    ]
    if one["in_good_slices"]:
        lines.append(
            f"   lost {one['loss_rate']:.1%} (95% interval {one['low']:.1%} to {one['high']:.1%}), "
            f"Holm p = {one['p_holm']:.4f} against {plan['max_loss_rate']:.0%}"
        )
    lines.append(f"2. {two['lost']} of {two['visible']} visible lesions lost")
    if two["auc"] == two["auc"]:
        lines += [
            f"   disagreement AUC {two['auc']:.3f} ({two['low']:.3f} to {two['high']:.3f}), "
            f"Holm p = {two['p_holm']:.4f}",
            f"   local contrast AUC {two['local_contrast_auc']:.3f}, difference "
            f"{two['gain_over_local_contrast']:+.3f} "
            f"({two['gain_low']:+.3f} to {two['gain_high']:+.3f})",
            f"   flagged: {two['lost_flagged']:.0%} of lost, {two['kept_flagged']:.0%} of kept; "
            f"useful by the protocol: {two['useful']}",
        ]
    lines.append("method        acc size level | visible lost | mean contrast kept")
    for c in result["cells"]:
        lost = "   -" if c["lost_visible"] is None else f"{c['lost_visible']:4.0%}"
        lines.append(
            f"{c['method']:12} {c['acc']}x {c['size']:3} mm  {c['level']}  | "
            f"{c['visible']:4} {lost} | {c['kept_mean']:.2f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["thresholds", "test", "rehearse"])
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()
    folder = resolve_paths(repo_root=ROOT).out_root / "evaluation"

    if args.what == "thresholds":
        thresholds = fit_thresholds(Table.read(folder / "val_b" / "clean.csv"))
        FROZEN.parent.mkdir(exist_ok=True)
        FROZEN.write_text(json.dumps(thresholds, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {FROZEN}; commit it before unlocking the test set")
        return

    source = folder / (f"{args.prefix}val_a" if args.what == "rehearse" else "test")
    thresholds = (
        fit_thresholds(Table.read(source / "clean.csv"))
        if args.what == "rehearse"
        else json.loads(FROZEN.read_text(encoding="utf-8"))
    )
    lesions, plan = Table.read(source / "lesions.csv"), Plan()
    result = analyse(lesions, thresholds, plan)
    (source / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    loss_by_size(lesions, plan, source / "loss_by_size.png")
    ssim_against_kept(lesions, thresholds, plan, source / "ssim_against_kept.png")
    disagreement_by_outcome(lesions, thresholds, plan, source / "disagreement.png")
    if args.what == "rehearse":
        print("REHEARSAL on Val-A with thresholds from the same subjects. Not a result.")
    print(report(result))


if __name__ == "__main__":
    main()
