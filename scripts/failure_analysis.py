"""Classify every failed episode of one or more evaluation runs into failure modes F1-F10.

Rules use only logged per-episode signals (scripts/eval_policy.py): furthest task phase,
contact history of each hand, closest fingertip-object distance during the reach, object rise,
drops and the phase they happened in, hand-hand contact, joint-limit steps.

  F1  approach / reach failure: the right fingertips never got within 3 cm of the object
  F2  grasp miss: fingers reached the object but never produced a stable hold
  F3  slip / failed lift: held, but the object did not come up or fell during the lift
  F4  handover collision: hand-hand contact, then the handover failed
  F5  left hand failed to acquire the object at the handover
  F6  right hand failed to release
  F7  drop during the carry to the target (after the right released)
  F8  placement error (object at the target but not placed upright / on the stand)
  F9  joint-limit saturation (> 5% of steps at an arm joint limit), overrides F10
  F10 timeout without any of the above

Usage: python scripts/failure_analysis.py results/eval/stageB_opt.json [...] --out results/failures.md
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

MODES = {
    "F1": "approach / reach failure", "F2": "grasp miss (no stable hold)", "F3": "slip / failed lift",
    "F4": "handover collision", "F5": "left hand failed to acquire", "F6": "right hand failed to release",
    "F7": "drop during carry", "F8": "placement error", "F9": "joint-limit saturation", "F10": "timeout",
}


def classify(e: dict) -> str | None:
    if e["success"]:
        return None
    ph, dp = e["phase"], e.get("dropped_phase")
    steps = max(1.0, e["t"] / 0.02)
    if ph == "reach":
        if e.get("min_tips_obj_mm") is not None and e["min_tips_obj_mm"] > 30:
            return "F1"
        return "F2"
    if ph == "grasp_R":
        return "F3"
    if ph == "lift":
        if dp == "lift" or e.get("max_obj_rise_mm", 1e9) < 30:
            return "F3"
        if e["hand_hand_contact"] and not e.get("ever_l_hold", False):
            return "F4"
        return "F5"
    if ph == "both_hold":
        if e["hand_hand_contact"] and dp:
            return "F4"
        return "F6"
    if ph == "release_R":
        return "F7" if dp else "F10"
    if ph == "place":
        return "F7" if dp else "F8"
    if e["joint_limit_steps"] > 0.05 * steps:
        return "F9"
    return "F10"


def analyse(path: pathlib.Path) -> dict:
    run = json.loads(path.read_text())
    out = {}
    for cname, c in run["configs"].items():
        eps = c["episodes"]
        cnt = collections.Counter(classify(e) for e in eps)
        cnt.pop(None, None)
        out[cname] = dict(n=len(eps), success=sum(e["success"] for e in eps), modes=dict(cnt))
    return dict(label=run["label"], configs=out)


def to_markdown(results: list[dict]) -> str:
    lines = ["| Run | Config | n | success | " + " | ".join(MODES) + " |",
             "|---|---|---|---|" + "---|" * len(MODES)]
    for r in results:
        for cname, c in r["configs"].items():
            row = [r["label"], cname.split("_")[0], str(c["n"]), f"{c['success'] / c['n']:.2f}"]
            row += [str(c["modes"].get(k, "")) for k in MODES]
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Modes: " + "; ".join(f"**{k}** {v}" for k, v in MODES.items()) + "."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = [analyse(pathlib.Path(p)) for p in a.runs]
    md = to_markdown(res)
    print(md)
    if a.out:
        pathlib.Path(a.out).write_text(md + "\n")
        pathlib.Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
