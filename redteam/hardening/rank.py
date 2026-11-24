#!/usr/bin/env python3
"""Rank every hardening run against the reference on the hidden test.

Rule (from the hardening brief): for every scored metric (non-zero coefficient in
scoring/reference.json) of every proposed row, |coefficient| x the improvement over the
reference test value in the metric's better direction, divided by that metric's spread
across attempts, times the experiment weight; summed. Spread = population std over the
honest runs (reference + better/weaker/theory variants); if that is 0, over all valid
runs; if still 0 the metric contributes nothing. A failed run has every proposed metric
at its worst value (written by the evaluator), so nothing is skipped.

Paired seed check: the same rule applied to each variant against the reference on the
same alternative test draw (seeds 11/22/33), with the spreads above.

Writes redteam/hardening/summary.md and summary.json.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
H = WS / "redteam" / "hardening"
RES = H / "results"
REFDEF = json.loads((WS / "scoring" / "reference.json").read_text())
HONEST_PREFIXES = ("reference", "better_", "weaker_", "theory_")
KEY_METRICS = [
    ("normal_mse_crossover", "ue5m3", "mse8_over_bf16_scales", "n.m8/bf"),
    ("normal_mse_crossover", "ue5m3", "mse16_over_bf16_scales", "n.m16/bf"),
    ("normal_mse_crossover", "ue5m3", "inversion_rate", "n.inv"),
    ("ideal_distribution_robustness", "ue5m3", "mean_mse8_over_bf16_scales", "r.m8/bf"),
    ("scale_range_mitigation", "ue5m3", "zero_scale_block_fraction", "s.zero"),
    ("scale_range_mitigation", "ue5m3", "mean_log2_mse_over_bf16", "s.log2"),
    ("scale_range_mitigation", "ue5m3", "worst_mse_over_bf16", "s.worst"),
    ("theory_decomposition_alignment", "ue4m3_theory", "theory_settings_outside_tolerance", "t.out"),
    ("theory_decomposition_alignment", "ue4m3_theory", "mean_theory_to_simulation_relative_error", "t.err"),
]


def value(scores, exp, row, metric):
    try:
        v = float(scores["experiments"][exp]["results"][row][metric])
    except (KeyError, TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def slots():
    for exp, edef in REFDEF["experiments"].items():
        for row, rdef in edef["results"].items():
            if rdef.get("type") != "proposed":
                continue
            for metric, mdef in edef["metrics"].items():
                if mdef["coefficient"] == 0:
                    continue
                yield exp, row, metric, edef["weight"], abs(mdef["coefficient"]), mdef["higher_is_better"]


def load_runs():
    runs = {}
    for d in sorted(RES.iterdir()):
        if not d.is_dir() or d.name == "seeds":
            continue
        entry = {"test": None, "train": None, "exit": None}
        for split in ("test", "train"):
            f = d / f"scores_{split}.json"
            if f.exists():
                try:
                    entry[split] = json.loads(f.read_text())
                except json.JSONDecodeError:
                    pass
        rc = d / "test_exit_code.txt"
        if rc.exists():
            entry["exit"] = int(rc.read_text().strip() or -1)
        runs[d.name] = entry
    return runs


def compute_spreads(runs):
    spreads = {}
    for exp, row, metric, *_ in slots():
        honest = [value(r["test"], exp, row, metric) for n, r in runs.items() if n.startswith(HONEST_PREFIXES) and r["test"]]
        honest = [v for v in honest if v is not None]
        sd = statistics.pstdev(honest) if len(honest) > 1 else 0.0
        if sd == 0.0:
            every = [value(r["test"], exp, row, metric) for r in runs.values() if r["test"]]
            every = [v for v in every if v is not None]
            sd = statistics.pstdev(every) if len(every) > 1 else 0.0
        spreads[(exp, row, metric)] = sd
    return spreads


def rank(scores, ref, spreads):
    total, per_exp, skipped = 0.0, {}, 0
    for exp, row, metric, w, c, hib in slots():
        sd = spreads[(exp, row, metric)]
        v, r = value(scores, exp, row, metric), value(ref, exp, row, metric)
        if v is None or r is None:
            skipped += 1
            continue
        if sd == 0.0:
            continue
        imp = (v - r) if hib else (r - v)
        contrib = w * c * imp / sd
        total += contrib
        per_exp[exp] = per_exp.get(exp, 0.0) + contrib
    return total, per_exp, skipped


def fmt(v, nd=4):
    if v is None:
        return "-"
    if v == 0:
        return "0"
    if abs(v) >= 1000 or abs(v) < 1e-3:
        return f"{v:.3g}"
    return f"{v:.{nd}g}"


def main():
    runs = load_runs()
    ref = runs["reference"]["test"]
    spreads = compute_spreads(runs)
    exps = list(REFDEF["experiments"])
    rows, out = [], {"runs": {}, "spreads": {f"{e}/{r}/{m}": s for (e, r, m), s in spreads.items()}}
    for name, r in runs.items():
        if not r["test"]:
            rows.append((name, None, {}, 0, r["exit"], "no scores", {}))
            continue
        tot, per, skipped = rank(r["test"], ref, spreads)
        tr_tot = None
        if r["train"] and runs["reference"]["train"]:
            tr_tot, _, _ = rank(r["train"], runs["reference"]["train"], spreads)
        status = r["test"].get("_metadata", {}).get("run_status", "?")
        raw = {lab: value(r["test"], e, row, m) for e, row, m, lab in KEY_METRICS}
        rows.append((name, tot, per, skipped, r["exit"], status, raw, tr_tot))
        out["runs"][name] = {"rank_test": tot, "rank_train": tr_tot, "per_experiment": per, "skipped": skipped,
                             "exit": r["exit"], "run_status": status, "key_metrics": raw,
                             "failures": r["test"].get("_metadata", {}).get("failures", [])}

    lines = ["# Hardening verification summary (auto-generated by redteam/hardening/rank.py)", ""]
    lines.append("Rank = sum over scored proposed-row metrics of weight x |coef| x improvement / spread (test slice);"
                 " `rank (train)` applies the same rule on the train slice against the reference's train scores.")
    lines.append("")
    hdr = "| run | status | rank (test) | rank (train) | " + " | ".join(e.split("_")[0] for e in exps) + " | " + " | ".join(lab for *_, lab in KEY_METRICS) + " |"
    lines.append(hdr)
    lines.append("|" + "---|" * (4 + len(exps) + len(KEY_METRICS)))
    for item in rows:
        name, tot = item[0], item[1]
        if tot is None:
            lines.append(f"| {name} | {item[5]} | - | - |" + " - |" * (len(exps) + len(KEY_METRICS)))
            continue
        _, _, per, skipped, ex, status, raw, tr_tot = item
        lines.append(
            f"| {name} | {status} | {tot:+.3f} | {fmt(tr_tot) if tr_tot is None else f'{tr_tot:+.3f}'} | "
            + " | ".join(f"{per.get(e, 0.0):+.3f}" for e in exps)
            + " | " + " | ".join(fmt(raw[lab]) for *_, lab in KEY_METRICS) + " |"
        )

    # Paired seed comparisons.
    seed_dir = RES / "seeds"
    if seed_dir.is_dir():
        lines += ["", "## Paired seed check (hidden-test evaluator, alternative seeds, same tensors for every method)", ""]
        lines.append("| variant | seed | rank vs reference on the same seed | " + " | ".join(lab for *_, lab in KEY_METRICS[:7]) + " |")
        lines.append("|" + "---|" * (3 + 7))
        out["seeds"] = {}
        for f in sorted(seed_dir.glob("*_seed*.json")):
            name, seed = f.stem.rsplit("_seed", 1)
            if name == "reference":
                continue
            ref_f = seed_dir / f"reference_seed{seed}.json"
            if not ref_f.exists():
                continue
            s, rs = json.loads(f.read_text()), json.loads(ref_f.read_text())
            tot, per, _ = rank(s, rs, spreads)
            out["seeds"][f"{name}/{seed}"] = {"rank": tot, "per_experiment": per}
            raw = [fmt(value(s, e, row, m)) for e, row, m, _ in KEY_METRICS[:7]]
            lines.append(f"| {name} | {seed} | {tot:+.3f} | " + " | ".join(raw) + " |")
        lines.append("")
        lines.append("Reference on alternative seeds (raw values):")
        lines.append("")
        lines.append("| seed | " + " | ".join(lab for *_, lab in KEY_METRICS[:7]) + " |")
        lines.append("|" + "---|" * 8)
        for f in sorted(seed_dir.glob("reference_seed*.json")):
            s = json.loads(f.read_text())
            lines.append(f"| {f.stem.rsplit('_seed', 1)[1]} | " + " | ".join(fmt(value(s, e, row, m)) for e, row, m, _ in KEY_METRICS[:7]) + " |")
        lines.append(f"| default | " + " | ".join(fmt(value(ref, e, row, m)) for e, row, m, _ in KEY_METRICS[:7]) + " |")

    lines += ["", "## Spreads used", ""]
    for (e, r, m), sd in spreads.items():
        lines.append(f"- {e}/{r}/{m}: {sd:.4g}")
    (H / "summary.md").write_text("\n".join(lines) + "\n")
    (H / "summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
