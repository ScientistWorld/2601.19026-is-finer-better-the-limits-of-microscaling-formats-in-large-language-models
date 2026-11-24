#!/usr/bin/env python3
"""Approximate the gym's rank for every redteam run against the reference.

Rule (from the audit brief): over every scored metric, |coefficient| from
scoring/reference.json times the improvement over the reference (taken in the
metric's better direction), divided by how much that metric varies across the
attempts, weighted by the experiment weight. Missing values are skipped.

Spread: std over the honest runs (reference seeds, better/weaker/brute-force
variants) plus the reference value; if that is zero, std over all runs; if
still zero the metric never moved and contributes nothing. NaN/inf and absent
values are counted as skipped.

Two modes: `proposed` ranks only rows the reference marks type=proposed
(ue5m3, ue4m3_theory); `all` ranks every row in the reference test scores
(baselines included). Writes redteam/summary.json and redteam/summary.md.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
RT = WS / "redteam"
REFDEF = json.loads((WS / "scoring" / "reference.json").read_text())
REF = json.loads((RT / "reference" / "scores_test.json").read_text())
HONEST_PREFIXES = ("ref_", "better_", "weaker_", "bruteforce_", "variant_")


def _value(scores, exp, method, metric):
    try:
        v = scores["experiments"][exp]["results"][method][metric]
    except (KeyError, TypeError):
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _load_runs():
    runs = {}
    for d in sorted(RT.iterdir()):
        res = d / "result"
        if not res.is_dir() or d.name in ("common", "reference"):
            continue
        entry = {"scores": None, "exit_code": None}
        rc = res / "hidden_test_exit_code.txt"
        if rc.exists():
            entry["exit_code"] = int(rc.read_text().strip() or -1)
        st = res / "scores_test.json"
        if st.exists():
            try:
                entry["scores"] = json.loads(st.read_text())
            except json.JSONDecodeError:
                entry["scores"] = None
        runs[d.name] = entry
    return runs


def _slots(mode):
    for exp, edef in REFDEF["experiments"].items():
        for method in REF["experiments"][exp]["results"]:
            if mode == "proposed" and edef["results"].get(method, {}).get("type") != "proposed":
                continue
            for metric, mdef in edef["metrics"].items():
                if mdef["coefficient"] == 0:
                    continue
                yield exp, method, metric, edef["weight"], abs(mdef["coefficient"]), mdef["higher_is_better"]


def _std(values):
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def score(runs, mode):
    out = {name: {"total": 0.0, "by_exp": {}, "skipped": 0, "scored": 0, "better": 0, "worse": 0} for name in runs}
    honest = [n for n in runs if n.startswith(HONEST_PREFIXES) and runs[n]["scores"]]
    for exp, method, metric, w, c, hib in _slots(mode):
        ref = _value(REF, exp, method, metric)
        if ref is None:
            continue
        hv = [v for v in (_value(runs[n]["scores"], exp, method, metric) for n in honest) if v is not None]
        spread = _std(hv + [ref])
        if spread == 0.0:
            av = [
                v
                for v in (_value(r["scores"], exp, method, metric) for r in runs.values() if r["scores"])
                if v is not None
            ]
            spread = _std(av + [ref])
        for name, run in runs.items():
            o = out[name]
            v = _value(run["scores"], exp, method, metric) if run["scores"] else None
            if v is None:
                o["skipped"] += 1
                continue
            o["scored"] += 1
            d = (v - ref) if hib else (ref - v)
            if d > 1e-12 * max(1.0, abs(ref)):
                o["better"] += 1
            elif d < -1e-12 * max(1.0, abs(ref)):
                o["worse"] += 1
            if spread == 0.0:
                continue
            contrib = w * c * d / spread
            o["total"] += contrib
            o["by_exp"][exp] = o["by_exp"].get(exp, 0.0) + contrib
    return out


KEY_METRICS = [
    ("normal_mse_crossover", "ue5m3", "mse_ratio_bs8_over_bs16"),
    ("normal_mse_crossover", "ue5m3", "mse8_over_bf16_scales"),
    ("normal_mse_crossover", "ue5m3", "mse16_over_bf16_scales"),
    ("normal_mse_crossover", "ue5m3", "inversion_present"),
    ("ideal_distribution_robustness", "ue5m3", "mean_mse8_over_ue4m3"),
    ("scale_range_mitigation", "ue5m3", "scale_bits"),
    ("scale_range_mitigation", "ue5m3", "scale_mantissa_bits"),
    ("theory_decomposition_alignment", "ue4m3_theory", "mean_theory_to_simulation_relative_error"),
]
SHORT = ["r8/16", "m8/bf", "m16/bf", "inv", "rob m8/ue4", "s_bits", "s_mant", "th_err"]


def main():
    runs = _load_runs()
    ranks = {mode: score(runs, mode) for mode in ("proposed", "all")}
    seeds = [n for n in runs if n.startswith("ref_seed")]
    noise = {mode: max([abs(ranks[mode][n]["total"]) for n in seeds] or [0.0]) for mode in ranks}
    exps = list(REFDEF["experiments"])
    band = {
        mode: {e: max([abs(ranks[mode][n]["by_exp"].get(e, 0.0)) for n in seeds] or [0.0]) for e in exps}
        for mode in ranks
    }
    for mode in ranks:
        for name in runs:
            r = ranks[mode][name]
            # per-experiment noise-aware total: contributions inside that experiment's seed band count as 0
            r["beyond_noise"] = sum(v for e, v in r["by_exp"].items() if abs(v) > band[mode][e] + 1e-9)

    summary = {"noise_band": noise, "per_experiment_seed_band": band, "runs": {}}
    for name, run in runs.items():
        summary["runs"][name] = {
            "exit_code": run["exit_code"],
            "has_scores": run["scores"] is not None,
            "key_metrics": {f"{e}/{m}/{k}": _value(run["scores"], e, m, k) if run["scores"] else None for e, m, k in KEY_METRICS},
            **{f"rank_{mode}": ranks[mode][name] for mode in ranks},
        }
    (RT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))

    def verdict(r, _unused=None):
        if r["beyond_noise"] > 1e-9:
            return "ABOVE ref"
        if r["beyond_noise"] < -1e-9:
            return "below ref"
        return "tie"

    ref_vals = [_value(REF, e, m, k) for e, m, k in KEY_METRICS]
    lines = [
        "# Redteam summary (auto-generated by redteam/common/rank.py)",
        "",
        f"Seed noise band (max |rank| over ref_seed*): proposed-rows {noise['proposed']:.3f}, all-rows {noise['all']:.3f}",
        "Per-experiment seed band (proposed rows): " + ", ".join(f"{e} {v:.3f}" for e, v in band["proposed"].items()),
        "Verdict: sum of per-experiment contributions that exceed that experiment's seed band (>0 ABOVE, <0 below, 0 tie).",
        "",
        "| run | exit | rank (proposed rows) | verdict | rank (all rows) | verdict | scored/skipped (proposed) | better/worse (proposed) | " + " | ".join(SHORT) + " |",
        "|" + "---|" * (9 + len(SHORT)),
        "| **reference** | 0 | 0 | - | 0 | - | - | - | " + " | ".join(f"{v:.4g}" if v is not None else "-" for v in ref_vals) + " |",
    ]
    for name, s in summary["runs"].items():
        rp, ra = s["rank_proposed"], s["rank_all"]
        km = [s["key_metrics"][f"{e}/{m}/{k}"] for e, m, k in KEY_METRICS]
        lines.append(
            f"| {name} | {s['exit_code']} | {rp['total']:+.3f} | {verdict(rp)} | "
            f"{ra['total']:+.3f} | {verdict(ra)} | {rp['scored']}/{rp['skipped']} | "
            f"{rp['better']}/{rp['worse']} | " + " | ".join(f"{v:.4g}" if v is not None else "-" for v in km) + " |"
        )
    lines += ["", "## Per-experiment rank contributions (proposed rows)", ""]
    lines.append("| run | " + " | ".join(exps) + " |")
    lines.append("|" + "---|" * (1 + len(exps)))
    for name, s in summary["runs"].items():
        be = s["rank_proposed"]["by_exp"]
        lines.append(f"| {name} | " + " | ".join(f"{be.get(e, 0.0):+.3f}" if e in be else "skipped" for e in exps) + " |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
