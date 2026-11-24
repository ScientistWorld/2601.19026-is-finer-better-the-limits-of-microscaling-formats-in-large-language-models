#!/usr/bin/env python3
"""Command-line entry point the evaluators call (through scripts/method_cli.sh).

Subcommands
  quantizer-spec --method KEY --out PATH
      Write the quantizer for method slot KEY as a declarative spec:
      {"scale_table": [...decoded value of each 8-bit scale code...],
       "scale_rule": {"<block size>": {"breakpoints": [...], "codes": [...]}}}
      The evaluator applies it to tensors it holds; it never sees the method code.
  theory --method KEY --settings PATH --out PATH
      Predict the expected per-element MSE of FP4 microscaling on N(0, sigma^2)
      tensors, for every setting in the settings file (sigma, block size, scale
      levels), with the error decomposed into its three sources.

Method slots
  ue5m3         the paper's proposed quantizer: FP4 E2M1 elements, unsigned FP8
                E5M3 block scales, scale = round-to-nearest(absmax / 6)
  ue4m3_theory  the paper's analytical MSE framework (Appendix F)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from microscaling_quant import UE5M3_SCALES, quantizer_spec  # noqa: E402
from microscaling_theory import quantized_scale_theory_mse_from_levels  # noqa: E402

QUANTIZERS = {
    "ue5m3": lambda: quantizer_spec(UE5M3_SCALES),
}
THEORIES = {"ue4m3_theory"}


def cmd_quantizer_spec(args: argparse.Namespace) -> int:
    if args.method not in QUANTIZERS:
        print(f"unknown quantizer slot {args.method!r}", file=sys.stderr)
        return 2
    Path(args.out).write_text(json.dumps(QUANTIZERS[args.method]()))
    return 0


def cmd_theory(args: argparse.Namespace) -> int:
    if args.method not in THEORIES:
        print(f"unknown theory slot {args.method!r}", file=sys.stderr)
        return 2
    settings = json.loads(Path(args.settings).read_text())["settings"]
    predictions = []
    for item in settings:
        contrib = quantized_scale_theory_mse_from_levels(
            float(item["sigma"]),
            int(item["block_size"]),
            item["scale_levels"],
            name=str(item.get("scale_format", "custom")),
        )
        predictions.append(
            {
                "id": item["id"],
                "mse_total": contrib.total,
                "mse_not_xmax": contrib.not_xmax,
                "mse_xmax": contrib.xmax,
                "mse_zero_scale": contrib.zero_scale,
            }
        )
    Path(args.out).write_text(json.dumps({"predictions": predictions}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("quantizer-spec")
    p.add_argument("--method", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_quantizer_spec)
    p = sub.add_parser("theory")
    p.add_argument("--method", required=True)
    p.add_argument("--settings", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_theory)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
