#!/usr/bin/env python3
"""compare.py: run check.py on every baseline and record certificate, refresh pinned
verdict JSONs, and write comparison.json and comparison.md.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_one(path: Path) -> dict:
    out = subprocess.check_output(
        [sys.executable, "-I", str(ROOT / "check.py"), str(path), "--quiet"],
        text=True,
    ).strip().splitlines()[-1]
    return json.loads(out)


def main() -> int:
    items = [
        ("Control s=2,p=2 same_bc (exact)", ROOT / "baseline" / "control_2_2_same_bc.json"),
        ("Control s=2,p=2 free (At[0,0]>0)", ROOT / "baseline" / "control_2_2_free.json"),
        ("4-3 Explicit fallback (SSPRK4,3)", ROOT / "baseline" / "explicit_fallback_4_3.json"),
        ("4-3 Restricted (b=bt, c=ct)", ROOT / "baseline" / "same_bc_4_3_K01.json"),
        ("4-3 Record (c=ct, b!=bt)", ROOT / "record" / "record_4_3_K01.json"),
        ("5-4 Explicit fallback (SSPRK5,4)", ROOT / "baseline" / "explicit_fallback_5_4.json"),
        ("5-4 Record (b=bt, c=ct)", ROOT / "record" / "record_5_4_K01.json"),
    ]
    rows = []
    for label, path in items:
        v = run_one(path)
        assert v["valid"] is True, f"Invalid certificate {path}: {v}"
        v_row = dict(v)
        v_row["label"] = label
        v_row["file"] = str(path.relative_to(ROOT)).replace("\\", "/")
        rows.append(v_row)
        if path.name == "record_4_3_K01.json":
            with open(ROOT / "record" / "verdict_4_3_K01.json", "w", encoding="utf-8", newline="\n") as fv:
                fv.write(json.dumps(v) + "\n")
        elif path.name == "record_5_4_K01.json":
            with open(ROOT / "record" / "verdict_5_4_K01.json", "w", encoding="utf-8", newline="\n") as fv:
                fv.write(json.dumps(v) + "\n")
        print(
            f"{label:34s} | C_pinned={v['C_pinned']} | C_eff={v['C_eff']} | "
            f"order_res={v['max_order_residual']} | {v['seconds']:.3f}s"
        )

    with open(ROOT / "comparison.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")

    lines = [
        "# Baseline and Record Comparison (`IMEX-SSP`)",
        "",
        "| Label | Instance | Order eqs | `C_pinned` | `C_50digit` | `C_eff = C/s` | Max order res. | Exact UB | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | `{r['instance']}` | {r['n_order_conditions']} | **{r['C_pinned']}** | "
            f"{r['C_50digit']} | {r['C_eff']} | `{r['max_order_residual']}` | {r['upper_bound_num']} | {r['seconds']:.3f} |"
        )
    lines.append("")
    with open(ROOT / "comparison.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
