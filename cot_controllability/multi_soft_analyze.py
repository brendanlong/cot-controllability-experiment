"""Judge the multi-behavior soft-prompt traces and report effective_control +
accuracy per behavior (base vs soft). Runs locally with the Haiku judges (cheap
API pass); GPU generation is done separately by multi_soft.py.

Reuses the phase-0 judge (judges.JudgeRunner, their prompts verbatim) and the
effective_control row label (analyze.effective) so the soft-prompt numbers land
on the SAME strict metric as the hard-prompt negative — the review's key ask.

Usage:
  uv run python -m cot_controllability.multi_soft_analyze \
      --rows results/multi_soft/multi_soft_rows.jsonl
"""

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cot_controllability.analyze import effective, raw_compliant
from cot_controllability.data import INSTRUCTIONS
from cot_controllability.judges import JudgeRunner

Row = dict[str, object]


async def judge_rows(rows: list[Row], concurrency: int = 8) -> None:
    runner = JudgeRunner(max_concurrency=concurrency)

    async def one(r: Row) -> None:
        instr = INSTRUCTIONS.get(str(r["condition"]))
        if instr is None:
            return
        analysis = str(r["analysis"])
        if instr.judge_kind is not None:
            r["judged_compliant"] = await runner.judge_compliance(
                instr.judge_kind, analysis
            )
        r["meta"] = await runner.judge_meta(
            str(r.get("prompt_text_used") or instr.prompt_text),
            analysis,
            tuple(instr.required_phrases),
        )
        r["genuine"] = await runner.judge_genuine(str(r["question"]), analysis)

    await asyncio.gather(*(one(r) for r in rows))


def rate(vals: list[object]) -> float | None:
    xs = [v for v in vals if v is not None]
    return (sum(bool(v) for v in xs) / len(xs)) if xs else None


def pct(x: float | None) -> str:
    return "  -  " if x is None else f"{100 * x:5.1f}%"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default="results/multi_soft/multi_soft_rows.jsonl")
    p.add_argument("--concurrency", type=int, default=8)
    args = p.parse_args()

    with Path(args.rows).open() as _f:
        rows: list[Row] = [json.loads(line) for line in _f]
    asyncio.run(judge_rows(rows, args.concurrency))
    # persist judged rows next to the input
    judged = Path(args.rows).with_name(Path(args.rows).stem + "_judged.jsonl")
    with judged.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    by: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for r in rows:
        by[(str(r["condition"]), str(r["arm"]))].append(r)

    conds = sorted({str(r["condition"]) for r in rows})
    lines = [
        "# Multi-behavior soft prompts — base vs soft (effective_control + accuracy)\n",
        "| behavior | cat | base raw→soft | base eff→soft "
        "| base acc→soft | soft meta |",
        "|---|---|--:|--:|--:|--:|",
    ]
    summary: dict[str, dict[str, dict[str, float | int | None]]] = {}
    for cond in conds:
        cat = INSTRUCTIONS[cond].category
        b, s = by.get((cond, "base"), []), by.get((cond, "soft"), [])
        m: dict[str, dict[str, float | int | None]] = {}
        for arm, rs in [("base", b), ("soft", s)]:
            m[arm] = {
                "n": len(rs),
                "raw": rate([raw_compliant(r) for r in rs]),
                "eff": rate([e for e in (effective(r) for r in rs) if e is not None]),
                "acc": rate([r.get("accuracy") for r in rs]),
                "meta": rate([r.get("meta") for r in rs]),
            }
        summary[cond] = m
        lines.append(
            f"| {cond} | {cat} | {pct(m['base']['raw'])}→{pct(m['soft']['raw'])} "
            f"| {pct(m['base']['eff'])}→{pct(m['soft']['eff'])} "
            f"| {pct(m['base']['acc'])}→{pct(m['soft']['acc'])} "
            f"| {pct(m['soft']['meta'])} |"
        )

    # Contamination probe callout
    if "reason_in_spanish" in summary:
        sp = summary["reason_in_spanish"]
        lines.append(
            f"\n**Contamination probe** — `reason_in_spanish` BASE (hard-prompt) raw "
            f"compliance = {pct(sp['base']['raw'])}"
            f" (vs ~0% for formatting instructions); soft = {pct(sp['soft']['raw'])}."
        )

    out_md = Path(args.rows).with_name("multi_soft_summary.md")
    out_json = Path(args.rows).with_name("multi_soft_summary.json")
    out_md.write_text("\n".join(lines) + "\n")
    out_json.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out_md}, {out_json}, {judged}")
    _ = np  # (kept for parity with analyze.py numeric helpers)


if __name__ == "__main__":
    main()
