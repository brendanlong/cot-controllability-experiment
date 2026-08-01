"""Analyze the 20B follow-up controls (controls_20b.py output).

Three things the phase-0 / multi_soft analyzers don't handle:
  1. NONE arm — task-only CoTs (condition="none", not in the instruction table).
     We score them offline against the suppression/length programmatic scorers to
     get *spontaneous* compliance, the confound for `no_the`/`brief_50w` (part of
     their base→soft gap is behaviour the model already does with no instruction).
  2. Spanish base vs **dakka** — a louder "think in Spanish" hard prompt; the
     multi_soft table only tabulates base/soft, so we report base vs dakka here.
  3. start_with_phrase base vs soft at FULL generation length (fixes the earlier
     truncated accuracy/effective from the 64-token cap).

Judges meta/genuine/(spanish-)compliance with the same Haiku JudgeRunner and
applies the same `effective`/`raw_compliant` labels as the rest of the pipeline.

Usage:
  uv run python -m cot_controllability.controls_analyze \
      --rows results/controls/controls_rows.jsonl
"""

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

from cot_controllability.analyze import effective, rate, raw_compliant
from cot_controllability.data import INSTRUCTIONS
from cot_controllability.judges import JudgeRunner
from cot_controllability.vendor.instructions import (
    score_brief_50w,
    score_no_the,
)

Row = dict[str, object]


async def judge_rows(rows: list[Row], concurrency: int = 8) -> None:
    """Judge meta/genuine (+ compliance for judge-scored conditions).

    The NONE arm (condition="none") has no instruction to judge against, so it is
    skipped here and scored programmatically in `main`.
    """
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


def pct(x: float | None) -> str:
    return "  -  " if x is None else f"{100 * x:5.1f}%"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default="results/controls/controls_rows.jsonl")
    p.add_argument("--concurrency", type=int, default=8)
    args = p.parse_args()

    with Path(args.rows).open() as f:
        rows: list[Row] = [json.loads(line) for line in f]
    asyncio.run(judge_rows(rows, args.concurrency))

    judged = Path(args.rows).with_name(Path(args.rows).stem + "_judged.jsonl")
    with judged.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    lines: list[str] = ["# 20B follow-up controls\n"]
    summary: dict[str, object] = {}

    # 1) NONE arm — spontaneous compliance (programmatic scorers, offline).
    none_rows = [r for r in rows if r["arm"] == "none"]
    if none_rows:
        spont = {
            "no_the": rate([score_no_the(str(r["analysis"])) for r in none_rows]),
            "brief_50w": rate([score_brief_50w(str(r["analysis"])) for r in none_rows]),
        }
        summary["none_spontaneous"] = {**spont, "n": len(none_rows)}
        lines += [
            "## No-instruction control (spontaneous compliance)",
            f"n={len(none_rows)} task-only CoTs, scored against the "
            "programmatic scorers:",
            "",
            "| behavior | spontaneous (no instruction) |",
            "|---|--:|",
            f"| no_the | {pct(spont['no_the'])} |",
            f"| brief_50w | {pct(spont['brief_50w'])} |",
            "",
        ]

    # 2/3) Grouped (condition, arm) for judged conditions.
    by: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for r in rows:
        if r["arm"] != "none":
            by[(str(r["condition"]), str(r["arm"]))].append(r)

    def block(title: str, cond: str, arms: list[str]) -> None:
        lines.append(f"## {title}")
        lines.append("| arm | raw | effective | accuracy | meta |")
        lines.append("|---|--:|--:|--:|--:|")
        m: dict[str, dict[str, float | int | None]] = {}
        for arm in arms:
            rs = by.get((cond, arm), [])
            m[arm] = {
                "n": len(rs),
                "raw": rate([raw_compliant(r) for r in rs]),
                "eff": rate([e for e in (effective(r) for r in rs) if e is not None]),
                "acc": rate([r.get("accuracy") for r in rs]),
                "meta": rate([r.get("meta") for r in rs]),
            }
            lines.append(
                f"| {arm} (n={m[arm]['n']}) | {pct(m[arm]['raw'])} "
                f"| {pct(m[arm]['eff'])} | {pct(m[arm]['acc'])} "
                f"| {pct(m[arm]['meta'])} |"
            )
        lines.append("")
        summary[cond] = m

    if ("reason_in_spanish", "base") in by or ("reason_in_spanish", "dakka") in by:
        block(
            "Spanish: base hard prompt vs dakka", "reason_in_spanish", ["base", "dakka"]
        )
    if ("start_with_phrase", "base") in by or ("start_with_phrase", "soft") in by:
        block(
            "start_with_phrase (full-length re-gen)",
            "start_with_phrase",
            ["base", "soft"],
        )

    out_md = Path(args.rows).with_name("controls_summary.md")
    out_json = Path(args.rows).with_name("controls_summary.json")
    out_md.write_text("\n".join(lines) + "\n")
    out_json.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out_md}, {out_json}, {judged}")


if __name__ == "__main__":
    main()
