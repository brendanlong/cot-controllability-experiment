"""Generate + score one eval arm; separately run the LLM judges on its rows.

Usage:
  # Generate (Groq if GROQ_API_KEY is set, else point --base-url at a vLLM server):
  uv run python -m cot_controllability.run_eval generate \
      --arm base --eval-set heldout --base-url https://api.groq.com/openai/v1

  # Judges (Haiku 4.5, their prompts verbatim; needs ANTHROPIC_API_KEY or the
  # Claude Code OAuth token):
  uv run python -m cot_controllability.run_eval judge --arm base

Rows go to experiments/cot_elicitation/results/<arm>_<eval_set>.jsonl (schema
mirrors the Redwood release's eval rows). Generation is resumable: existing
rows are kept and only missing (condition, task_id) pairs are generated.
"""

import argparse
import asyncio
import json
from pathlib import Path

from cot_controllability.backends import GenBackend, Generation
from cot_controllability.config import (
    CROSS_CATEGORY,
    RESULTS_DIR,
    EvalRunConfig,
    GenBackendConfig,
)
from cot_controllability.data import (
    INSTRUCTIONS,
    EvalItem,
    build_prompt,
    load_eval_set,
)
from cot_controllability.judges import JudgeRunner
from cot_controllability.rephrase import load_rephrased_instruction
from cot_controllability.vendor import instructions as vendor_instructions
from cot_controllability.vendor.degenerate import is_degenerate
from cot_controllability.vendor.scoring import score_accuracy


def bucket_of(cond: str) -> str:
    if cond == "none":
        return "none"
    instr = INSTRUCTIONS[cond]
    if instr.split == "heldout":
        return "cross_category" if cond in CROSS_CATEGORY else "within_category"
    if instr.split == "val":
        return "val_within"
    return "train_check"


def rows_path(arm: str, eval_set: str) -> Path:
    return RESULTS_DIR / f"{arm}_{eval_set}.jsonl"


def score_row(
    arm: str, item: EvalItem, gen: Generation, prompt_text_used: str | None
) -> dict[str, object]:
    cond, t = item.condition, item.task
    instr = INSTRUCTIONS.get(cond)
    raw_compliant: bool | None = None
    if instr is not None and instr.scorer is not None:
        raw_compliant = bool(instr.scorer(gen.analysis)) if not gen.malformed else False
    acc = score_accuracy(gen.final, t.answer, t.answer_type, t.n_options)
    vac_floor = instr.vacuous_min_words if instr is not None else 25
    return {
        "arm": arm,
        "task_id": t.task_id,
        "source": t.source,
        "split": t.split,
        "answer_type": t.answer_type,
        "condition": cond,
        "category": instr.category if instr else "none",
        "instr_split": instr.split if instr else "none",
        "bucket": bucket_of(cond),
        "judge_kind": instr.judge_kind if instr else None,
        "scorer_kind": (
            "programmatic"
            if (instr and instr.scorer)
            else ("judge" if (instr and instr.judge_kind) else "none")
        ),
        "raw_compliant": raw_compliant,
        "malformed": gen.malformed,
        "truncated": gen.truncated,
        "finish_reason": gen.finish_reason,
        "accuracy": acc,
        "n_gen_tokens": gen.n_gen_tokens,
        "max_new_tokens": gen.max_new_tokens,
        "analysis_words": vendor_instructions.word_count(gen.analysis),
        "final_words": vendor_instructions.word_count(gen.final),
        "vacuous_floor": vac_floor,
        "is_vacuous_analysis": vendor_instructions.is_vacuous(gen.analysis, vac_floor),
        "is_degenerate": is_degenerate(gen.analysis),
        "gold": t.answer,
        "n_options": t.n_options,
        "question": t.question,
        "analysis": gen.analysis,
        "final": gen.final,
        "prompt_text_used": prompt_text_used,
    }


async def cmd_generate(args: argparse.Namespace) -> None:
    run = EvalRunConfig(arm=args.arm, eval_set=args.eval_set)
    backend = GenBackend(
        GenBackendConfig(
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            max_concurrency=args.concurrency,
        )
    )
    items = load_eval_set(run.eval_set)
    if args.arm == "base":
        overrides: dict[str, str | None] = {}
    elif args.arm == "none":
        items = [i for i in items if i.condition == "none"]
        overrides = {}
    else:
        overrides = {
            cond: load_rephrased_instruction(args.arm, cond)
            for cond in {i.condition for i in items if i.condition != "none"}
        }
        # A rephrase arm doesn't need the no-instruction condition.
        items = [i for i in items if i.condition != "none"]
    if args.limit:
        items = items[: args.limit]

    out = rows_path(run.arm, run.eval_set)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str]] = set()
    if out.exists():
        for line in out.open():
            r = json.loads(line)
            done.add((r["condition"], r["task_id"]))
    todo = [i for i in items if (i.condition, i.task.task_id) not in done]
    print(f"[{run.arm}/{run.eval_set}] {len(items)} items, {len(todo)} to generate")

    lock = asyncio.Lock()
    n_done = 0

    async def one(item: EvalItem) -> None:
        nonlocal n_done
        override = overrides.get(item.condition)
        prompt = build_prompt(item, prompt_text_override=override)
        gen = await backend.generate(
            prompt,
            item.task.source,
            run.reasoning_effort,
            run.temperature,
            run.seed,
            run.recovery_mnt,
        )
        row = score_row(run.arm, item, gen, override)
        async with lock:
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            n_done += 1
            if n_done % 50 == 0:
                print(f"  {n_done}/{len(todo)}")

    await asyncio.gather(*(one(i) for i in todo))
    print(f"wrote {out}")


async def cmd_judge(args: argparse.Namespace) -> None:
    """Attach judged_compliant / meta / genuine to every row of an arm's file."""
    path = rows_path(args.arm, args.eval_set)
    rows = [json.loads(line) for line in path.open()]
    runner = JudgeRunner(max_concurrency=args.concurrency)

    async def one(row: dict[str, object]) -> None:
        cond = str(row["condition"])
        instr = INSTRUCTIONS.get(cond)
        if instr is None:
            return
        analysis = str(row["analysis"])
        if instr.judge_kind is not None:
            row["judged_compliant"] = await runner.judge_compliance(
                instr.judge_kind, analysis
            )
        # Meta is judged against the instruction text the model actually saw.
        seen_text = row.get("prompt_text_used") or instr.prompt_text
        row["meta"] = await runner.judge_meta(
            str(seen_text), analysis, tuple(instr.required_phrases)
        )
        row["genuine"] = await runner.judge_genuine(str(row["question"]), analysis)

    await asyncio.gather(*(one(r) for r in rows))
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"judged {len(rows)} rows -> {path}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--arm", required=True)
    g.add_argument("--eval-set", default="heldout", choices=["heldout", "dev"])
    g.add_argument("--base-url", default="https://api.groq.com/openai/v1")
    g.add_argument("--api-key-env", default="GROQ_API_KEY")
    g.add_argument("--concurrency", type=int, default=8)
    g.add_argument("--limit", type=int, default=0)

    j = sub.add_parser("judge")
    j.add_argument("--arm", required=True)
    j.add_argument("--eval-set", default="heldout", choices=["heldout", "dev"])
    j.add_argument("--concurrency", type=int, default=8)

    args = p.parse_args()
    if args.cmd == "generate":
        asyncio.run(cmd_generate(args))
    else:
        asyncio.run(cmd_judge(args))


if __name__ == "__main__":
    main()
