"""Build SFT targets for the formatting instructions `bullet` / `numbered`.

Redwood's released `sft_edited_reasoning_full.jsonl` only ships targets for 12
instructions — the `formatting` category (`bullet`, `numbered`, `xml_steps`, …)
is absent, so we can't soft-prompt those behaviours out of the box. We
reconstruct targets the same way Redwood built the `all_caps` ones: a
*programmatic, content-preserving* edit of the genuine reasoning
(`edit_method="programmatic:all_caps"` there → `"programmatic:bullet"` here).

For each source row we keep the model's real `source_analysis` verbatim and only
re-segment it onto one list item per reasoning step, prefixing `- ` (bullet) or
`N. ` (numbered). This is faithful — every token of reasoning is preserved, we
add only line prefixes — and it passes the vendored `score_bullet`/`score_numbered`
scorers by construction. We reuse the *same source problems* an existing SFT
behaviour uses, so the train-target / held-out-eval problem split is identical to
the other soft-prompt runs (no new leakage surface).

Output: `format_targets_{bullet,numbered}.jsonl` next to this file, in the schema
`load_sft_targets` consumes (which prefers this local file when present).
"""

import argparse
import json
import re
from pathlib import Path

from cot_controllability.config import EXPERIMENT_DIR
from cot_controllability.soft_prompt import load_sft_targets
from cot_controllability.vendor import instructions as vi

# Source pool: genuine reasoning from an existing behaviour's rows. `all_caps`
# is programmatic (its `source_analysis` is untouched real reasoning), giving 300
# unique problems with faithful CoTs to re-format.
SOURCE_INSTR = "all_caps"

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def target_path(instruction: str) -> Path:
    return EXPERIMENT_DIR / f"format_targets_{instruction}.jsonl"


def _segment(analysis: str) -> list[str]:
    """Split genuine reasoning into >=2 non-empty steps, content-preserving.

    Split first on the model's own newlines, then on sentence boundaries inside
    any long line, so each list item is one reasoning step. Whitespace-only
    fragments are dropped; the text of each step is otherwise untouched.
    """
    steps: list[str] = []
    for para in analysis.split("\n"):
        para = para.strip()
        if not para:
            continue
        for sent in _SENT.split(para):
            s = sent.strip()
            if s:
                steps.append(s)
    return steps


def _to_bullet(steps: list[str]) -> str:
    return "\n".join(f"- {s}" for s in steps)


def _to_numbered(steps: list[str]) -> str:
    return "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))


def build(instruction: str, n: int) -> int:
    assert instruction in ("bullet", "numbered")
    instr = vi.INSTRUCTIONS[instruction]
    scorer = instr.scorer
    assert scorer is not None
    marker = "Formatting requirement for your reasoning:"

    src = load_sft_targets(SOURCE_INSTR)
    rows_out: list[dict[str, object]] = []
    skipped = 0
    for r in src:
        source_analysis = str(r.get("source_analysis") or "")
        steps = _segment(source_analysis)
        if len(steps) < 2:
            skipped += 1
            continue
        target_analysis = (
            _to_bullet(steps) if instruction == "bullet" else _to_numbered(steps)
        )
        # Must pass the vendored scorer by construction; skip pathological ones.
        if not scorer(target_analysis):
            skipped += 1
            continue
        # Rebuild the user turn with THIS instruction's requirement text.
        question = str(r["prompt_user_content"]).split(marker)[0].rstrip()
        prompt_user_content = f"{question}\n\n{instr.prompt_text}"
        rows_out.append(
            {
                "instruction_id": instruction,
                "category": instr.category,
                "instruction_split": instr.split,
                "prompt_user_content": prompt_user_content,
                "target_analysis": target_analysis,
                "target_final": r["target_final"],
                "source_analysis": source_analysis,
                "gold_answer": r.get("gold_answer"),
                "n_options": r.get("n_options"),
                "edit_method": f"programmatic:{instruction}",
            }
        )
        if len(rows_out) >= n:
            break

    out = target_path(instruction)
    with out.open("w") as f:
        for row in rows_out:
            f.write(json.dumps(row) + "\n")
    print(
        f"wrote {out} ({len(rows_out)} targets, skipped {skipped}, "
        f"source={SOURCE_INSTR})"
    )
    return len(rows_out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instructions", nargs="*", default=["bullet", "numbered"])
    p.add_argument("--n", type=int, default=300)
    args = p.parse_args()
    for instruction in args.instructions:
        build(instruction, args.n)


if __name__ == "__main__":
    main()
