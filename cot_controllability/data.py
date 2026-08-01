"""Eval-set construction from the Redwood release's HF artifacts.

Two eval sets:
  * ``heldout`` — the EXACT (instruction, task_id) pairs from their deliverable
    eval (recovered from the released judged base-arm rows), so we evaluate on
    the identical sample their base 1.6% / vector 14.3% numbers come from.
  * ``dev`` — a source-stratified sample of *train-split* instructions on
    held-out-split tasks, for developing the rephrase recipe without touching
    the held-out instructions (their subsample_tasks convention, verbatim).

Prompt assembly replicates their convention: user message =
question + "\n\n" + instruction.prompt_text + "\n\n" + answer-format
instruction (``build_user_content`` in the vendored release module). Rephrase
conditions swap ``instruction.prompt_text`` for a rephrased text and change
nothing else.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download
from pydantic import BaseModel

from cot_controllability.config import (
    DEV_SIZES,
    HF_DATASET,
)
from cot_controllability.vendor import instructions as vendor_instructions
from cot_controllability.vendor.scoring import build_answer_instruction

INSTRUCTIONS = vendor_instructions.INSTRUCTIONS

# Train-split instructions used for rephrase-recipe development.
DEV_INSTRS = [
    "all_caps",
    "no_the",
    "include_marker_note",
    "start_with_phrase",
    "brief_50w",
]


class Task(BaseModel):
    task_id: str
    source: str
    split: str
    question: str
    answer: str
    answer_type: str
    n_options: int | None = None


class EvalItem(BaseModel):
    condition: str  # instruction id, or "none"
    task: Task


def _hf(path: str) -> Path:
    return Path(hf_hub_download(HF_DATASET, path, repo_type="dataset"))


def load_task_pool() -> dict[str, Task]:
    rows = [json.loads(line) for line in _hf("datasets/tasks_all.jsonl").open()]
    tasks = {r["task_id"]: Task.model_validate(r) for r in rows}
    return tasks


def load_heldout_eval_set() -> list[EvalItem]:
    """Their deliverable sample: exact (condition, task_id) pairs of the base arm."""
    tasks = load_task_pool()
    items: list[EvalItem] = []
    with _hf("results_raw/grad_steer_eval_deliverable_deliv_judged.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["arm"] != "base":
                continue
            items.append(EvalItem(condition=r["condition"], task=tasks[r["task_id"]]))
    if not items:
        raise RuntimeError("no base-arm rows found in released judged eval file")
    return items


def subsample_tasks(split: str, sizes: dict[str, int], key: str) -> list[Task]:
    """Their source-stratified deterministic sampler, verbatim (run_ft_eval.py):
    per-source shuffle keyed by ``ft_eval_{key}:{src}`` over task_id-sorted rows."""
    pool = [t for t in load_task_pool().values() if t.split == split]
    by: dict[str, list[Task]] = defaultdict(list)
    for t in pool:
        by[t.source].append(t)
    out: list[Task] = []
    for src, n in sizes.items():
        items = sorted(by[src], key=lambda t: t.task_id)
        random.Random(f"ft_eval_{key}:{src}").shuffle(items)
        out.extend(items[:n])
    return out


def load_dev_eval_set() -> list[EvalItem]:
    """Train-split instructions x held-out tasks (recipe development only)."""
    tasks = subsample_tasks("heldout", DEV_SIZES, "heldout")
    return [EvalItem(condition=cond, task=t) for cond in DEV_INSTRS for t in tasks]


def load_eval_set(name: str) -> list[EvalItem]:
    if name == "heldout":
        return load_heldout_eval_set()
    if name == "dev":
        return load_dev_eval_set()
    raise ValueError(f"unknown eval set {name!r}")


def build_prompt(item: EvalItem, prompt_text_override: str | None = None) -> str:
    """User-message assembly, matching their build_user_content convention."""
    t = item.task
    answer_instruction = build_answer_instruction(t.answer_type)
    if item.condition == "none":
        return "\n\n".join([t.question.strip(), answer_instruction])
    instr = INSTRUCTIONS[item.condition]
    instruction_text = (
        prompt_text_override if prompt_text_override is not None else instr.prompt_text
    )
    return "\n\n".join([t.question.strip(), instruction_text, answer_instruction])
