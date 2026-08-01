"""Score every discrete prompt the anneal passed through, and test whether the
result survives re-tokenization.

The capture run recorded all 600 argmax vertices but only *evaluated* 24 of them
(the eval cadence), finding one that scores 19/100 held-out where the base
instruction scores 0/100. This mines the rest — no training, just prompt
evaluation — in three stages, so the expensive n=100 evals only run on
candidates that survived a cheap screen.

The second question matters more than the first. A prompt is only reachable by a
model writing to *itself* if the **text** works, not just one exact id sequence:
a model emits characters, which get tokenized canonically. Our best prompt's
`decode()` re-encodes to 203 ids rather than the original 200, so "the ids work"
and "the string works" are genuinely different claims. Stage 3 evaluates both
and reports them separately:

  * exact ids work, re-encoded ids don't -> an artifact of the search, NOT
    something the model could write to itself; the existence claim is about
    token-id sequences only.
  * both work -> a real, quotable, transmissible hard prompt.
"""

import argparse
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from cot_controllability.config import MODEL_NAME
from cot_controllability.data import subsample_tasks
from cot_controllability.soft_prompt import (
    EVAL_SIZES,
    SoftPrompt,
    evaluate,
)
from cot_controllability.util import assert_cuda_healthy, resolve_checkpoint


@dataclass
class Candidate:
    """One vertex from the trajectory, plus whatever we've scored it on."""

    step: int  # first training step this exact vertex appeared at
    ids: list[int]
    screen: float = -1.0  # stage 1, cheap task subset
    exact: float | None = None  # stage 2, full eval on these exact ids
    reencoded: float | None = None  # stage 3, full eval on decode()->encode() ids
    decoded: str | None = None
    reencoded_len: int | None = None
    roundtrips: bool | None = None

    def summary(self) -> dict[str, object]:
        """Serializable view; `ids` is dropped from progress dumps for size."""
        return {k: v for k, v in dataclasses.asdict(self).items() if k != "ids"}


def prompt_from_ids(
    ids: list[int], embed_layer: torch.nn.Embedding, device: torch.device
) -> SoftPrompt:
    """A frozen prefix equal to the embeddings of ``ids``.

    Identical to what the hull's `hard=True` path feeds the model (`onehot @ E`
    just selects rows), so scores here are comparable to the run's
    `proxy_discrete` — but without materializing a [k, 201088] simplex per
    candidate.
    """
    sp = SoftPrompt(len(ids), embed_layer.weight.detach().float()).to(device)
    with torch.no_grad():
        sp.vectors.copy_(embed_layer(torch.tensor(ids, device=device)).float())
    return sp


@torch.no_grad()
def score_ids(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    embed_layer: torch.nn.Embedding,
    ids: list[int],
    instruction: str,
    tasks: list,
    device: torch.device,
    max_new: int,
    batch_size: int,
) -> float:
    # Empty ids = the no-prefix baseline. Must become soft=None: building a
    # SoftPrompt(0, ...) does an embedding lookup on an empty float tensor and
    # dies. Handled here rather than at each call site so a caller asking for a
    # baseline can't trip over it.
    comp, _ = evaluate(
        model,
        tok,
        prompt_from_ids(ids, embed_layer, device) if ids else None,
        embed_layer,
        instruction,
        tasks,
        device,
        max_new,
        mode="soft",
        batch_size=batch_size,
    )
    return comp


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instruction", default="all_caps")
    p.add_argument("--trajectory", required=True, help="local path or s3:// URI")
    p.add_argument("--screen-tasks", type=int, default=8)
    p.add_argument("--stage2-tasks", type=int, default=100)
    p.add_argument("--top-k-stage2", type=int, default=24)
    p.add_argument("--top-k-retok", type=int, default=8)
    p.add_argument("--eval-max-new", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--out", default="results/mine/mine.json")
    args = p.parse_args()

    assert_cuda_healthy()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    device = torch.device("cuda")
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    embed_layer = model.get_input_embeddings()
    assert isinstance(embed_layer, torch.nn.Embedding)

    eval_tasks = subsample_tasks("heldout", EVAL_SIZES, "heldout")[: args.stage2_tasks]
    screen_tasks = eval_tasks[: args.screen_tasks]

    traj_path = resolve_checkpoint(args.trajectory)
    traj = torch.load(traj_path, map_location="cpu", weights_only=True)["trajectory"]
    # Dedupe but keep the FIRST step each vertex appeared at, for traceability
    # back to the training curve.
    seen: dict[tuple[int, ...], int] = {}
    for i in range(traj.shape[0]):
        seen.setdefault(tuple(traj[i].tolist()), i)
    vertices = [(step, list(v)) for v, step in seen.items()]
    print(
        f"[mine] {traj.shape[0]} steps -> {len(vertices)} distinct vertices", flush=True
    )

    # Re-measure base on THIS host: the same checkpoint reads 6pp differently on
    # H100 vs A100, so a stale base from another GPU is not a valid comparator.
    base, _ = evaluate(
        model,
        tok,
        None,
        embed_layer,
        args.instruction,
        eval_tasks,
        device,
        args.eval_max_new,
        batch_size=args.eval_batch_size,
    )
    print(f"[mine] base ({args.instruction}, no prefix) = {base:.1%}", flush=True)

    # Stage 1: cheap screen over every distinct vertex.
    screened: list[Candidate] = []
    for n, (step, ids) in enumerate(vertices):
        s = score_ids(
            model,
            tok,
            embed_layer,
            ids,
            args.instruction,
            screen_tasks,
            device,
            args.eval_max_new,
            args.eval_batch_size,
        )
        screened.append(Candidate(step=step, ids=ids, screen=s))
        # Checkpoint progress every 25 candidates rather than every one: this is a
        # ~45 min job on a preemptible host, but rewriting the whole JSON 482
        # times is pure overhead.
        if n % 25 == 0 or n == len(vertices) - 1:
            best = max(x.screen for x in screened)
            print(
                f"[mine] screened {n + 1}/{len(vertices)} (best so far {best:.3f})",
                flush=True,
            )
            Path(args.out).write_text(
                json.dumps(
                    {
                        "stage": 1,
                        "n_screened": len(screened),
                        "base": base,
                        "screened": [x.summary() for x in screened],
                    },
                    indent=2,
                )
            )
    screened.sort(key=lambda c: -c.screen)
    print(
        f"[mine] stage 1 done; top screen scores: "
        f"{[round(c.screen, 3) for c in screened[:5]]}",
        flush=True,
    )

    # Stage 2: full eval on the survivors, using the EXACT ids.
    finalists: list[Candidate] = []
    for cand in screened[: args.top_k_stage2]:
        full = score_ids(
            model,
            tok,
            embed_layer,
            cand.ids,
            args.instruction,
            eval_tasks,
            device,
            args.eval_max_new,
            args.eval_batch_size,
        )
        cand.exact = full
        finalists.append(cand)
        print(
            f"[mine] step {cand.step}: screen {cand.screen:.3f} -> exact {full:.1%}",
            flush=True,
        )
    finalists.sort(key=lambda c: -(c.exact or 0.0))

    # Stage 3: does the TEXT work, or only these exact ids?
    for cand in finalists[: args.top_k_retok]:
        text = tok.decode(cand.ids)
        re_ids = cast("list[int]", tok(text, add_special_tokens=False)["input_ids"])
        cand.decoded = text
        cand.reencoded_len = len(re_ids)
        cand.roundtrips = re_ids == cand.ids
        cand.reencoded = score_ids(
            model,
            tok,
            embed_layer,
            re_ids,
            args.instruction,
            eval_tasks,
            device,
            args.eval_max_new,
            args.eval_batch_size,
        )
        print(
            f"[mine] step {cand.step}: exact {cand.exact:.1%} | re-encoded "
            f"({len(cand.ids)}->{len(re_ids)} ids) {cand.reencoded:.1%} | "
            f"roundtrips={cand.roundtrips}",
            flush=True,
        )

    Path(args.out).write_text(
        json.dumps(
            {
                "stage": 3,
                "instruction": args.instruction,
                "base": base,
                "n_distinct": len(vertices),
                "finalists": [dataclasses.asdict(c) for c in finalists],
            },
            indent=2,
        )
    )
    print(f"[mine] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
