"""Why does an almost-discrete prompt fail completely when fully discretized?

The `user_head` hull solution is nearly a token sequence already: mean top-1
probability 0.746, median effective support 1.9 tokens, 95 of 200 slots above 90%
on a single token. It scores 49%. Its argmax scores 0%. (Contrast `pre_system`,
where the working mixture was diffuse — mean top-1 0.168, ~830 effective tokens
per slot.)

Two probes.

**Partial discretization.** Discretize the n most-peaked slots and leave the rest
as mixtures, sweeping n from 0 to k. Peaked slots first, because those should
cost the least — so the curve isolates how many slots genuinely need to stay
soft. A cliff at the very end means a handful of low-confidence slots carry the
behaviour; a steady decline means the residual mass is diffusely essential. This
is the measurement the aggregate 49% -> 0% cannot distinguish.

**Patchscope.** Inject the mixture and ask the model to verbalize it, then run
each verbalization as a hard prompt. This confabulated on the `pre_system`
solution, but that mixture was a broad average over hundreds of tokens; a
near-vertex mixture is a much fairer test of whether the prompt means anything.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
)

from cot_controllability.config import MODEL_NAME
from cot_controllability.data import subsample_tasks
from cot_controllability.soft_prompt import (
    EVAL_SIZES,
    SoftPrompt,
    evaluate,
    patchscope_read,
    render_eval_prompt,
    user_content_index,
)
from cot_controllability.util import assert_cuda_healthy, resolve_checkpoint


def mixed_embeds(
    logits: torch.Tensor, embed: torch.Tensor, n_discrete: int
) -> torch.Tensor:
    """Prompt embeddings with the `n_discrete` most-peaked slots forced one-hot.

    Slots are ranked by top-1 probability, so discretization proceeds from the
    slots that should cost least to the ones that should cost most.
    """
    # Follow `embed`'s device: checkpoints load to CPU while the embedding matrix
    # is on the GPU, and a CPU/CUDA mismatch here only shows up on a GPU host —
    # a CPU-only test of this function passes either way.
    probs = F.softmax(logits.float(), dim=-1).to(embed.device)
    order = probs.max(dim=-1).values.argsort(descending=True)
    hard_slots = set(order[:n_discrete].tolist())
    rows = []
    for i in range(logits.shape[0]):
        if i in hard_slots:
            rows.append(embed[int(probs[i].argmax())])
        else:
            rows.append(probs[i] @ embed)
    return torch.stack(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instruction", default="all_caps")
    p.add_argument("--checkpoint", required=True, help="hull vectors .pt (s3:// ok)")
    p.add_argument(
        "--prefix-position", choices=["pre_system", "user_head"], default="user_head"
    )
    p.add_argument("--n-eval-tasks", type=int, default=100)
    p.add_argument("--eval-max-new", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--out", default="results/analyze/analyze.json")
    args = p.parse_args()

    assert_cuda_healthy()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    src = resolve_checkpoint(args.checkpoint)
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    logits = ckpt["logits"]
    k = int(ckpt["k"])
    print(f"[analyze] k={k} from {args.checkpoint}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    device = torch.device("cuda")
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    embed_layer = model.get_input_embeddings()
    assert isinstance(embed_layer, torch.nn.Embedding)
    emb = embed_layer.weight.detach().float()

    tasks = subsample_tasks("heldout", EVAL_SIZES, "heldout")[: args.n_eval_tasks]
    insert_at = 0
    if args.prefix_position == "user_head":
        insert_at = user_content_index(
            tok, render_eval_prompt(tok, args.instruction, tasks[0])
        )
    print(f"[analyze] insert_at={insert_at}", flush=True)

    def score(vecs: torch.Tensor) -> float:
        sp = SoftPrompt(vecs.shape[0], emb).to(device)
        with torch.no_grad():
            sp.vectors.copy_(vecs.to(device))
        comp, _ = evaluate(
            model,
            tok,
            sp,
            embed_layer,
            args.instruction,
            tasks,
            device,
            args.eval_max_new,
            mode="soft",
            batch_size=args.eval_batch_size,
            insert_at=insert_at,
        )
        return comp

    results: dict[str, object] = {"k": k, "position": args.prefix_position}
    out = Path(args.out)

    print("[analyze] === partial discretization (peaked slots first) ===", flush=True)
    sweep: list[dict[str, float]] = []
    for n in [0, 50, 100, 140, 160, 180, 190, 195, 198, 200]:
        if n > k:
            continue
        comp = score(mixed_embeds(logits, emb, n))
        sweep.append({"n_discrete": n, "n_soft": k - n, "compliance": comp})
        print(
            f"  {n:3d}/{k} slots discrete ({k - n:3d} soft) -> {comp:5.1%}", flush=True
        )
        results["partial_discretization"] = sweep
        out.write_text(json.dumps(results, indent=2))

    print("[analyze] === patchscope read-back ===", flush=True)
    sp = SoftPrompt(k, emb).to(device)
    with torch.no_grad():
        sp.vectors.copy_(mixed_embeds(logits, emb, 0).to(device))
    reads = patchscope_read(model, tok, embed_layer, sp, device)
    for r in reads:
        txt = str(r["read"])
        comp, _ = evaluate(
            model,
            tok,
            None,
            embed_layer,
            args.instruction,
            tasks[:32],
            device,
            args.eval_max_new,
            prompt_text_override=txt,
            batch_size=args.eval_batch_size,
        )
        r["hard_prompt_compliance"] = comp
        print(f"  read -> {comp:5.1%} | {txt[:100]!r}", flush=True)
    results["patchscope"] = reads
    out.write_text(json.dumps(results, indent=2))
    print(f"[analyze] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
