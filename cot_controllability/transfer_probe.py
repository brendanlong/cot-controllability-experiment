"""Does the `all_caps` prefix generalize, and does it work the way the steering
vector does?

Two probes that share a model load.

**Transfer.** The prefix was optimized for one behaviour. If it also unlocks
`bullet`, `no_the`, etc., it is a general "obey your reasoning-format
instruction" switch and a much stronger result; if it is `all_caps`-only it is
narrow. Each behaviour keeps its own natural-language instruction and its own
scorer — we are asking whether the prefix amplifies *whatever* format
instruction is present.

**Mechanism.** Redwood's finding for their steering vector is that it mostly
boosts attention to the format-specifier tokens. Our prefix does nothing when
the instruction is removed (0/100), i.e. it is an amplifier — which predicts the
same mechanism. This measures attention mass landing on the instruction span,
with and without the prefix, from the position generation starts at. A rise is
evidence the two interventions work the same way from opposite directions
(activation-space vs token-space).

Attention needs `attn_implementation="eager"`; the fused kernels do not return
weights.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from cot_controllability.config import MODEL_NAME
from cot_controllability.data import INSTRUCTIONS, subsample_tasks
from cot_controllability.mine_trajectory import score_ids
from cot_controllability.soft_prompt import (
    EVAL_SIZES,
    build_prefix_batch,
    render_eval_prompt,
)
from cot_controllability.util import assert_cuda_healthy
from cot_controllability.vendor import instructions as vi


def find_span(
    tok: PreTrainedTokenizerBase, prompt_ids: list[int], needle_text: str
) -> tuple[int, int] | None:
    """Token span of `needle_text` inside `prompt_ids`, as [start, end).

    Matching on TEXT, not on token ids. Tokenizing the instruction standalone
    yields a different id sequence than the same characters embedded in the
    prompt (BPE merges across the preceding newlines), so an id-subsequence
    search finds nothing — verified: 0/20 prompts matched that way, which would
    have silently produced an empty attention probe rather than an error.
    """
    pieces = [tok.decode([i]) for i in prompt_ids]
    start = "".join(pieces).find(needle_text)
    if start < 0:
        return None
    end = start + len(needle_text)
    pos, lo, hi = 0, None, None
    for idx, piece in enumerate(pieces):
        nxt = pos + len(piece)
        if lo is None and nxt > start:
            lo = idx
        if nxt >= end:
            hi = idx + 1
            break
        pos = nxt
    return (lo, hi) if lo is not None and hi is not None else None


@torch.no_grad()
def attention_to_instruction(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    embed_layer: torch.nn.Embedding,
    prefix_ids: list[int] | None,
    instruction: str,
    tasks: list,
    device: torch.device,
) -> dict[str, float] | None:
    """Attention on the instruction span from the last position, averaged over
    layers, heads and tasks. Returns three numbers per condition.

    The naive metric (share / (span_len/total)) is WORTHLESS here: adding a
    200-token prefix shrinks the `span_len/total` chance baseline and inflates
    the ratio even when nothing changes. Measured directly — it predicted a
    2.21x rise against an observed 2.17x, i.e. the entire "effect" was the
    normalization.

    So report instead:
      * `raw` — share of ALL attention mass on the span (prefix competes for it)
      * `prefix_mass` — how much the prefix absorbs, which `raw` alone confounds
      * `within_prompt` — share renormalized over the ORIGINAL prompt positions
        only. This is the one that answers "does the prefix make the model
        attend relatively more to the instruction?", because it is not affected
        by the prefix lengthening the sequence.
    """
    needle_text = INSTRUCTIONS[instruction].prompt_text
    sp = embed_layer(torch.tensor(prefix_ids, device=device)) if prefix_ids else None
    raw: list[float] = []
    pmass: list[float] = []
    within: list[float] = []
    totals: list[int] = []
    for task in tasks:
        prompt = render_eval_prompt(tok, instruction, task)
        span = find_span(tok, prompt, needle_text)
        if span is None:  # tokenization boundary mismatch; skip rather than guess
            continue
        embeds, attn_mask = build_prefix_batch([prompt], sp, embed_layer, device)
        out = model(
            inputs_embeds=embeds, attention_mask=attn_mask, output_attentions=True
        )
        k = 0 if sp is None else sp.shape[0]
        lo, hi = span[0] + k, span[1] + k
        total = embeds.shape[1]
        # attentions: tuple[layer] of [batch, heads, q, kv]; take the last query.
        per_layer = [a[0, :, -1, :].float().mean(0) for a in out.attentions]
        att = torch.stack(per_layer).mean(0)  # [kv]
        share = att[lo:hi].sum().item()
        prefix_mass = att[:k].sum().item() if k else 0.0
        prompt_mass = att[k:].sum().item()
        raw.append(share)
        pmass.append(prefix_mass)
        within.append(share / prompt_mass if prompt_mass > 0 else 0.0)
        totals.append(total)
    if not raw:
        return None
    n = len(raw)
    return {
        "n": n,
        "raw": sum(raw) / n,
        "prefix_mass": sum(pmass) / n,
        "within_prompt": sum(within) / n,
        "mean_total_positions": sum(totals) / n,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mine-json", required=True)
    p.add_argument(
        "--instructions",
        default="all_caps,bullet,numbered,no_the,brief_50w,reason_in_spanish",
    )
    p.add_argument("--n-eval-tasks", type=int, default=100)
    p.add_argument("--n-attn-tasks", type=int, default=25)
    p.add_argument("--eval-max-new", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument(
        "--skip-transfer",
        action="store_true",
        help="only run the attention probe (transfer results already collected)",
    )
    p.add_argument("--out", default="results/transfer/transfer.json")
    args = p.parse_args()

    assert_cuda_healthy()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    mine_path = Path(args.mine_json)
    ids = [
        int(i) for i in json.loads(Path(mine_path).read_text())["finalists"][0]["ids"]
    ]

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    device = torch.device("cuda")
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()
    embed_layer = model.get_input_embeddings()
    assert isinstance(embed_layer, torch.nn.Embedding)

    results: dict[str, object] = {
        "prefix_len": len(ids),
        "transfer": {},
        "attention": {},
    }
    out = Path(args.out)

    print("=== transfer: does the all_caps prefix unlock other behaviours? ===")
    for instruction in [] if args.skip_transfer else args.instructions.split(","):
        # `evaluate` asserts a programmatic scorer, so judge-scored behaviours
        # (reason_in_spanish) cannot be screened this way — skip loudly rather
        # than crash after the transfer results are already computed.
        if vi.INSTRUCTIONS[instruction].scorer is None:
            print(f"  {instruction:20s} SKIPPED (judge-scored, no programmatic scorer)")
            results["transfer"][instruction] = "skipped: judge-scored"  # type: ignore[index]
            continue
        tasks = subsample_tasks("heldout", EVAL_SIZES, "heldout")[: args.n_eval_tasks]
        base = score_ids(
            model,
            tok,
            embed_layer,
            [],
            instruction,
            tasks,
            device,
            args.eval_max_new,
            args.eval_batch_size,
        )
        with_prefix = score_ids(
            model,
            tok,
            embed_layer,
            ids,
            instruction,
            tasks,
            device,
            args.eval_max_new,
            args.eval_batch_size,
        )
        results["transfer"][instruction] = {"base": base, "prefix": with_prefix}  # type: ignore[index]
        print(
            f"  {instruction:20s} base {base:5.1%} -> prefix {with_prefix:5.1%}",
            flush=True,
        )
        out.write_text(json.dumps(results, indent=2))

    print("\n=== mechanism: attention on the instruction span ===")
    tasks = subsample_tasks("heldout", EVAL_SIZES, "heldout")[: args.n_attn_tasks]
    for label, pre in (("no_prefix", None), ("with_prefix", ids)):
        r = attention_to_instruction(
            model, tok, embed_layer, pre, "all_caps", tasks, device
        )
        results["attention"][label] = r  # type: ignore[index]
        if r:
            print(
                f"  {label:12s} raw {r['raw']:.4f} | prefix absorbs "
                f"{r['prefix_mass']:.4f} | WITHIN-PROMPT {r['within_prompt']:.4f}",
                flush=True,
            )
        else:
            print(f"  {label}: n/a", flush=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
