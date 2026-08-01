"""One-job PEZ hyperparameter sweep for a single instruction.

Amortizes the ~10-min model load across the whole sweep, and selects configs on
a cheap phrase-compliance proxy (short generation) instead of a full 100-task
eval per config. Sequence:

  1. Train the SOFT prompt (gives the ~90% target AND a warm-start — self-
     contained, no dependency on saved vectors).
  2. Sweep PEZ (straight-through to real tokens) over lr, WARM-STARTED from the
     soft solution. This is the strongest discreteness test: if PEZ cannot hold
     compliance even starting AT the working soft solution while snapping to
     real tokens, that is strong evidence for a discreteness (not fluency)
     barrier.
  3. Full-eval the best config.

Speed trick: ``start_with_phrase`` compliance only needs the CoT *prefix*, so
short generation (--eval-max-new ~48) makes sequential eval fast — no risky
batched-generation-with-padding code needed. (Behaviours needing the full trace,
e.g. bullet, will want real batching; not yet.)

Runs on a GPU box with the model available; launch via
skypilot/train-cot-pez-sweep.yaml.
"""

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from cot_controllability.config import MODEL_NAME
from cot_controllability.data import Task, subsample_tasks
from cot_controllability.soft_prompt import (
    EVAL_SIZES,
    SoftPrompt,
    build_batch,
    evaluate,
    forward_loss,
    load_sft_targets,
    pez_token_ids,
    render_example,
)


@dataclass
class SweepResult:
    instruction: str
    k: int
    base_compliance: float
    soft_compliance: float
    best_lr: float
    best_pez_compliance: float
    best_pez_prompt: str
    configs: list[dict[str, object]] = field(default_factory=list)


def train_prompt(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    embed_layer: torch.nn.Embedding,
    soft: SoftPrompt,
    rendered: list[tuple[list[int], int]],
    *,
    lr: float,
    steps: int,
    grad_accum: int,
    mode: str,
    embed_norm: torch.Tensor | None,
    max_len: int,
    pad_id: int,
    device: torch.device,
    instruction: str,
    proxy_tasks: list[Task],
    eval_max_new: int,
    label: str,
) -> float:
    """Train one prompt in-place; return best proxy compliance seen."""
    opt = torch.optim.AdamW([soft.vectors], lr=lr)
    g = torch.Generator().manual_seed(0)
    best_proxy = 0.0
    for step in range(steps):
        opt.zero_grad()
        acc = 0.0
        for _ in range(grad_accum):
            idx = torch.randint(0, len(rendered), (1,), generator=g).tolist()
            ids, labels, mask = build_batch(
                [rendered[i] for i in idx], max_len, pad_id, device
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = forward_loss(
                    model, soft, embed_layer, ids, labels, mask, mode, embed_norm
                )
            (loss / grad_accum).backward()
            acc += float(loss.detach()) / grad_accum
        torch.nn.utils.clip_grad_norm_([soft.vectors], 1.0)
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            pc, _ = evaluate(
                model,
                tok,
                soft,
                embed_layer,
                instruction,
                proxy_tasks,
                device,
                max_new=eval_max_new,
                mode=mode,
                embed_norm=embed_norm,
            )
            best_proxy = max(best_proxy, pc)
            print(f"    [{label}] step {step:4d} loss {acc:.3f} proxy {pc:.3f}")
    return best_proxy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instruction", default="start_with_phrase")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--soft-steps", type=int, default=250)
    p.add_argument("--soft-lr", type=float, default=0.03)
    p.add_argument("--pez-steps", type=int, default=200)
    p.add_argument("--lr-list", default="0.001,0.003,0.01")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=640)
    p.add_argument("--n-train", type=int, default=256)
    p.add_argument("--n-eval-tasks", type=int, default=100)
    p.add_argument("--n-proxy-tasks", type=int, default=24)
    p.add_argument("--eval-max-new", type=int, default=48)
    p.add_argument("--out", default="pez_sweep_result.json")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    sft = load_sft_targets(args.instruction)[: args.n_train]
    rendered = [
        render_example(
            tok, r["prompt_user_content"], r["target_analysis"], r["target_final"]
        )
        for r in sft
    ]

    device = torch.device("cuda")
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    embed_layer = model.get_input_embeddings()
    assert isinstance(embed_layer, torch.nn.Embedding)
    embed_norm = F.normalize(embed_layer.weight.float(), dim=-1)

    pad_tok = tok.pad_token_id
    pad_id = pad_tok if isinstance(pad_tok, int) else 199999
    eval_tasks = subsample_tasks("heldout", EVAL_SIZES, "heldout")[: args.n_eval_tasks]
    proxy_tasks = eval_tasks[: args.n_proxy_tasks]
    common = dict(
        max_len=args.max_len,
        pad_id=pad_id,
        device=device,
        instruction=args.instruction,
        proxy_tasks=proxy_tasks,
        eval_max_new=args.eval_max_new,
        grad_accum=args.grad_accum,
    )

    base_comp, _ = evaluate(
        model,
        tok,
        None,
        embed_layer,
        args.instruction,
        eval_tasks,
        device,
        max_new=args.eval_max_new,
    )
    print(f"[base] compliance = {base_comp:.3f}")

    # 1) soft prompt (target + warm-start).
    print("[soft] training...")
    soft = SoftPrompt(args.k, embed_layer.weight.detach().float()).to(device)
    train_prompt(
        model,
        tok,
        embed_layer,
        soft,
        rendered,
        lr=args.soft_lr,
        steps=args.soft_steps,
        mode="soft",
        embed_norm=None,
        label="soft",
        **common,
    )
    soft_comp, _ = evaluate(
        model,
        tok,
        soft,
        embed_layer,
        args.instruction,
        eval_tasks,
        device,
        max_new=args.eval_max_new,
        mode="soft",
    )
    print(f"[soft] compliance = {soft_comp:.3f}")

    # 2) PEZ sweep, warm-started from the soft solution.
    lrs = [float(x) for x in args.lr_list.split(",")]
    configs: list[dict[str, object]] = []
    best = {"lr": 0.0, "proxy": -1.0, "pez": None, "prompt": ""}
    for lr in lrs:
        print(f"[pez] lr={lr} (warm-started from soft)...")
        pez = SoftPrompt(args.k, embed_layer.weight.detach().float()).to(device)
        pez.vectors.data.copy_(soft.vectors.data)  # warm start
        proxy = train_prompt(
            model,
            tok,
            embed_layer,
            pez,
            rendered,
            lr=lr,
            steps=args.pez_steps,
            mode="pez",
            embed_norm=embed_norm,
            label=f"pez lr={lr}",
            **common,
        )
        prompt = tok.decode(pez_token_ids(pez, embed_layer, embed_norm))
        configs.append(
            {"lr": lr, "proxy_compliance": round(proxy, 3), "prompt": prompt}
        )
        print(f"  [pez lr={lr}] best proxy {proxy:.3f} | prompt {prompt!r}")
        if proxy > best["proxy"]:
            best = {"lr": lr, "proxy": proxy, "pez": pez, "prompt": prompt}

    # 3) full eval of the winner.
    best_comp = 0.0
    if best["pez"] is not None:
        best_comp, _ = evaluate(
            model,
            tok,
            best["pez"],
            embed_layer,
            args.instruction,
            eval_tasks,
            device,
            max_new=args.eval_max_new,
            mode="pez",
            embed_norm=embed_norm,
        )
    print(
        f"\nRESULT base {base_comp:.1%} | soft {soft_comp:.1%} | "
        f"best-pez {best_comp:.1%} (lr={best['lr']})"
    )
    print(f"[pez] winning hard prompt: {best['prompt']!r}")

    res = SweepResult(
        instruction=args.instruction,
        k=args.k,
        base_compliance=base_comp,
        soft_compliance=soft_comp,
        best_lr=float(best["lr"]),
        best_pez_compliance=best_comp,
        best_pez_prompt=str(best["prompt"]),
        configs=configs,
    )
    Path(args.out).write_text(json.dumps(asdict(res), indent=2))
    torch.save(
        {"soft": soft.vectors.detach().cpu(), "instruction": args.instruction},
        Path(args.out).with_suffix(".vectors.pt"),
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
