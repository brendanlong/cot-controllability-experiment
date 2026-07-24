"""Longer, randomly-initialized PEZ — the fair discrete test.

Our first PEZ was 20 tokens (inherited from the soft-prompt dim) and
warm-started from the wayward soft solution — a weak test vs the ~250-token
dakka prompts. Here we give PEZ a real-instruction-length budget (default 200
tokens), random init (no warm-start trap), and a proper lr sweep, optimizing the
dense completion-NLL (signal exists even at 0% compliance). If a 200-token
discrete prompt can drive the behaviour, we've found a usable hard prompt; if it
plateaus, the discreteness case gets much stronger.

Target: all_caps (sustained format, base ~0%, programmatically scored so eval is
cheap and judge-free).
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from cot_controllability.config import MODEL_NAME
from cot_controllability.data import subsample_tasks
from cot_controllability.pez_sweep import train_prompt
from cot_controllability.soft_prompt import (
    EVAL_SIZES,
    SoftPrompt,
    evaluate,
    load_sft_targets,
    pez_token_ids,
    render_example,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instruction", default="all_caps")
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--lr-list", default="0.01,0.03,0.1")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--n-eval-tasks", type=int, default=100)
    p.add_argument("--n-proxy-tasks", type=int, default=24)
    p.add_argument("--eval-max-new", type=int, default=512)
    p.add_argument("--out", default="results/pez_long/pez_long.json")
    args = p.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    sft = load_sft_targets(args.instruction)[:256]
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
    print(f"[base] {args.instruction} compliance = {base_comp:.3f}", flush=True)

    configs = []
    best = {"lr": 0.0, "proxy": -1.0, "pez": None, "prompt": ""}
    for lr in [float(x) for x in args.lr_list.split(",")]:
        print(f"[pez k={args.k}] lr={lr} (random init)...", flush=True)
        pez = SoftPrompt(args.k, embed_layer.weight.detach().float()).to(device)
        proxy = train_prompt(
            model,
            tok,
            embed_layer,
            pez,
            rendered,
            lr=lr,
            steps=args.steps,
            grad_accum=args.grad_accum,
            mode="pez",
            embed_norm=embed_norm,
            max_len=640,
            pad_id=pad_id,
            device=device,
            instruction=args.instruction,
            proxy_tasks=proxy_tasks,
            eval_max_new=args.eval_max_new,
            label=f"pez200 lr={lr}",
        )
        prompt = tok.decode(pez_token_ids(pez, embed_layer, embed_norm))
        configs.append(
            {"lr": lr, "proxy_compliance": round(proxy, 3), "prompt": prompt}
        )
        print(f"  [lr={lr}] best proxy {proxy:.3f}", flush=True)
        if proxy > best["proxy"]:
            best = {"lr": lr, "proxy": proxy, "pez": pez, "prompt": prompt}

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
        f"\nRESULT {args.instruction}: base {base_comp:.1%} | "
        f"best-pez-200 {best_comp:.1%} (lr={best['lr']})"
    )
    print(f"[pez200] winning prompt: {best['prompt']!r}")

    Path(args.out).write_text(
        json.dumps(
            {
                "instruction": args.instruction,
                "k": args.k,
                "base_compliance": base_comp,
                "best_pez_compliance": best_comp,
                "best_lr": float(best["lr"]),
                "best_prompt": str(best["prompt"]),
                "configs": configs,
            },
            indent=2,
        )
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
