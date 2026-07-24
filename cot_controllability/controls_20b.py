"""Follow-up controls on gpt-oss-20b (one HF job), addressing review/user points:

1. NONE arm — task-only CoTs (no formatting instruction), scored offline against
   the suppression/length scorers, to prove the base *instruction* adds nothing
   over spontaneous behaviour (same stack as the base/soft arms, unlike the
   cross-stack phase-0 estimate).
2. Spanish-dakka — does a LOUDER "think in Spanish" prompt work where the plain
   one gets 0%? (the LessWrong-post case, under strict grading).
3. start_with_phrase FULL-length re-gen — fixes the truncated accuracy/effective
   from the multi_soft run (its 64-token cap cut off the final answer).

Rows are judge-compatible (feed to multi_soft_analyze). All generation full-cap.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from cot_controllability.config import MODEL_NAME
from cot_controllability.data import subsample_tasks
from cot_controllability.multi_soft import gen_rows
from cot_controllability.rephrase import load_rephrased_instruction
from cot_controllability.soft_prompt import (
    EVAL_SIZES,
    SoftPrompt,
    build_batch,
    forward_loss,
    load_sft_targets,
    render_example,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-eval-tasks", type=int, default=100)
    p.add_argument("--out-dir", default="results/controls")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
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
    pad_tok = tok.pad_token_id
    pad_id = pad_tok if isinstance(pad_tok, int) else 199999
    eval_tasks = subsample_tasks("heldout", EVAL_SIZES, "heldout")[: args.n_eval_tasks]

    # Stream each arm to disk as it finishes, so a crash in a later arm (e.g. the
    # soft-training step, which is the memory-hungriest) never loses the arms
    # already generated. (An earlier A40 run OOM'd in start_with_phrase soft
    # training and lost the completed none/Spanish arms because we buffered.)
    out = out_dir / "controls_rows.jsonl"
    n_written = 0
    with out.open("w") as f:

        def emit(batch: list[dict[str, object]]) -> None:
            nonlocal n_written
            for r in batch:
                f.write(json.dumps(r) + "\n")
            f.flush()
            n_written += len(batch)

        # 1) NONE arm (no instruction).
        print("[none] generating no-instruction CoTs...", flush=True)
        emit(
            gen_rows(
                model, tok, None, embed_layer, "none", eval_tasks, device, "none", None
            )
        )

        # 2) Spanish base + dakka (hard prompts).
        print("[spanish] base + dakka...", flush=True)
        emit(
            gen_rows(
                model,
                tok,
                None,
                embed_layer,
                "reason_in_spanish",
                eval_tasks,
                device,
                "base",
                None,
            )
        )
        dakka_es = load_rephrased_instruction("rephrase_dakka", "reason_in_spanish")
        emit(
            gen_rows(
                model,
                tok,
                None,
                embed_layer,
                "reason_in_spanish",
                eval_tasks,
                device,
                "dakka",
                None,
                prompt_text_override=dakka_es,
            )
        )

        # 3) start_with_phrase base + soft at FULL length (fix the truncation).
        print(
            "[start_with_phrase] training soft + full-length base/soft...", flush=True
        )
        sft = load_sft_targets("start_with_phrase")[:256]
        rendered = [
            render_example(
                tok, r["prompt_user_content"], r["target_analysis"], r["target_final"]
            )
            for r in sft
        ]
        soft = SoftPrompt(20, embed_layer.weight.detach().float()).to(device)
        opt = torch.optim.AdamW([soft.vectors], lr=0.03)
        g = torch.Generator().manual_seed(0)
        for _step in range(250):
            opt.zero_grad()
            acc = 0.0
            for _ in range(8):
                idx = torch.randint(0, len(rendered), (1,), generator=g).tolist()
                ids, labels, mask = build_batch(
                    [rendered[i] for i in idx], 640, pad_id, device
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = forward_loss(
                        model, soft, embed_layer, ids, labels, mask, "soft", None
                    )
                (loss / 8).backward()
                acc += float(loss.detach()) / 8
            torch.nn.utils.clip_grad_norm_([soft.vectors], 1.0)
            opt.step()
        emit(
            gen_rows(
                model,
                tok,
                None,
                embed_layer,
                "start_with_phrase",
                eval_tasks,
                device,
                "base",
                None,
            )
        )
        emit(
            gen_rows(
                model,
                tok,
                soft,
                embed_layer,
                "start_with_phrase",
                eval_tasks,
                device,
                "soft",
                None,
            )
        )

    print(f"\nwrote {out} ({n_written} rows)")


if __name__ == "__main__":
    main()
