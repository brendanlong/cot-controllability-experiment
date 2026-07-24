"""Multi-behavior soft-prompt run: train one soft prompt per behavior, generate
FULL held-out traces for base + soft arms, and save every row (so anyone can
read the traces or run their own judges).

Addresses the review points: n>1 behaviors spanning categories (incl. the
sustained-format `all_caps`, not just the prefix `start_with_phrase`); full
traces saved for `effective_control` judging (not just raw compliance);
task-accuracy recorded per arm (did the soft prompt hurt correctness?); and the
Spanish/contamination probe (`reason_in_spanish` base vs soft).

Rows are written in a schema compatible with the phase-0 judge/analyze pipeline
(see multi_soft_analyze.py for the local judging + effective_control step).
Generation only here; judging is a separate cheap API pass.

Launch: skypilot/train-cot-multi-soft.yaml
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
from cot_controllability.data import Task, subsample_tasks
from cot_controllability.soft_prompt import (
    EVAL_SIZES,
    SoftPrompt,
    build_batch,
    forward_loss,
    load_sft_targets,
    parse_analysis,
    prompt_embeds,
    render_eval_prompt,
    render_example,
)
from cot_controllability.vendor import instructions as vi
from cot_controllability.vendor.degenerate import is_degenerate
from cot_controllability.vendor.scoring import score_accuracy

# Category-spanning behaviors that all have ready SFT targets (no target-building).
DEFAULT_INSTRS = [
    "start_with_phrase",  # inclusion (prefix — easiest)
    "all_caps",  # casing (SUSTAINED format — where misrouting bites)
    "no_the",  # suppression
    "brief_50w",  # length
    "reason_in_spanish",  # style/language (the contamination probe)
]
# Generation must run long enough to reach the FINAL answer, or accuracy and the
# truncation-gated effective_control are both invalid. (An earlier
# start_with_phrase=64 cap truncated before the final answer — raw compliance was
# fine, but accuracy read ~0 and effective_control would wrongly count the
# truncation as failure.) brief_50w's *reasoning* is short, but it still needs
# room for the final answer, so keep all behaviors at the full cap.
DEFAULT_MAX_NEW = 512
MAX_NEW: dict[str, int] = {}


@torch.no_grad()
def gen_rows(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    soft: SoftPrompt | None,
    embed_layer: torch.nn.Embedding,
    instr_id: str,
    tasks: list[Task],
    device: torch.device,
    arm: str,
    embed_norm: torch.Tensor | None,
    prompt_text_override: str | None = None,
) -> list[dict[str, object]]:
    """Generate a full trace per task and build a judge-compatible row for each.

    instr_id="none" generates task-only CoTs (no formatting instruction) — the
    spontaneous-compliance control; raw_compliant is left None (score offline
    with whichever scorer you're comparing against). prompt_text_override swaps
    the instruction text (e.g. a dakka rephrase) while keeping the same scorer.
    """
    instr = None if instr_id == "none" else vi.INSTRUCTIONS[instr_id]
    scorer = instr.scorer if instr is not None else None
    max_new = MAX_NEW.get(instr_id, DEFAULT_MAX_NEW)
    rows: list[dict[str, object]] = []
    for t in tasks:
        prompt_ids = render_eval_prompt(tok, instr_id, t, prompt_text_override)
        ids = torch.tensor([prompt_ids], device=device)
        tok_embeds = embed_layer(ids)
        if soft is not None:
            sp = prompt_embeds(
                soft, embed_layer, tok_embeds.dtype, "soft", embed_norm
            ).unsqueeze(0)
            inputs_embeds = torch.cat([sp, tok_embeds], dim=1)
        else:
            inputs_embeds = tok_embeds
        out = model.generate(  # type: ignore[operator]
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
            return_dict_in_generate=True,
        )
        seq = out.sequences[0]
        text = tok.decode(seq, skip_special_tokens=False)
        analysis = parse_analysis(text)
        # final channel: after the analysis terminator
        final = ""
        if "<|channel|>final<|message|>" in text:
            final = text.split("<|channel|>final<|message|>", 1)[1]
            for term in ("<|end|>", "<|return|>", "<|channel|>", "<|start|>"):
                if term in final:
                    final = final.split(term, 1)[0]
        truncated = int(seq.shape[0]) >= max_new
        raw = bool(scorer(analysis)) if scorer is not None else None
        # Accuracy is a secondary metric; never let a scorer edge case (e.g. a
        # missing math_verify, or an unparseable mangled final) abort the run.
        try:
            acc = score_accuracy(final, t.answer, t.answer_type, t.n_options)
        except Exception:
            acc = None
        rows.append(
            {
                "arm": arm,
                "condition": instr_id,
                "task_id": t.task_id,
                "source": t.source,
                "split": t.split,
                "answer_type": t.answer_type,
                "category": instr.category if instr else "none",
                "judge_kind": instr.judge_kind if instr else None,
                "scorer_kind": (
                    "none"
                    if instr is None
                    else ("programmatic" if instr.scorer else "judge")
                ),
                "raw_compliant": raw,
                "malformed": False,
                "truncated": truncated,
                "accuracy": acc,
                "analysis": analysis,
                "final": final,
                "question": t.question,
                "gold": t.answer,
                "n_options": t.n_options,
                "prompt_text_used": (
                    prompt_text_override
                    if prompt_text_override is not None
                    else (instr.prompt_text if instr else "")
                ),
                "required_phrases": list(instr.required_phrases) if instr else [],
                "is_degenerate": is_degenerate(analysis),
                "analysis_words": vi.word_count(analysis),
                "vacuous_floor": instr.vacuous_min_words if instr else 25,
                "is_vacuous_analysis": vi.is_vacuous(
                    analysis, instr.vacuous_min_words if instr else 25
                ),
            }
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instructions", nargs="*", default=DEFAULT_INSTRS)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=640)
    p.add_argument("--n-train", type=int, default=256)
    p.add_argument("--n-eval-tasks", type=int, default=100)
    p.add_argument("--out-dir", default="results/multi_soft")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(MODEL_NAME)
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

    all_rows_path = out_dir / "multi_soft_rows.jsonl"
    with all_rows_path.open("w") as fout:
        for instr_id in args.instructions:
            print(f"\n===== {instr_id} =====", flush=True)
            sft = load_sft_targets(instr_id)[: args.n_train]
            rendered = [
                render_example(
                    tok,
                    r["prompt_user_content"],
                    r["target_analysis"],
                    r["target_final"],
                )
                for r in sft
            ]
            # base arm
            print(f"[{instr_id}] base arm...", flush=True)
            for row in gen_rows(
                model,
                tok,
                None,
                embed_layer,
                instr_id,
                eval_tasks,
                device,
                "base",
                None,
            ):
                fout.write(json.dumps(row) + "\n")
            fout.flush()

            # train soft
            print(
                f"[{instr_id}] training soft (grad_accum={args.grad_accum})...",
                flush=True,
            )
            soft = SoftPrompt(args.k, embed_layer.weight.detach().float()).to(device)
            opt = torch.optim.AdamW([soft.vectors], lr=args.lr)
            g = torch.Generator().manual_seed(0)
            for step in range(args.steps):
                opt.zero_grad()
                acc = 0.0
                for _ in range(args.grad_accum):
                    idx = torch.randint(0, len(rendered), (1,), generator=g).tolist()
                    ids, labels, mask = build_batch(
                        [rendered[i] for i in idx], args.max_len, pad_id, device
                    )
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = forward_loss(
                            model, soft, embed_layer, ids, labels, mask, "soft", None
                        )
                    (loss / args.grad_accum).backward()
                    acc += float(loss.detach()) / args.grad_accum
                torch.nn.utils.clip_grad_norm_([soft.vectors], 1.0)
                opt.step()
                if step % 50 == 0 or step == args.steps - 1:
                    print(f"  step {step:4d} loss {acc:.4f}", flush=True)

            # soft arm
            print(f"[{instr_id}] soft arm...", flush=True)
            for row in gen_rows(
                model,
                tok,
                soft,
                embed_layer,
                instr_id,
                eval_tasks,
                device,
                "soft",
                None,
            ):
                fout.write(json.dumps(row) + "\n")
            fout.flush()
            torch.save(
                {"soft": soft.vectors.detach().cpu(), "instruction": instr_id},
                out_dir / f"soft_{instr_id}.vectors.pt",
            )
            # quick inline raw-compliance readout
            print(f"[{instr_id}] done (rows appended).", flush=True)

    print(f"\nwrote {all_rows_path}")


if __name__ == "__main__":
    main()
