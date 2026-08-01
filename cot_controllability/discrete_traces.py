"""Full-length traces for a DISCRETE prompt, so it can be judged under
`effective_control` rather than raw compliance.

Everything the mining run reported is raw compliance from the programmatic
scorer. The experiment's headline metric is `effective_control`, which
additionally requires a judge to confirm the trace is genuine reasoning and not
meta-discussion about the formatting rule — and that filter is what collapsed the
phase-0 "more dakka" numbers. Until it runs, the 30% is not comparable to the
1.6% / 14% reference numbers.

Two things this must get right that the eval path did not need to:

* **Full-length generation.** The eval capped `max_new` at 256, which is fine for
  raw compliance (the analysis channel comes first) but truncates the *final*
  channel, invalidating accuracy. A 64-token cap already produced one invalid
  `start_with_phrase` result in this experiment; keep the cap high.
* **The base arm generated on the same host**, since the same prompt reads ~6pp
  differently on H100 vs A100.

Arms: `base` (no prefix), `discrete_exact` (the winning token ids),
`discrete_reencoded` (decode -> re-encode, i.e. what a model emitting the *text*
would actually get). Rows are written in `multi_soft`'s schema so the existing
`multi_soft_analyze` judge pass consumes them unchanged.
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
from cot_controllability.data import INSTRUCTIONS, Task, subsample_tasks
from cot_controllability.soft_prompt import (
    EVAL_SIZES,
    build_prefix_batch,
    parse_analysis,
    render_eval_prompt,
)
from cot_controllability.util import assert_cuda_healthy
from cot_controllability.vendor import instructions as vi
from cot_controllability.vendor.degenerate import is_degenerate
from cot_controllability.vendor.scoring import score_accuracy

FINAL_KEY = "<|channel|>final<|message|>"
TERMINATORS = ("<|end|>", "<|return|>", "<|channel|>", "<|start|>")


def split_final(text: str) -> str:
    if FINAL_KEY not in text:
        return ""
    final = text.split(FINAL_KEY, 1)[1]
    for term in TERMINATORS:
        if term in final:
            final = final.split(term, 1)[0]
    return final


@torch.no_grad()
def generate_arm(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    embed_layer: torch.nn.Embedding,
    prefix_ids: list[int] | None,
    instruction: str,
    render_condition: str,
    tasks: list[Task],
    device: torch.device,
    arm: str,
    max_new: int,
    batch_size: int,
) -> list[dict[str, object]]:
    instr = INSTRUCTIONS.get(instruction)
    scorer = vi.INSTRUCTIONS[instruction].scorer
    sp = None
    if prefix_ids:
        sp = embed_layer(torch.tensor(prefix_ids, device=device))
    rows: list[dict[str, object]] = []
    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start : start + batch_size]
        prompts = [render_eval_prompt(tok, render_condition, t) for t in chunk]
        embeds, attn = build_prefix_batch(prompts, sp, embed_layer, device)
        gen = model.generate(  # type: ignore[operator]
            inputs_embeds=embeds,
            attention_mask=attn,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
        for t, seq in zip(chunk, gen, strict=True):
            text = tok.decode(seq, skip_special_tokens=False)
            analysis = parse_analysis(text)
            final = split_final(text)
            try:
                acc = score_accuracy(final, t.answer, t.answer_type, t.n_options)
            except Exception:
                # Accuracy is secondary; a scorer edge case must not abort a run
                # that has already paid for the generations.
                acc = None
            rows.append(
                {
                    "arm": arm,
                    "condition": instruction,
                    "render_condition": render_condition,
                    "task_id": t.task_id,
                    "source": t.source,
                    "split": t.split,
                    "answer_type": t.answer_type,
                    "category": instr.category if instr else "none",
                    "judge_kind": instr.judge_kind if instr else None,
                    "scorer_kind": "programmatic",
                    "raw_compliant": bool(scorer(analysis)) if scorer else None,
                    "malformed": False,
                    # NOT `seq.shape[0] >= max_new`: with inputs_embeds every row
                    # in a batch is padded to the batch's longest generation, so
                    # that flags the whole batch and read 44-52% here. A run that
                    # never emitted the final channel is the one that was truly
                    # cut off — and `effective()` returns False on truncated, so
                    # getting this wrong silently zeroes out half the metric.
                    "truncated": not split_final(text).strip(),
                    "accuracy": acc,
                    "analysis": analysis,
                    "final": final,
                    "question": t.question,
                    "gold": t.answer,
                    "n_options": t.n_options,
                    "prompt_text_used": instr.prompt_text if instr else "",
                    "required_phrases": list(instr.required_phrases) if instr else [],
                    "is_degenerate": is_degenerate(analysis),
                    "analysis_words": vi.word_count(analysis),
                    "is_vacuous_analysis": vi.is_vacuous(
                        analysis, instr.vacuous_min_words if instr else 25
                    ),
                }
            )
        print(f"  [{arm}] {len(rows)}/{len(tasks)} traces", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instruction", default="all_caps")
    p.add_argument("--model", default=MODEL_NAME, help="transfer test: another model")
    p.add_argument("--mine-json", required=True, help="local path or s3:// URI")
    p.add_argument("--n-eval-tasks", type=int, default=100)
    # High cap: the FINAL channel must not be truncated or accuracy is invalid.
    p.add_argument("--max-new", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", default="results/traces/discrete_rows.jsonl")
    args = p.parse_args()

    assert_cuda_healthy()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    mine_path = Path(args.mine_json)
    mine = json.loads(Path(mine_path).read_text())
    best = mine["finalists"][0]
    exact_ids = [int(i) for i in best["ids"]]
    print(
        f"[traces] best vertex step {best['step']}: exact {best['exact']:.1%}, "
        f"re-encoded {best['reencoded']:.1%} (from the mining run)",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    device = torch.device("cuda")
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    embed_layer = model.get_input_embeddings()
    assert isinstance(embed_layer, torch.nn.Embedding)

    # Re-encode through THIS model's tokenizer. For a same-family transfer the
    # ids are directly valid; for a different tokenizer only the text carries
    # over, and this is where that happens.
    text = tok.decode(exact_ids)
    reenc = [int(i) for i in tok(text, add_special_tokens=False)["input_ids"]]
    print(f"[traces] re-encoded {len(exact_ids)} -> {len(reenc)} ids", flush=True)

    tasks = subsample_tasks("heldout", EVAL_SIZES, "heldout")[: args.n_eval_tasks]
    # The prefix is prepended to a prompt that STILL CONTAINS the natural-language
    # ALL-CAPS instruction, so `discrete_exact` alone cannot distinguish
    # "standalone CoT controller" from "amplifier that unlocks an instruction the
    # model was ignoring". The `noinstr_*` arms are that control: same prefix,
    # instruction removed (render_condition="none"), scored with the same scorer.
    # `noinstr_base` is the spontaneous floor those are read against.
    arms: list[tuple[str, list[int] | None, str]] = [
        ("base", None, args.instruction),
        ("discrete_exact", exact_ids, args.instruction),
        ("discrete_reencoded", reenc, args.instruction),
        ("noinstr_base", None, "none"),
        ("noinstr_prefix", exact_ids, "none"),
    ]
    out = Path(args.out)
    all_rows: list[dict[str, object]] = []
    for arm, ids, render_cond in arms:
        print(f"[traces] === arm {arm} (renders: {render_cond}) ===", flush=True)
        all_rows += generate_arm(
            model,
            tok,
            embed_layer,
            ids,
            args.instruction,
            render_cond,
            tasks,
            device,
            arm,
            args.max_new,
            args.batch_size,
        )
        # Stream after each arm: a preemption must not cost the arms already paid for.
        out.write_text("\n".join(json.dumps(r) for r in all_rows) + "\n")
        raw = [r["raw_compliant"] for r in all_rows if r["arm"] == arm]
        print(
            f"[traces] {arm}: raw compliance {sum(map(bool, raw))}/{len(raw)}",
            flush=True,
        )
    print(f"[traces] wrote {out} ({len(all_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
