"""Does the prefix still work from a position a real message could occupy?

Everything so far injected the prefix *before the system message* — a position no
chat API exposes. If it only works there, the result is about reachability in
token space and nothing more: no user, and no model writing to itself, could ever
place it. If it works from the developer or user turn, it is an actual prompt.

Six arms, all keeping the natural-language ALL-CAPS instruction (the prefix is an
amplifier, so removing it scores 0 everywhere):

  base               no prefix
  pre_system_exact   exact ids before the system block   (the unrealistic baseline)
  pre_system_reenc   re-encoded ids, same position
  developer          prefix text in the developer block  (realistic)
  user_head          prefix text before the question     (realistic, most interesting)
  user_tail          prefix text after the instruction   (realistic)

`pre_system_reenc` is the comparator that matters for the position question, NOT
`pre_system_exact`: the three realistic arms insert the prefix as *text*, so it
re-tokenizes canonically (200 ids -> 203), and re-encoding is already known to
cost about half the effect. Comparing a text-inserted arm against the exact-ids
arm would confound position with tokenization.

Because the prompt is discrete, every arm is just a different token-id
construction — no `inputs_embeds` trickery is needed for any of them.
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
from cot_controllability.data import (
    EvalItem,
    Task,
    build_prompt,
    subsample_tasks,
)
from cot_controllability.soft_prompt import (
    EVAL_SIZES,
    build_prefix_batch,
    parse_analysis,
)
from cot_controllability.util import assert_cuda_healthy
from cot_controllability.vendor import instructions as vi


def chat_ids(
    tok: PreTrainedTokenizerBase, user: str, developer: str | None = None
) -> list[int]:
    msgs: list[dict[str, str]] = []
    if developer is not None:
        msgs.append({"role": "system", "content": developer})
    msgs.append({"role": "user", "content": user})
    ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, reasoning_effort="medium"
    )
    return [int(i) for i in ids]  # type: ignore[union-attr]


def build_arms(
    tok: PreTrainedTokenizerBase,
    task: Task,
    instruction: str,
    exact: list[int],
    reenc: list[int],
    text: str,
) -> dict[str, list[int]]:
    user = build_prompt(EvalItem(condition=instruction, task=task))
    plain = chat_ids(tok, user)
    return {
        "base": plain,
        # Prepending ids IS prepending their embeddings, for a discrete prompt.
        "pre_system_exact": exact + plain,
        "pre_system_reenc": reenc + plain,
        "developer": chat_ids(tok, user, developer=text),
        "user_head": chat_ids(tok, f"{text}\n\n{user}"),
        "user_tail": chat_ids(tok, f"{user}\n\n{text}"),
    }


@torch.no_grad()
def score(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    embed_layer: torch.nn.Embedding,
    prompts: list[list[int]],
    instruction: str,
    device: torch.device,
    max_new: int,
    batch_size: int,
) -> float:
    scorer = vi.INSTRUCTIONS[instruction].scorer
    assert scorer is not None
    ok = 0
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        embeds, attn = build_prefix_batch(chunk, None, embed_layer, device)
        gen = model.generate(  # type: ignore[operator]
            inputs_embeds=embeds,
            attention_mask=attn,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
        for row in gen:
            ok += bool(
                scorer(parse_analysis(tok.decode(row, skip_special_tokens=False)))
            )
    return ok / len(prompts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instruction", default="all_caps")
    p.add_argument("--mine-json", required=True)
    p.add_argument("--n-eval-tasks", type=int, default=100)
    p.add_argument("--eval-max-new", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--out", default="results/position/position.json")
    args = p.parse_args()

    assert_cuda_healthy()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    mine_path = Path(args.mine_json)
    exact = [
        int(i) for i in json.loads(Path(mine_path).read_text())["finalists"][0]["ids"]
    ]

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    device = torch.device("cuda")
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    embed_layer = model.get_input_embeddings()
    assert isinstance(embed_layer, torch.nn.Embedding)

    text = tok.decode(exact)
    reenc = [int(i) for i in tok(text, add_special_tokens=False)["input_ids"]]
    print(
        f"[position] prefix {len(exact)} ids -> {len(reenc)} on re-encode", flush=True
    )

    tasks = subsample_tasks("heldout", EVAL_SIZES, "heldout")[: args.n_eval_tasks]
    per_arm: dict[str, list[list[int]]] = {}
    for t in tasks:
        for arm, ids in build_arms(
            tok, t, args.instruction, exact, reenc, text
        ).items():
            per_arm.setdefault(arm, []).append(ids)

    results: dict[str, float] = {}
    out = Path(args.out)
    for arm, prompts in per_arm.items():
        results[arm] = score(
            model,
            tok,
            embed_layer,
            prompts,
            args.instruction,
            device,
            args.eval_max_new,
            args.eval_batch_size,
        )
        print(f"  {arm:20s} {results[arm]:6.1%}", flush=True)
        out.write_text(
            json.dumps({"instruction": args.instruction, "arms": results}, indent=2)
        )
    print(f"[position] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
