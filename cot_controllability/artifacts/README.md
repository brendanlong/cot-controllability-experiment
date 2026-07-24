# cot_elicitation — shareable artifacts

Everything needed to inspect what prompts we found and how they scored. **No
custom model weights** — the base model is the public `openai/gpt-oss-20b`; our
only trained objects are k=20 soft-prompt vectors (tiny).

## In this repo (public)

- **`../rephrased_instructions.json`** — the exact "more dakka" prompts: the
  original instruction rewritten by Opus 4.8 under four intensities
  (`rephrase_pedantic`, `rephrase_dakka`, `rephrase_example`, `rephrase_direct`)
  for every evaluated instruction. This is the literal text fed to the model.
- **`soft_start_with_phrase.vectors.pt`** — the trained soft prompt for
  `start_with_phrase` (the one that gets 0% → ~100%). `torch.load(...)`
  → `{"soft": Tensor[20, 2880], "instruction": ...}`. Decode its nearest tokens
  with `soft_prompt.nearest_tokens` (needs the model's embedding matrix).
- **`pez_sweep_start_with_phrase.json`** — the tuned PEZ sweep result
  (base/soft/best-PEZ compliance per lr + the decoded PEZ token string).
- **`../results/soft_prompt_start_with_phrase.json`** — a soft-prompt run's
  metrics + 3 sample complying traces (`soft_samples`) so you can see the
  actual CoTs ("Let me work through this. …").
- **`../results/summary_*.{json,md}`** — all phase-0 metrics (base / rephrase
  arms) with per-instruction and aggregate compliance + CIs.

## Full raw traces (public HF dataset)

Every generated CoT — the base + rephrase (hard-prompt) arms, the soft-prompt
arms, the controls, and the trained soft-prompt vectors — is published as a
public Hugging Face dataset,
[brendanlong/cot-controllability-gpt-oss-20b](https://huggingface.co/datasets/brendanlong/cot-controllability-gpt-oss-20b):
one JSON row per (instruction, task) with the full analysis/final text and all
scorer flags, plus the `torch.load`-able soft-prompt vectors. Too large to commit
here, so they live in the dataset rather than the repo.

## Known gap

The soft-prompt *interpretation* artifact (full 20-vector nearest-token lists +
the Patchscope read texts + their functional compliance) was lost to an S3-sync
failure on the run that produced it (see RESULTS.md). The summary numbers
survive in RESULTS.md; the structured JSON will be regenerated on the next GPU
pass (the soft vectors above are saved, so it's recomputable).
