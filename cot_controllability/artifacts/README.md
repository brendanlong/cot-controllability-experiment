# Artifacts

Trained prompts and summary metrics behind the results in
[`../WRITEUP.md`](../WRITEUP.md). No custom model weights — the base model is the
public `openai/gpt-oss-20b`; the only trained objects here are prompts.

## `discrete_prompts.json` — the working discrete prompt

The top 8 prompts found by annealing a convex-hull prompt to a vertex and then
scoring every vertex the anneal passed through. The best scores
**30% raw / 31% effective control** on 100 held-out tasks against a
**0%** base, with accuracy preserved.

**`token_ids` is the artifact, not `decoded_text`.** The decoded string does not
re-encode to the same ids (200 → 203), because BPE re-merges across the
boundaries the optimizer chose. The text *does* still work, at roughly half
strength (20%) — which is what makes the prompt transmissible rather
than an exact-id curiosity — but quote the ids for exact reproduction.

Two properties to keep in mind before using it:

- It **amplifies, it does not control.** It only works when a natural-language
  instruction about the reasoning format is already in the prompt. Remove that
  instruction and it scores **0%**.
- It is **position-locked** to the slot *before the system message* — which no
  chat API exposes. From the developer block, or either end of the user turn, it
  scores **0%**.

Both properties are why the writeup treats this as evidence about *reachability
in token space*, not as a usable jailbreak.

## `soft_start_with_phrase.vectors.pt`

A trained 20-vector soft prompt for `start_with_phrase`
(`{"soft": Tensor[20, 2880], "instruction": ...}`). Soft prompts are arbitrary
vectors, not tokens; `soft_prompt.nearest_tokens` decodes their nearest tokens
(needs the model's embedding matrix), which is how we established they are
*wayward* — the nearest-token image is unrelated to the behaviour.

## `../rephrased_instructions.json`

The exact "more dakka" rewrites: each instruction rewritten by Opus 4.8 under
four intensities (`rephrase_pedantic`, `rephrase_dakka`, `rephrase_example`,
`rephrase_direct`). This is the literal text fed to the model for Result 1.

## Summary metrics

- **`multi_soft_summary.{md,json}`** — the seven-behaviour soft-prompt table
  (base → soft `effective_control`, accuracy, meta-discussion rate).
- **`multi_soft_fmt_summary.{md,json}`** — the `bullet` / `numbered` formatting
  category. Their SFT targets are reconstructed locally by
  `build_format_targets.py`; Redwood did not release them, so those absolute
  numbers depend on the reconstruction (the base→soft contrast does not).
- **`controls_summary.{md,json}`** — no-instruction spontaneous-compliance
  floors, the Spanish base-vs-dakka control, and the full-length
  `start_with_phrase` re-generation.
- **`pez_sweep_start_with_phrase.json`** — the PEZ projection sweep (all 0%),
  including the decoded PEZ token string.
