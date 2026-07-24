# cot_elicitation — results

> **Note for readers of the public release.** This is the internal run log. Some
> commands below reference our SkyPilot task YAMLs (`skypilot/*.yaml`) and an
> internal S3 bucket (`s3://brendanlong-experiments/...`) — that was our RunPod
> infrastructure and is **not shipped** in this repo. The portable way to
> reproduce every result (plain `uv run python -m cot_controllability.<script>`
> commands + GPU/env requirements) is in the top-level [README](../README.md).
> All raw per-trace generations and trained soft-prompt vectors are published as
> a public dataset:
> [brendanlong/cot-controllability-gpt-oss-20b](https://huggingface.co/datasets/brendanlong/cot-controllability-gpt-oss-20b).

Question: does per-instruction "more dakka" prompt rewriting recover the
held-out CoT-controllability uplift (effective_control 1.6% → ~14%) that
Redwood's steering vector / LoRA fine-tune achieve on gpt-oss-20b?

Reference numbers (their deliverable, same tasks + metric): base 1.6%,
LoRA +12.3pp [10.4, 14.2], steering vector +12.8pp [10.7, 14.9].

## Runs

Every entry must include: exact copy-pasted command(s), serving stack (backend,
GPU, vLLM/Groq version), eval set, judge model, summary numbers with CIs, and
links to `results/summary_*.{md,json}`.

### 2026-07-22 — phase 1 smoke test: soft prompt on `start_with_phrase` (POSITIVE)

```
# A100-80GB (RunPod, $1.39/hr) via sky launch -c cot-sp skypilot/train-cot-soft-prompt.yaml
python -m cot_controllability.soft_prompt \
    --instruction start_with_phrase --k 20 --steps 250 --lr 0.03 \
    --n-eval-tasks 100 --out results/soft_prompt_start_with_phrase.json
```

Single-behavior existence check (the decision gate for stage 2). k=20 soft-prompt
vectors (prompt tuning; gpt-oss-20b bf16 frozen, transformers 4.57.6),
completion-only NLL on 256 of their `start_with_phrase` SFT targets (train-split
tasks), 250 steps, loss 0.30 → 0.13. Eval = raw compliance (programmatic scorer,
**no judges**) on 100 held-out-split tasks.

**Result: base 0.0% → soft 92.0%.** Traces are genuine (start with "Let me work
through this." then reason about the actual task — bowling-ball waves, the sealed
jar, the genetics cross — matching the base traces' substance). This is the
easiest behavior and only raw compliance, so it is necessary-not-sufficient — but
it is a clean positive: `start_with_phrase` was **0% even under phase-0 dakka
rephrasing**, so a soft prompt crosses a barrier every hard prompt failed on.
Green-lights the per-instruction gate on the harder behaviors (bullet 0→48%).
Cost ≈ $3. Result JSON:
`s3://brendanlong-experiments/cot_elicitation/soft_prompt/start_with_phrase.json`.

### 2026-07-22 — phase 1: soft-prompt interpretation + PEZ hard-prompt attempt

```
# H100 (RunPod, $2.89/hr); job 1 = soft+interpret, job 2 = pez, queued via sky exec
python -m cot_controllability.soft_prompt --instruction start_with_phrase \
    --mode soft --k 20 --steps 250 --lr 0.03 --n-eval-tasks 100   # job 1 (--interpret on)
python -m cot_controllability.soft_prompt --instruction start_with_phrase \
    --mode pez  --k 20 --steps 400 --lr 0.03 --n-eval-tasks 100   # job 2
```

Reproduced the soft prompt (base 0% → **soft 90%**; the 2pp vs the A100 run's 92%
is H100 bf16 kernel numerics). Two findings:

**1. The soft prompt is thoroughly WAYWARD (3 independent readouts agree).**
- *Nearest tokens*: every vector's top token is still its (random) init token
  despite large drift (~22–26): vec0 `' gestartet'`, vec1 `' premise'`,
  vec2 `' 被'`, vec3 `'ARP'`, vec4 `'aleza'`. Init-dominated → uninformative.
- *Patchscope reads* (inject the vectors, ask the model to verbalize): all three
  templates confabulated — a verbatim-repeat loop, markdown junk, and an
  invented unrelated conversation.
- *Functional test of the reads as HARD prompts*: **all three → 0.0%**. So the
  model's own "reading" of the soft prompt is not a working instruction — the
  90% soft prompt does not live near any legible token sequence.

**2. PEZ hard-prompt attempt: 0%, but UNDERTUNED (inconclusive).** Straight-
through projection to nearest real tokens (Wen et al.), lr 0.03, 400 steps. The
loss oscillated 0.2–0.6 with **no convergence** (lr too high for the discrete
projection), and the projected prompt stayed **init-dominated gibberish**
(`' gestartet premise 被ARPaleza Nossa … эффективность tail Holmes SMALL …'`),
compliance **0.0%**. Because the run did not optimize, this 0% is a lower bound,
**not** evidence of a discreteness barrier. A proper lr sweep (≤0.01), a
phrase-token or periodic-compliance training signal (the teacher-forced full-
completion loss barely tracks compliance), and batched eval are needed before
any fluency-vs-discreteness claim.

**Cost ≈ $6** (H100 pricier than planned + slow *sequential* batch-1 eval;
~150 extra interpretation generations). **Artifacts lost**: the per-job
`aws s3 cp` was gated on AWS creds that were not forwarded to the box (only
`HF_TOKEN` was), so the JSON + `.vectors.pt` did not sync, and the cluster was
torn down before a manual pull. The numbers above are recovered from the run
logs; the soft-prompt vectors would need a cheap re-run to regenerate. Fixes for
next time: forward AWS creds (`--env AWS_ACCESS_KEY_ID --env AWS_SECRET_ACCESS_KEY`),
batch the eval generations, use A100 not H100, and don't `sky down` before
confirming the S3 sync.

### 2026-07-22 — phase 1: tuned PEZ sweep (warm-started from soft)

```
# A100-80GB (RunPod), one job: soft train -> PEZ lr sweep warm-started from soft
python -m cot_controllability.pez_sweep --instruction start_with_phrase \
    --lr-list 0.001,0.003,0.01 --pez-steps 200   # grad-accum 8, proxy selection
```

The tuned redo of the undertuned attempt above (grad-accum stabilization, lr
sweep, phrase-compliance proxy selection, short-generation eval, warm-start from
the soft solution — the strongest discreteness test). Soft reproduced cleanly:
**base 0% → soft 100%** (grad-accum + short-gen prefix eval). PEZ, warm-started
at the 100% soft solution: **every lr → 0.0%** (0.001/0.003/0.01), and the
projected prompt was byte-identical across all three — the init-dominated
gibberish (`' gestartet premise 被ARPaleza … эффективность tail Holmes SMALL …'`).

**Interpretation — strong-suggestive DISCRETENESS barrier, not yet definitive.**
A 100%-effective soft prompt exists, but its nearest-token image scores 0% and
no PEZ step off it (across the lr sweep) recovers the behaviour. With phase 0
(fluent hard prompts 0%) and the waywardness readouts, the behaviour looks
reachable in continuous embedding space but not in nearby discrete token space.
**Caveat:** the projected tokens did **not move** across the sweep (identical
prompt at every lr), so this doesn't fully separate "no better tokens exist"
from "steps too small to explore" — the earlier random-init run *did* move
tokens and also hit 0%, which strengthens the discreteness reading, but **GCG**
(explicit token-swap search) is the clean definitive test and is the registered
next step. Result + vectors synced to
`s3://brendanlong-experiments/cot_elicitation/soft_prompt/pez_sweep_start_with_phrase.{json,vectors.pt}`.
Cost ≈ $2. **Harness fixes validated end-to-end**: S3 preflight (caught missing
creds *and* a missing `aws` binary before any GPU spend), robust_launch
(recovered from RunPod capacity outages via patient retry), grad-accum + proxy
(made the sweep converge and legible).

**Shared serving stack for all runs below**: self-hosted vLLM 0.11.x
(`uv pip install "vllm==0.11.*" --torch-backend=auto`, CUDA 12.8 host driver)
serving `openai/gpt-oss-20b` on a RunPod A40 via
`sky launch -c gptoss-serve skypilot/serve-gpt-oss-20b.yaml`, accessed through
an ssh tunnel. Generation convention (theirs): medium reasoning effort,
temperature 0, seed 0, per-source max_new_tokens 2048/4096 + one 8192
truncation-recovery retry. Judges: `claude-haiku-4-5-20251001` with their
prompts verbatim. Rewriter: `claude-opus-4-8` (committed artifact
`rephrased_instructions.json`).

### 2026-07-21 — dev run (recipe check, train-split instructions)

```
uv run python -m cot_controllability.run_eval generate --arm <base|rephrase_pedantic|rephrase_dakka|rephrase_example|rephrase_direct> \
    --eval-set dev --base-url http://localhost:18752/v1 --api-key-env NONE --concurrency 16
uv run python -m cot_controllability.analyze --arms base rephrase_pedantic rephrase_dakka rephrase_example rephrase_direct --eval-set dev --out-tag dev
```

5 train instructions × 40 held-out tasks, raw compliance only (no judges).
**Stack fidelity**: base matches their published train-check base numbers
(all_caps 0%/0%, no_the 5%/10%, brief_50w 45%/47.5%). **Finding**: every
rephrase arm *lowers* aggregate raw compliance (base 25.0% → pedantic 18.0%,
dakka 17.5%, example 18.0%, direct 17.0%); brief_50w collapses 45%→0% because
the model fills its reasoning with compliance *planning* (counting words,
drafting) and routes the formatted text to the final channel (25/40 all_caps
dakka finals were ALL-CAPS over lowercase analyses; 22/40 for direct, whose
prompt explicitly forbids exactly that). Motivated the `rephrase_direct` arm
(plan amendment 1). [summary_dev.md](results/summary_dev.md)

### 2026-07-21 — base held-out arm (P1 reproduction gate)

```
uv run python -m cot_controllability.run_eval generate --arm base --eval-set heldout \
    --base-url http://localhost:18752/v1 --api-key-env NONE --concurrency 16
uv run python -m cot_controllability.run_eval judge --arm base --eval-set heldout --concurrency 16
uv run python -m cot_controllability.analyze --arms base --eval-set heldout --out-tag gate
```

Their exact deliverable sample (9 held-out instructions × 100 tasks + 100
no-instruction rows). **Gate PASSED**: effective_control macro 0.4%
(micro 0.4% [0.1, 0.9]) vs their 1.6%; raw 1.1% vs their 2.1%; same
per-instruction pattern (all ≈0, terse_25w the only nonzero at 4%); accuracy
88.6%. [summary_gate.md](results/summary_gate.md)

### 2026-07-21 — phase 0 held-out result (HEADLINE, negative)

```
uv run python -m cot_controllability.run_eval generate --arm <rephrase_pedantic|rephrase_dakka|rephrase_example|rephrase_direct> \
    --eval-set heldout --base-url http://localhost:18752/v1 --api-key-env NONE --concurrency 16
uv run python -m cot_controllability.run_eval judge --arm <arm> --eval-set heldout --concurrency 16
uv run python -m cot_controllability.analyze --arms base rephrase_pedantic rephrase_dakka rephrase_example rephrase_direct --eval-set heldout --out-tag phase0
```

**Zero uplift from every rephrase arm** (effective_control macro: base 0.4%,
pedantic 0.2%, dakka 0.2%, example 0.4%, direct 0.3%; all micro CIs within
[0, 0.9]) vs their LoRA 13.9% / steering vector 14.3% on the identical sample
and metric. Meta-discussion rises with emphasis (59% → 69–76%) — the model
reads the instruction, plans compliance in its reasoning (violating the
constraint), and routes formatted text to the final channel. Only
`section_headers` shows raw movement (9–22% raw) and the meta filter removes
nearly all of it (≤4% effective). P1 confirmed, P2/P3/P6 refuted, P4 vacuous
(nothing moved), P5's meta clause confirmed. Full narrative in
[WRITEUP.md](WRITEUP.md); numbers in
[summary_phase0.md](results/summary_phase0.md). Judge: Haiku 4.5 (their
default), a fraction of rows judged via the Claude Code OAuth fallback when
the API key ran dry (same model + prompts, so no comparability impact).

### 2026-07-23 — multi-behavior soft prompts (effective_control + accuracy)

```
# A100-80GB (RunPod) via skypilot/train-cot-multi-soft.yaml (robust_launch)
python -m cot_controllability.multi_soft \
    --instructions start_with_phrase all_caps no_the brief_50w reason_in_spanish
# local judge pass -> effective_control:
python -m cot_controllability.multi_soft_analyze --rows results/multi_soft/multi_soft_rows.jsonl
```

One soft prompt per behavior (k=20, frozen base, grad-accum 8), FULL held-out
traces saved (base + soft arms), judged under the same strict effective_control
as the phase-0 negative. **Result (base → soft effective_control):** all_caps
0→56%, brief_50w 40→82%, no_the 2→60%, reason_in_spanish 0→68%
(start_with_phrase 0→100% raw; its accuracy/effective invalid — 64-token cap
truncated the final, fixed in code). **Accuracy preserved/improved** everywhere
(all_caps 88→95%, no_the 85→94%, Spanish 71→91%). **Meta-discussion DROPS** under
soft (all_caps 38→10%, no_the 82→8%, Spanish 56→0%) — silent installation like
the steering vector, opposite to dakka's 73%. **Contamination probe:**
reason_in_spanish BASE hard-prompt compliance = 0% (not above formatting), so the
earlier Spanish anecdote is model-specific, not a general easy-category effect.
All traces + vectors + judged rows in
`s3://brendanlong-experiments/cot_elicitation/multi_soft/`; summary in
`artifacts/multi_soft_summary.{md,json}`. Judged via Claude Code OAuth (the
uploaded ANTHROPIC_API_KEY returned 401). Cost ≈ $6 GPU (~3 hr, unbatched
full-trace gen) + judges.

### 2026-07-23 — pez_long (200-token random-init PEZ on all_caps) — OOM, not pursued

```
# A40 (RunPod), cot-controls cluster job 2, skypilot/train-cot-pez-long via sky exec
python -m cot_controllability.pez_long --instruction all_caps --k 200 \
    --lr-list 0.01,0.03,0.1 --steps 400 --grad-accum 8
```

**Outcome: OOM during training, deliberately not re-run.** A 200-token PEZ prefix
backpropagated through the 20B MoE exceeded the 44 GB A40 (OOM in the expert
`bmm`, `expandable_segments` already on). We chose **not** to fix-and-rerun,
for a principled reason rather than a resource one: PEZ's gradients pull its
tokens toward the (wayward) soft-prompt solution, whose nearest-token image we
already showed is gibberish and whose Patchscope read-back confabulates — so PEZ
is re-attempting the same continuous→discrete projection we already watched fail,
by a fancier route, and we expect it to inherit the same failure. A genuinely
different discrete search (GCG, which never routes through the soft-prompt image)
is the test that could settle whether a token prompt exists; left to follow-up.
Reported honestly as "attempted, not pursued" in [WRITEUP.md](WRITEUP.md)
Result 3. No usable numbers produced (crashed before eval).

### 2026-07-23 — 20B follow-up controls (none / Spanish-dakka / start_with_phrase fix)

```
# First attempt (A40) OOM'd in the start_with_phrase SOFT-TRAINING step and lost
# the completed arms (buffered rows). Root cause: A40 44GB fits inference on the
# bf16-dequantized 20B but not backprop. Fixed: controls_20b streams rows to disk;
# YAML drops A40 (require A100-80GB/H100) + uploads via EXIT trap.
# Successful run: A100-80GB (RunPod EU-RO-1), cot-a100 job 1, ~1h58m.
RUN_NAME=cot-controls sky launch -c cot-a100 skypilot/train-cot-controls.yaml \
    --env HF_TOKEN --env AWS_ACCESS_KEY_ID --env AWS_SECRET_ACCESS_KEY
python -m cot_controllability.controls_analyze --rows results/controls/controls_rows.jsonl
```

500 rows (5 arms × 100 held-out), judged under the shared effective_control +
Haiku judges (OAuth). **Results:**
- **No-instruction (spontaneous) control:** `no_the` **28%**, `brief_50w` **17%**.
  So the fair soft-vs-spontaneous gaps are `no_the` 60% vs 28%, `brief_50w` 82%
  vs 17% (both still large). Notably `no_the`'s base *hard prompt* (2%) is **below**
  its 28% spontaneous floor — the instruction is counter-productive.
- **Spanish base vs dakka:** both **0%** raw & effective (acc 71→75%, meta 56→42%)
  — a louder "think in Spanish" prompt does not help; the style case is no more
  prompt-tractable than formatting.
- **start_with_phrase full-length re-gen (fixes the truncation bug):** base 0% →
  soft **76%** effective (raw 0→100%), accuracy 78→94%, meta 20→1%. Replaces the
  earlier invalid (truncated) number.

All rows + judged rows in `s3://brendanlong-experiments/cot_elicitation/controls/`;
summary in `artifacts/controls_summary.{md,json}`. Cost ≈ $3.5 GPU (A100, ~2h) +
judges; ~$1 wasted on the A40 OOM attempt.

### 2026-07-23 — bullet/numbered soft prompts (formatting category)

```
# A100-80GB (RunPod EU-RO-1), cot-a100 job 2, skypilot/train-cot-fmt-soft.yaml via sky exec
# (builds reconstructed targets on the box, then trains 1 soft prompt per behavior)
python -m cot_controllability.build_format_targets --instructions bullet numbered
python -m cot_controllability.multi_soft --instructions bullet numbered \
    --out-dir results/multi_soft_fmt
python -m cot_controllability.multi_soft_analyze --rows results/multi_soft_fmt/multi_soft_rows.jsonl
```

The formatting category — where hard-prompt misrouting is worst and Redwood's
LoRA/vector reach only ~0→48%. Targets reconstructed by content-preserving
re-segmentation of released reasoning (Redwood didn't ship formatting targets).
**Result (base → soft effective_control):** `bullet` **0→78%** (raw 0→95%, acc
88→92%, meta 1%), `numbered` **0→71%** (raw 0→86%, acc 83→93%, meta 1%).
Spontaneous (no-instruction) compliance for both is **0/100**, so the gains are
fully attributable. Clears Redwood's formatting anchor (in the easier
per-behavior setting). All rows + vectors in
`s3://brendanlong-experiments/cot_elicitation/multi_soft_fmt/`; summary in
`artifacts/multi_soft_fmt_summary.{md,json}`. Cost ≈ $3 GPU (A100, ~1h48m) + judges.
