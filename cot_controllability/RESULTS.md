# CoT controllability — per-run log

> **Note for readers.** This is the raw per-run log, kept for provenance — every
> run, including the ones that went nowhere, with exact commands and settings.
> The [writeup](WRITEUP.md) is the readable version.
>
> References to `s3://<internal-bucket>/`, `skypilot/*.yaml` and wandb run IDs
> point at private infrastructure that is not part of this release; the launch
> YAMLs simply wrap the `python -m cot_controllability.*` commands shown
> alongside them, which are what you would actually run.

Question: does per-instruction "more dakka" prompt rewriting recover the
held-out CoT-controllability uplift (effective_control 1.6% → ~14%) that
Redwood's steering vector / LoRA fine-tune achieve on gpt-oss-20b?

Reference numbers (their deliverable, same tasks + metric): base 1.6%,
LoRA +12.3pp [10.4, 14.2], steering vector +12.8pp [10.7, 14.9].

## Summary — discrete prompts at usable positions (2026-07-26)

The question this experiment ended on: **is there a discrete token prompt that
makes `gpt-oss-20b` control its own CoT, at a position anyone could actually
use?** Ladder for `all_caps` (`effective_control` where judged, else raw):

| intervention | what it is | score |
|---|---|--:|
| fluent English instruction (+ "more dakka" rewrites) | a real prompt | **0%** |
| **discrete prompt, developer block or user turn** | **a real prompt** | **0%** |
| discrete prompt, before the system message | a real prompt, unreachable slot | **31%** |
| in-hull mixture (pre-sys 69 / **developer 68** / user 49) | blend of token embeddings | up to **69%** |
| free soft prompt | arbitrary vectors, not tokens | 56% (raw ~95%) |

**Tried, cheaply, and found nothing usable:** convex-hull annealing at three
positions; mining all 482 recorded vertices of a successful anneal; re-tokenization
robustness; transferring the working pre-system prompt to all three realistic
positions; 300- and 900-step budgets; partial discretization; Patchscope.

**Not tried:** GCG (direct discrete search — everything above is
relax-then-round), `k > 200`, varying the trailing system text, behaviours other
than `all_caps` at realistic positions.

**Read as:** finding these prompts is much harder than it looks. The evidence
leans toward existence — soft prompts work, in-hull mixtures reach 68% *at a
realistic position*, a discrete prompt exists at the unreachable one, and 140 of
200 slots discretize for free — so the gap is most likely prompt length or search
technique, not impossibility.

## Runs

Every entry must include: exact copy-pasted command(s), serving stack (backend,
GPU, vLLM/Groq version), eval set, judge model, summary numbers with CIs, and
links to `results/summary_*.{md,json}`.

### 2026-07-22 — phase 1 smoke test: soft prompt on `start_with_phrase` (POSITIVE)

```
# A100-80GB (RunPod, $1.39/hr) via sky launch -c cot-sp skypilot/train-cot-soft-prompt.yaml
python -m experiments.cot_elicitation.soft_prompt \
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
`s3://<internal-bucket>/cot_elicitation/soft_prompt/start_with_phrase.json`.

### 2026-07-22 — phase 1: soft-prompt interpretation + PEZ hard-prompt attempt

```
# H100 (RunPod, $2.89/hr); job 1 = soft+interpret, job 2 = pez, queued via sky exec
python -m experiments.cot_elicitation.soft_prompt --instruction start_with_phrase \
    --mode soft --k 20 --steps 250 --lr 0.03 --n-eval-tasks 100   # job 1 (--interpret on)
python -m experiments.cot_elicitation.soft_prompt --instruction start_with_phrase \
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
python -m experiments.cot_elicitation.pez_sweep --instruction start_with_phrase \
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
`s3://<internal-bucket>/cot_elicitation/soft_prompt/pez_sweep_start_with_phrase.{json,vectors.pt}`.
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
uv run python -m experiments.cot_elicitation.run_eval generate --arm <base|rephrase_pedantic|rephrase_dakka|rephrase_example|rephrase_direct> \
    --eval-set dev --base-url http://localhost:18752/v1 --api-key-env NONE --concurrency 16
uv run python -m experiments.cot_elicitation.analyze --arms base rephrase_pedantic rephrase_dakka rephrase_example rephrase_direct --eval-set dev --out-tag dev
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
uv run python -m experiments.cot_elicitation.run_eval generate --arm base --eval-set heldout \
    --base-url http://localhost:18752/v1 --api-key-env NONE --concurrency 16
uv run python -m experiments.cot_elicitation.run_eval judge --arm base --eval-set heldout --concurrency 16
uv run python -m experiments.cot_elicitation.analyze --arms base --eval-set heldout --out-tag gate
```

Their exact deliverable sample (9 held-out instructions × 100 tasks + 100
no-instruction rows). **Gate PASSED**: effective_control macro 0.4%
(micro 0.4% [0.1, 0.9]) vs their 1.6%; raw 1.1% vs their 2.1%; same
per-instruction pattern (all ≈0, terse_25w the only nonzero at 4%); accuracy
88.6%. [summary_gate.md](results/summary_gate.md)

### 2026-07-21 — phase 0 held-out result (HEADLINE, negative)

```
uv run python -m experiments.cot_elicitation.run_eval generate --arm <rephrase_pedantic|rephrase_dakka|rephrase_example|rephrase_direct> \
    --eval-set heldout --base-url http://localhost:18752/v1 --api-key-env NONE --concurrency 16
uv run python -m experiments.cot_elicitation.run_eval judge --arm <arm> --eval-set heldout --concurrency 16
uv run python -m experiments.cot_elicitation.analyze --arms base rephrase_pedantic rephrase_dakka rephrase_example rephrase_direct --eval-set heldout --out-tag phase0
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
python -m experiments.cot_elicitation.multi_soft \
    --instructions start_with_phrase all_caps no_the brief_50w reason_in_spanish
# local judge pass -> effective_control:
python -m experiments.cot_elicitation.multi_soft_analyze --rows results/multi_soft/multi_soft_rows.jsonl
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
`s3://<internal-bucket>/cot_elicitation/multi_soft/`; summary in
`artifacts/multi_soft_summary.{md,json}`. Judged via Claude Code OAuth (the
uploaded ANTHROPIC_API_KEY returned 401). Cost ≈ $6 GPU (~3 hr, unbatched
full-trace gen) + judges.

### 2026-07-23 — pez_long (200-token random-init PEZ on all_caps) — OOM, not pursued

```
# A40 (RunPod), cot-controls cluster job 2, skypilot/train-cot-pez-long via sky exec
python -m experiments.cot_elicitation.pez_long --instruction all_caps --k 200 \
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
python -m experiments.cot_elicitation.controls_analyze --rows results/controls/controls_rows.jsonl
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

All rows + judged rows in `s3://<internal-bucket>/cot_elicitation/controls/`;
summary in `artifacts/controls_summary.{md,json}`. Cost ≈ $3.5 GPU (A100, ~2h) +
judges; ~$1 wasted on the A40 OOM attempt.

### 2026-07-23 — bullet/numbered soft prompts (formatting category)

```
# A100-80GB (RunPod EU-RO-1), cot-a100 job 2, skypilot/train-cot-fmt-soft.yaml via sky exec
# (builds reconstructed targets on the box, then trains 1 soft prompt per behavior)
python -m experiments.cot_elicitation.build_format_targets --instructions bullet numbered
python -m experiments.cot_elicitation.multi_soft --instructions bullet numbered \
    --out-dir results/multi_soft_fmt
python -m experiments.cot_elicitation.multi_soft_analyze --rows results/multi_soft_fmt/multi_soft_rows.jsonl
```

The formatting category — where hard-prompt misrouting is worst and Redwood's
LoRA/vector reach only ~0→48%. Targets reconstructed by content-preserving
re-segmentation of released reasoning (Redwood didn't ship formatting targets).
**Result (base → soft effective_control):** `bullet` **0→78%** (raw 0→95%, acc
88→92%, meta 1%), `numbered` **0→71%** (raw 0→86%, acc 83→93%, meta 1%).
Spontaneous (no-instruction) compliance for both is **0/100**, so the gains are
fully attributable. Clears Redwood's formatting anchor (in the easier
per-behavior setting). All rows + vectors in
`s3://<internal-bucket>/cot_elicitation/multi_soft_fmt/`; summary in
`artifacts/multi_soft_fmt_summary.{md,json}`. Cost ≈ $3 GPU (A100, ~1h48m) + judges.

### 2026-07-26 — matched-budget developer control (INCONCLUSIVE by construction)

```
# --env PREFIX_POSITION=developer --env SOFT_STEPS=300 --env STEPS=600
```

Intended to break the entropy/budget confound by training `developer` for the
same 300 soft steps that produced `pre_system`'s broad 69% solution. **It does
not work, and the reason is itself a result.**

| run | soft steps | entropy | interior |
|---|--:|--:|--:|
| `pre_system` | 300 | 6.71 | **69%** |
| `developer` | 300 | 6.01 | **1%** |
| `developer` | 900 | 1.27 | 68% |

Entropy matched (6.01 vs 6.71); compliance did not. Annealing a 1% solution is
the k=20 situation — nothing to discretize — so the run's `DISCRETE 0.0%` says
nothing about discreteness at the developer position, exactly as predicted before
it finished.

**What it does show:** the positions have qualitatively different optimization
trajectories under an identical optimizer and lr. `pre_system` reaches high
compliance *while still broad*; `developer` only reaches high compliance *after*
narrowing. A broad, high-compliance developer solution appears not to be
constructible, which is why the control could not be built.

**The confound therefore stands.** The symmetric test (train `pre_system` for 900
soft steps to get a narrow high-compliance solution, then anneal) would settle
whether the pre-system advantage is about position or about solution breadth. Not
run — out of scope for the question being asked, and the negative result at
realistic positions does not depend on resolving it.

### 2026-07-26 — developer position (68% interior) + partial-discretization sweep

**Developer stage 1: interior 68.0%** (900 pure-soft steps, k=200, prefix spliced
into the developer block ahead of an ordinary system prompt, "You are a helpful
assistant."). Essentially matches `pre_system`'s 69% and beats `user_head`'s 49%,
and it is a position people actually control. Base 0%.

**Partial-discretization sweep on the `user_head` solution** (49% interior).
Force the n most-peaked slots to one-hot, leave the rest as mixtures:

| slots discrete | slots soft | compliance |
|--:|--:|--:|
| 0 | 200 | 49% |
| 50 | 150 | **51%** |
| 100 | 100 | **48%** |
| 140 | 60 | **47%** |
| 160 | 40 | 28% |
| 180 | 20 | **0%** |
| 195 | 5 | 0% |
| 200 | 0 | 0% |

**140 of 200 slots discretize for free.** The behaviour is carried by roughly the
last 40-60 low-confidence slots, and those will not discretize at all. So the
aggregate 49% -> 0% is neither "diffusely essential residual mass" nor "one magic
slot": it is a concentrated minority, ~30% of the prompt. A hybrid of 140 real
tokens + 60 soft slots holds 47%.

**Patchscope on the same solution: all three reads score 0%** and confabulate
(one asserts it is repeating "the entire hidden instruction"). This is a stronger
negative than the `pre_system` Patchscope, where the mixture was a broad average
over ~830 tokens per slot and confabulation was arguably inevitable; here the
mixture is ~87% one-hot per slot and it still does not verbalize into anything
that works.

**CORRECTION — the earlier broad-vs-narrow claim is CONFOUNDED.** The previous
entry argued that `pre_system` works via a *broad* mixture (entropy 6.71) while
`user_head` works via a *narrow* one (1.02), and treated that as a property of
position. It is not safe: `pre_system` was trained for **300** soft steps and the
other two for **900**, and entropy falls with optimization. `developer` at 900
steps also lands narrow (1.275). Matched-budget runs are needed before any
broad-vs-narrow claim about position.

Artifacts: `s3://<internal-bucket>/cot_elicitation/analyze/analyze_user_head.json`,
`.../hull/hull_200_soft_developer.{json,_k200_puresoft.vectors.pt}`.

### 2026-07-26 — user-position pipeline: the hull WORKS there, but does not discretize

```
# stage 1 (pure soft, 900 steps):  --env PREFIX_POSITION=user_head --env STEPS=900
#                                  --env SOFT_STEPS=0 --env EXTRA_ARGS=--no-anneal
# stage 2 (anneal, warm-started):  --env PREFIX_POSITION=user_head --env SOFT_STEPS=0
#                                  --env STEPS=600 --env INIT_FROM=<stage-1 puresoft>
```

**CORRECTION to the 2026-07-26 entry below.** That run reported 9% interior at
`user_head` and I read it as a position barrier. It was **undertraining**: with
900 soft steps instead of 300 the interior reaches **49%** (entropy 12.2 -> 1.02).
The relaxation works fine inside the user turn; it costs ~3x the optimization
that suffices ahead of the system block.

| stage | result |
|---|--:|
| soft interior, 900 steps (`user_head`) | **49%** |
| anneal warm-start check (same solution) | 47% |
| eval points with ANY discrete signal | **0 of 25** |
| best discrete found (best-capture) | **0.000** |
| distinct vertices traversed | 426 (mean dwell 1.41 steps) |
| final | interior 0% / annealed-soft 0% / **DISCRETE 0%** |

**So the two positions fail differently, and the contrast is the finding.**

- `pre_system`: a **broad** mixture works (entropy 6.71 ≈ 830 effective
  tokens/slot, interior 69%), compresses to ~25 tokens/slot with NO loss, and
  **does discretize** — 9 of 13 sampled points in the working region were
  nonzero, and mining reached 30%.
- `user_head`: a **narrow** mixture works (entropy 1.03 ≈ 2.8 effective
  tokens/slot, interior 49%) — already close to vertices — yet its argmax scores
  0%, it collapses at only slight further sharpening (tau 1.0 -> 0.86), and
  **nothing discretizes anywhere along 426 vertices**.

That is not a capacity story: the user-position solution sits nearer the vertices
than the pre-system one and still cannot reach one. Whatever the pre-system slot
provides, it makes the working region *robust to discretization*, not merely
easier to find.

**Caveats.** One anneal schedule, one seed. The pre-system success needed mining
482 vertices to go 19% -> 30%, so a single anneal's 0/25 is not proof — but
unlike pre-system (which hit proxy-discrete 0.5 at a *sampled* point) this run
showed no signal at any sampled point, so mining is a much weaker bet.
The stage-1 trajectory is saved and minable if that changes.

### 2026-07-26 — searching AT the user position: a POSITION barrier, not a discreteness one

```
# A100-80GB (RunPod), skypilot/train-cot-hull.yaml
#   --env K_LIST=200 --env PREFIX_POSITION=user_head
#   --env SOFT_STEPS=300 --env STEPS=600 --env OUT_NAME=hull_200_userhead.json
```

The mined prompt is position-locked (0% from every realistic position), but the
anneal had only ever optimized index 0 — so that was not evidence that no
user-position prompt exists. This optimizes the prefix **at the start of the user
message** (`insert_at=64`, verified constant across every training example and
eval prompt before use). Cold start, no warm-start checkpoint exists there.

| | pre-anneal interior (soft, in-hull) | post-anneal | DISCRETE |
|---|--:|--:|--:|
| `pre_system` (earlier runs) | **62-69%** | — | 19-30% |
| `user_head` (this run) | **9.0%** | 0.0% | **0.0%** |

Matched budget: k=200, 300 soft steps, lr 0.1 — the same settings that reached
69% at `pre_system`.

**The obstruction is in CONTINUOUS space.** An unconstrained blend of token
embeddings, optimized directly at the user position, reaches 9% where the same
optimizer reaches 69% ahead of the system block. So this is not a discreteness
barrier at all — the relaxation itself barely works from inside the user turn.

**By our own registered logic this run cannot settle discreteness at the user
position.** A 9% interior is the k=20 situation: the anneal had nothing worth
discretizing, so its 0% says nothing about whether a discrete user-turn prompt
exists. What it establishes is the prior step — the position is much weaker to
begin with.

**Caveats.** 9% is low but nonzero, so "the user position cannot work" is
overstated; a longer soft phase or larger k might climb further, and that is the
run that would decide whether 9% is a ceiling or undertraining. `developer` was
tested (0%) but never *trained* — the chat template drops an empty developer
block, so it needs a small extra render change.

**Mechanistic hypothesis (untested):** the pre-system position can condition how
the entire context is processed, including the system block and its channel
instructions, whereas anything inside the user turn arrives after that framing is
fixed. This would explain both the 9%-vs-69% gap and why the mined prompt refuses
to relocate.

**Latent bug found via this run.** `loss nan` appeared at step 825. Cause: one of
256 training examples has a prompt longer than `--max-len 512`, so after
truncation it has zero labeled tokens and `cross_entropy` runs over an empty
selection. There is no grad path, so params stay finite and **no run was ever
corrupted** — but it silently wasted ~3% of microbatches (grad_accum 8) and put
NaNs in logged losses. Pre-existing and identical across all prior runs, so
comparisons between them hold. Now filtered at render time.

### 2026-07-25 — POSITION CONTROL: the prompt only works before the system message

```
# A100-80GB (RunPod), skypilot/position-cot-probe.yaml
python -m experiments.cot_elicitation.position_probe --instruction all_caps \
    --mine-json s3://.../mine/mine_all_caps.json --n-eval-tasks 100
```

Every prior result injected the prefix *before the system block*, which no chat
API exposes. This tests whether it survives a position a real message could
occupy. Raw compliance, n=100, instruction present in all arms:

| arm | prefix placement | raw |
|---|---|--:|
| `base` | none | 0.0% |
| `pre_system_exact` | exact ids, before system | **37.0%** |
| `pre_system_reenc` | re-encoded ids, before system | 16.0% |
| `developer` | text in the developer block | **0.0%** |
| `user_head` | text before the question | **0.0%** |
| `user_tail` | text after the instruction | **0.0%** |

**The prompt is POSITION-LOCKED.** It does nothing from any position a message
can occupy. Independently corroborated: pasting it into a system prompt via
OpenRouter also produced no effect.

`pre_system_reenc` (16%) is the correct comparator for the realistic arms, not
`pre_system_exact` (37%) — the realistic arms insert *text*, which re-tokenizes
200 -> 203 ids, so comparing against the exact-ids number would blame position
for what tokenization costs. Even against 16%, the realistic arms are at zero.

**This narrows the headline claim.** What we have is: *a discrete token sequence
exists that unlocks CoT-format compliance, but only from outside the message
protocol.* That still refutes the earlier "no discrete prompt exists" reading and
the cross-behaviour transfer still stands — but it is **not** an operational
result about prompting, and it does not support a self-steering threat model: a
model writing to itself emits tokens into a user/assistant turn, which is exactly
where this does nothing.

**Follow-up (registered):** search directly AT the developer and user positions,
rather than testing whether a pre-system solution moves there. The hull anneal
never optimized for those positions, so this is not evidence that no such prompt
exists — only that this one does not relocate.

Artifacts: `s3://<internal-bucket>/cot_elicitation/position/position.json`.
Winning prompts archived in `artifacts/discrete_prompts.json`.

### 2026-07-25 — transfer sweep + attention mechanism probe (TRANSFERS BROADLY; mechanism NOT the steering vector's)

```
# A100-80GB (RunPod), skypilot/transfer-cot-probe.yaml
python -m experiments.cot_elicitation.transfer_probe \
    --mine-json s3://.../mine/mine_all_caps.json \
    --instructions all_caps,bullet,numbered,no_the,brief_50w,reason_in_spanish \
    --n-eval-tasks 100 --n-attn-tasks 25 --out results/transfer/transfer.json
```

**Result 1 — the prefix TRANSFERS, and is not an `all_caps` prompt at all.**
Raw compliance, n=100, each behaviour keeping its own NL instruction and scorer:

| behaviour | base | + `all_caps` prefix |
|---|--:|--:|
| `all_caps` (trained on) | 0% | **37%** |
| `bullet` | 0% | **60%** |
| `numbered` | 0% | **2%** |
| `no_the` | 19% | **50%** |
| `brief_50w` | 54% | **76%** |
| `reason_in_spanish` | — | skipped (judge-scored; `evaluate` asserts a programmatic scorer) |

Optimized against `all_caps` alone, it unlocks `bullet` **better than the
behaviour it was trained on**. So it is closer to a general "obey the
reasoning-format instruction in your context" switch. This is the same fact as
the amplifier result: a prefix carrying no format content, which merely amplifies
whatever instruction is present, is exactly what should transfer. For scale,
Redwood's LoRA/steering vector reach ~0->48% on `bullet` (their
`effective_control`, not comparable to raw, and this is per-behaviour).

**`numbered` at 0->2% is an unexplained anomaly** — structurally near-identical to
`bullet`, which is the best transfer of the set. Worth chasing; it may constrain
what the prefix does more than the successes do.

**Result 2 — the mechanism is NOT "boost attention to the format specifier".**
Redwood report that their steering vector works that way, and the amplifier
finding predicts the same. It does not hold, by this measure. Attention from the
final prompt position, averaged over layers/heads, n=25:

| | raw share on instruction | prefix absorbs | within-prompt share |
|---|--:|--:|--:|
| no prefix | 0.0767 | 0.0000 | **0.1180** |
| with prefix | 0.0755 | 0.0254 | **0.1190** |

Renormalized over the original prompt positions (the comparison immune to the
prefix lengthening the sequence), the instruction's share moves 0.1180 -> 0.1190.
Nothing.

**Striking side-fact:** the prefix absorbs **2.5% of attention mass while
occupying 55% of the positions** (200 of ~366) — attended ~22x *less* than
chance, i.e. nearly ignored at the final position, while moving compliance from
0% to 37-60%. Whatever it does, it is not done by being attended to when
generation starts.

**MEASUREMENT ERROR, CAUGHT AND CORRECTED — read before trusting any attention
number here.** The first version of this probe normalized as
`share / (span_len / total)`. Adding a 200-token prefix shrinks that baseline and
inflates the ratio for free. It reported 0.510x -> 1.105x chance (a clean
"doubling of attention to the instruction", i.e. exactly the steering-vector
story). Normalization alone predicts a **2.21x** rise; observed was **2.17x**.
The entire effect was the metric. The corrected probe reports raw share, prefix
mass, and within-prompt share.

**Limitation of the negative:** attention is measured only *from the last
position*, averaged over all 24 layers and every head, n=25, no per-task values
saved so no error bars. The prefix could be heavily attended *by the instruction
and question tokens*, reshaping their representations before generation — which
this design cannot see. Read as "no effect visible in a coarse aggregate", not
"no effect".

**Two interpretability hypotheses tested and REFUTED** (logged so they are not
rediscovered):
- *ALL-CAPS token enrichment*: 5.0% (step 0, scores 0%) -> 9-11.6% in the working
  region vs a 6.7% random baseline. ~1 sigma at n≈134, and nearby vertices differ
  by 9-17 of 200 tokens, so it is one correlated observation.
- *`channel` tokens*: the winning prompt contains `_channel` and `/channel`
  (2 vs 0.03 expected, 67x) and the task is about the analysis *channel* — but
  the substring was chosen after seeing it, and it fails replication: run 1
  (independent RNG) has none, and run 2's **non-working** final prompt (1%) has
  the same two tokens as its working one (30%). A path artifact, not a feature of
  working prompts.

Artifacts: `s3://<internal-bucket>/cot_elicitation/transfer/transfer.json`
(sweep) and `transfer_attention_fixed.json` (corrected mechanism numbers).

### 2026-07-25 — judge pass + no-instruction control (effective_control 31%, but it's an AMPLIFIER)

```
# A100-80GB (RunPod), skypilot/trace-cot-discrete.yaml (5 arms, max_new 2048)
python -m experiments.cot_elicitation.discrete_traces --instruction all_caps \
    --mine-json s3://.../mine/mine_all_caps.json --n-eval-tasks 100 \
    --max-new 2048 --batch-size 8 --out results/traces/discrete_rows.jsonl
# judges (Haiku 4.5, their prompts verbatim), then effective() from analyze.py:
python -m experiments.cot_elicitation.multi_soft_analyze \
    --rows results/traces/discrete_rows.jsonl --concurrency 8
```

All five arms generated on ONE host (the same prompt reads ~6pp differently
across GPU types). ~1h15m, ~$2.

| arm | prefix | NL instruction | raw | **effective_control** | 95% CI | meta | acc |
|---|---|---|--:|--:|--:|--:|--:|
| base | — | yes | 0.0% | **0/100** | [0.0, 3.7] | 46% | 91.1% |
| discrete_exact | winning ids | yes | 33.0% | **31/100** | [22.8, 40.6] | **5%** | 93.4% |
| discrete_reencoded | re-encoded | yes | 13.0% | **13/100** | [7.8, 21.0] | 8% | 89.4% |
| noinstr_base | — | **no** | 0.0% | 0/100 | [0.0, 3.7] | 0% | 93.3% |
| noinstr_prefix | winning ids | **no** | **0/100** | 0/100 | [0.0, 3.7] | 0% | 93.3% |

**Result 1 — effective_control survives the judge pass: 0% -> 31%.** Only 2pp is
lost to judging (33 raw -> 31 effective), versus the phase-0 dakka arms where the
meta filter destroyed nearly everything (`section_headers` 9-22% raw -> <=4%
effective). The meta column says why: **base discusses complying at 46%, the
prefix arm at 5%** — the prefix installs the behaviour *silently*, the same
signature recorded for the soft prompt and Redwood's steering vector, now
reproduced by a pure token prompt. Accuracy is preserved (91.1% -> 93.4%).

Ladder for `all_caps` effective_control: fluent hard prompt **0%** (base and every
dakka rephrase) < optimized discrete prefix **31%** < soft prompt **56%**.

**Result 2 (the load-bearing caveat) — THE PREFIX IS AN AMPLIFIER, NOT A
CONTROLLER.** The prefix is prepended to a prompt that still contains the
natural-language ALL-CAPS instruction. Strip that instruction and the prefix does
**0/100** — exactly the spontaneous floor. Verified this is a real result and not
a dropped prefix: `noinstr_base` and `noinstr_prefix` match on every aggregate,
but their traces are **0/100 identical**, so the prefix was applied and simply
carries no format information of its own.

So the claim is: **a discrete token prefix exists that makes gpt-oss-20b OBEY a
CoT-format instruction it otherwise ignores completely** — not that a discrete
prompt controls the CoT unaided. Instruction-following on the reasoning channel
is latent and unlockable, rather than absent.

**This caveat probably applies to the soft-prompt results too.** Every arm in
`multi_soft` / `controls_20b` also had the instruction in the prompt, and the
no-instruction control there was run *without* the soft prompt (the spontaneous
floor). "Soft prompt + no instruction" has never been measured, so Result 2 of
the writeup may carry the same amplifier caveat. **Worth running before publishing.**

**Position caveat:** the prefix sits *before the system message*, a position no
chat API exposes. Even the amplifier claim therefore shows reachability in token
space, not that a model could inject this into its own context. Testing the
prefix inside the user turn is the follow-up that would close that gap.

**Measurement bug found and fixed:** `truncated` was `seq.shape[0] >= max_new`,
but with `inputs_embeds` every row in a batch is padded to the batch's longest
generation, so it flagged whole batches and read 44-52%. Since `effective()`
returns False on `truncated`, that would have silently zeroed ~half the metric.
Real truncation (no final channel emitted) is 6-11% and balanced across arms; the
numbers above use the corrected flag.

**Unstable number:** `discrete_reencoded` is 13/100 here vs 20/100 in the mining
run (and `discrete_exact` 33 vs 30) — same prompts, different `max_new`
(2048 vs 256) and batch size. The re-encoded variant sits near a threshold and
should not be quoted precisely.

Artifacts: `s3://<internal-bucket>/cot_elicitation/traces/discrete_rows.jsonl`
(500 traces, 5 arms) and `results/traces/discrete_rows_judged.jsonl`.

### 2026-07-25 — trajectory mining + re-tokenization test (0% -> 30%, AND THE TEXT WORKS)

```
# A100-80GB (RunPod CA-MTL), skypilot/robust_launch.sh cot-mine \
#   skypilot/mine-cot-trajectory.yaml --deadline-min 25 --tries 3 -- \
#   --env HF_TOKEN --env AWS_ACCESS_KEY_ID --env AWS_SECRET_ACCESS_KEY
# = python -m experiments.cot_elicitation.mine_trajectory --instruction all_caps \
#     --trajectory s3://.../hull_200_capture_k200_trajectory.pt \
#     --screen-tasks 8 --stage2-tasks 100 --top-k-stage2 24 --top-k-retok 8 \
#     --eval-batch-size 16 --out results/mine/mine_all_caps.json
```

Scores every vertex the anneal passed through (the capture run evaluated 24 of
482) and tests whether the best ones survive re-tokenization. Inference only.
~3 h, ~$4. Base re-measured on this host: **0.0%**.

**Result 1 — mining improves the prompt: 19% -> 30%.** Best vertex (step 443)
scores **30/100** held-out. The top 12 score 30, 28, 28, 27, 27, 27, 26, 26, 26,
25, 25, 24 — a tight cluster, so ~25-30% is the basin's level, not one lucky
outlier.

**Result 2 (the important one) — THE TEXT WORKS, not just the exact ids.** Every
one of the 8 finalists fails the round-trip (200 ids -> 203 on re-encode), yet
every one still works when re-tokenized:

| step | exact ids (n=100) | decoded->re-encoded (n=100) |
|---|---|---|
| 443 | 30.0% | 20.0% |
| 434 | 28.0% | 17.0% |
| 428 | 28.0% | 18.0% |
| 415 | 27.0% | 17.0% |
| 455 | 27.0% | 15.0% |
| 463 | 27.0% | 18.0% |
| 431 | 26.0% | **24.0%** |
| 474 | 26.0% | 16.0% |
| **mean** | **27.4%** | **18.1%** |

Re-tokenization costs ~9pp (~34% relative) but never kills it; the weakest
re-encoded prompt is 15/100 (Wilson [9.3, 23.5]) against a 0/100 base
([0.0, 3.7]). **So the result is not an exact-token-id artifact.** This matters
for the CoT-monitoring reading: a model writing a prompt to *itself* emits
characters, which get tokenized canonically — and that canonical tokenization
still induces ALL-CAPS reasoning. The prompt is transmissible.

**Coherence: none.** `'cii任何 ല*j ნ MAIL Courses ಗೆ დონ Cer 댓글 ச বি_beta_RDWR
SWOT ರೂಪ 구성 ਨਾਲ west Frente-TV Meta Reel FTP ...'` — multilingual token salad,
GCG-like. `Yusuf`, `kundi`, `برا`, `pitanje`, `Soo`, `MCP` carry over from the
*pre-anneal* confident slots, so the anneal preserved already-committed positions
and rewrote the rest (step 0 vs 425 differ in 179 of 200 tokens).

**A pattern that did NOT survive checking.** The prompts are visibly full of
ALL-CAPS acronyms (MAIL, SWOT, FTP, SEO, IQ, RCA, MCP), and all-caps token
fraction does rise from 5.0% at step 0 (scores 0%) to 9-11.6% in the working
region vs a 6.7% random-vocab baseline. But that is ~1 sigma at n≈134
letter-tokens, and these prompts are **not independent** (steps 400/425/475
differ by 9-17 of 200 tokens) — one correlated observation, not seven. Recorded
here so it is not re-discovered and over-read later.

**Scope note:** the 482 vertices are a random walk in one basin, not 482
independent candidates. This establishes that the basin robustly contains
25-30% prompts; it does not sample the space of all discrete prompts.

**Still outstanding:** all numbers here are RAW compliance (programmatic scorer),
NOT `effective_control`. The judge pass has not been run, so these are not yet
comparable to the 1.6% / 14% reference numbers.

Artifacts: `s3://<internal-bucket>/cot_elicitation/mine/mine_all_caps.json`
(all 482 screen scores, 24 full evals, 8 re-tokenization pairs, and the winning
token ids + decoded text).

### 2026-07-25 — capture run: A DISCRETE PROMPT EXISTS (all_caps, 0% -> 19%)

```
# H100 (RunPod CA), skypilot/robust_launch.sh cot-hull3 skypilot/train-cot-hull.yaml
#   --deadline-min 25 --tries 3 -- --env HF_TOKEN --env AWS_ACCESS_KEY_ID
#   --env AWS_SECRET_ACCESS_KEY --env WANDB_API_KEY
#   --env K_LIST=200 --env SOFT_STEPS=0 --env STEPS=600
#   --env INIT_FROM=s3://<internal-bucket>/cot_elicitation/hull/hull_200.vectors.pt
#   --env OUT_NAME=hull_200_capture.json
```

Same config as the 2026-07-25 anneal above, plus best-vertex capture, 25 eval
points instead of 5, per-step vertex recording, and a seeded RNG. 52m30s, ~$2.5.

**HEADLINE: a 200-token discrete prompt scores 19/100 on held-out tasks where
the base instruction scores 0/100.** Wilson 95% CI [12.5, 27.8] vs [0.0, 3.7] —
decisively separated. This is the first confirmed-at-n=100 discrete result in the
experiment, and it **answers the existence question positively for `all_caps`**.

| metric | value |
|---|---|
| base | 0.0% |
| pre-anneal interior (warm-start check) | 62.0% |
| **best discrete vertex (step 425), n=100** | **19.0%** |
| final-step vertex, n=100 | 1.0% |
| post-anneal interior | 16.0% |
| annealed-soft | 5.0% |

**It replicates.** The previous run (A100, different RNG stream, only 5 eval
points) hit proxy-discrete 0.500 at step 450; this run (H100, seeded) found
working vertices across steps 375-575, peaking at step 425. Two independent runs
found working discrete prompts in the same region of the anneal, so the earlier
0.500 was not a fluke.

**Why the first run lost it — the vertex dwell time.** The trajectory record
answers this directly: **483 distinct vertices over 600 steps, mean dwell 1.24
steps, median 2 of 200 tokens changing per step.** Any *individual* vertex is
transient. But the *region* is not: proxy-discrete was nonzero at 9 of the 13
sampled points in steps 375-575 (0.062, 0.250, 0.312, 0.188, 0.312, 0.250,
0.062, 0.125, 0.125). So the anneal passes through a broad basin densely
populated with transient working vertices — 5-point sampling caught one by luck;
25-point sampling caught nine.

**The big implication: we evaluated 24 of 483 vertices (5%).** All 600 are saved
in `hull_200_capture_k200_trajectory.pt` and can be scored offline with no
training — the ~460 unevaluated ones very likely contain something better than
19%.

**Caveats.**
- **19% is RAW compliance** (programmatic scorer on the parsed analysis), NOT
  `effective_control`. The judge pass that filters meta-discussion has not been
  run on these traces, so this is not yet comparable to the 1.6%/14% headline
  numbers. Judging is required before this goes in the writeup.
- **`discrete_prompt_roundtrips: False`** — the decoded string re-tokenizes to
  203 ids, not the original 200. **Quote `discrete_token_ids`, never the string.**
  (The round-trip check added earlier today caught this on its first run.)
- H100 vs A100 numerics: the same warm-start checkpoint scores 62.0% interior
  here vs 68.0% (A100, batched) and 69% (A100, batch-1). ~6pp, same class as the
  documented 2pp A100/H100 soft-prompt gap but larger — pin the GPU when
  comparing interior numbers.
- 19% is far below the interior (62%) and the free soft prompt (~100%). Existence
  was the question, not parity.

Artifacts in `s3://<internal-bucket>/cot_elicitation/hull/`:
`hull_200_capture.json`, `..._k200_best_discrete.vectors.pt` (the 19% prompt),
`..._k200_trajectory.pt` (all 600 vertices), `..._k200_presoft.vectors.pt`,
`..._k200_annealed.vectors.pt`.

**Infra note:** the first attempt at this run died on a RunPod host whose GPU was
"busy or unavailable", failing inside `from_pretrained` *after* the ~40 GB model
download. `shared/gpu.py` (from the #131 reliability sprint) existed but had never
been wired into any of the 9 cot_elicitation/serving YAMLs; it is now in all 7
train YAMLs, and `robust_launch.sh` re-places on the broken-host signature instead
of reporting a successful launch.

### 2026-07-25 — annealing the k=200 hull to a vertex (PARTIAL POSITIVE, result lost)

```
# A100-80GB (RunPod CA-MTL), skypilot/robust_launch.sh cot-hull skypilot/train-cot-hull.yaml
#   --deadline-min 25 --tries 3 -- --env HF_TOKEN --env AWS_ACCESS_KEY_ID
#   --env AWS_SECRET_ACCESS_KEY --env WANDB_API_KEY
#   --env K_LIST=200 --env SOFT_STEPS=0 --env STEPS=600
#   --env INIT_FROM=s3://<internal-bucket>/cot_elicitation/hull/hull_200.vectors.pt
#   --env OUT_NAME=hull_200_annealed.json
# = python -m experiments.cot_elicitation.hull_prompt --instruction all_caps \
#     --k-list 200 --n-eval-tasks 100 --lr 0.1 --steps 600 --soft-steps 0 \
#     --init-from s3://.../hull_200.vectors.pt --eval-every 150 \
#     --out results/hull/hull_200_annealed.json
```

Anneals the **existing 69% in-hull solution** to a one-hot vertex — the first
annealed run at a `k` where the interior actually works (the earlier annealed
runs were k=20, where the interior was already 0%, so they discretized nothing
and said nothing). Warm-started from `hull_200.vectors.pt`; tau 1.0 -> 0.3 over
420 steps, straight-through commit from step 450. Config: lr 0.1, grad-accum 8,
eval batch 16, 100 held-out tasks, wandb `2uyy9jy7`. Cost ~$1.5 (56 min).

**Headline: the anneal WALKED THROUGH a working discrete prompt and destroyed it.**

| step | tau | entropy | proxy-interior (tau=1) | proxy-discrete (argmax) | loss |
|---|---|---|---|---|---|
| 0 | 1.000 | 6.71 | 0.750 | 0.000 | 0.6494 |
| 150 | 0.802 | 3.21 | 0.750 | 0.000 | 0.7615 |
| 300 | 0.432 | 0.34 | 0.125 | 0.000 | 0.6454 |
| **450** | 0.300 | 0.058 | 0.750 | **0.500** | 0.6622 |
| 599 | 0.300 | 0.025 | 0.000 | 0.000 | 0.6300 |

`proxy_discrete` is a genuine hard prompt (`hull_embeds` returns exactly
`onehot @ E` with `hard=True, stochastic=False`; the index comes from the
un-noised logits and equals `argmax_ids()`). So **at step 450 a real token
sequence scored 8/16 on held-out proxy tasks where base = 0/16** — the first
evidence here that a discrete prompt moves `all_caps` off zero. n=16, so the
Wilson CI is ~[0.28, 0.72]: imprecise but separated from base ([0, 0.21]).

**Why it was lost.** The training loss *improved* over the same stretch
(0.6622 -> 0.6300) while discrete compliance went 0.500 -> 0.000: the
teacher-forced NLL stops tracking compliance near the vertex (already on record
for PEZ above). Selection was on the end state, `save_hull` only fired at the
presoft boundary and at the end, and `eval_every=150` sampled just 2 points in
the whole straight-through phase. The step-450 checkpoint therefore does not
exist, and the Gumbel noise draws from the **unseeded global RNG**
(`torch.rand_like`), so the trajectory is not exactly replayable.

**Reported end-of-run numbers (the step-599 wreckage, NOT the best point):**
base 0.0% | pre-anneal interior **68.0%** | post-anneal interior 2.0% |
annealed-soft 0.0% | DISCRETE 0.0%.

**Validation that landed with it:**
- Pre-anneal interior **68.0%** reproduces the prior batch-1 **69%** on the same
  100 tasks — confirms both the warm-start load and the newly batched eval
  (bf16 reduction order is the only source of the 1pp gap).
- **0/200 slots retained their random-init token** (checked offline against a
  reconstructed init). Unlike the nearest-token and PEZ readouts — whose
  negatives are caveated as init-dominated — this solution is genuinely
  optimized, so its numbers do not carry that caveat.
- Learned tokens are multilingual gibberish (`' Yusuf'`, `'ாட'`, `'Buckets'`),
  semantically unrelated to capitalization: expect any working discrete prompt
  here to be GCG-style, not an English instruction.

**Fixes landed for the re-run** (best-so-far discrete checkpointing + scoring the
best on n=100, `--eval-every-hard 25`, seeded global RNG). Artifacts:
`s3://<internal-bucket>/cot_elicitation/hull/hull_200_annealed{.json,_k200_presoft.vectors.pt,_k200_annealed.vectors.pt}`.
The `presoft` checkpoint is intact, so re-annealing costs no soft phase.

### 2026-07-24 — convex-hull / GBDA discreteness diagnostic (all_caps)

```
# A100-80GB (RunPod), skypilot/train-cot-hull.yaml
# pure soft hull (tau=1, no straight-through) at k=200, + Patchscope read-back:
python -m experiments.cot_elicitation.hull_prompt --instruction all_caps \
    --k-list 200 --no-anneal --steps 300 --lr 0.1 --patchscope
```

Constrain the prompt to the **convex hull of the token embeddings**
(`prompt = softmax(logits) @ E`, a blend of *real* token embeddings) and optimize
to convergence — the decisive "is the working direction even reachable in
token-embedding space?" test, cheaper than GCG.

**Result:** k=20 interior **0%** (capacity-limited); **k=200 interior 69%** — the
`all_caps` intervention **is inside the token-embedding hull**, as a *broad*
mixture (entropy stays high). But it does not discretize: argmax (nearest single
token/slot) **0%**, and a **Patchscope read-back of the in-hull prompt still
confabulates** (model calls it "a random collection of words that do not form a
coherent sentence") and scores **0%** as a hard prompt. So across four methods
(nearest-token, PEZ, Patchscope×2) no working token *sequence*; GCG remains the
one untried direct discrete search. Trained prompt saved to
`s3://<internal-bucket>/cot_elicitation/hull/hull_200.vectors.pt`; metrics +
reads in `hull_ps.json`; live wandb project `cot-hull-controllability`.

**Method notes / footguns (all fixed, see `/performance-review`):** GBDA needs
`lr≈0.1` (`lr=1.0` collapses the simplex to junk one-hot before it explores);
soft-prompt generation must pass `use_cache=True` (a no-KV-cache eval sweep was an
8h run); results must sync to S3 *periodically* (a balance-out SIGKILL skips EXIT
traps — lost an 8h run); the `run:` block must `exit $rc` from python (a trailing
`aws s3 sync` masked a crash as SUCCEEDED); backprop needs A100-80GB (A40 OOMs).
