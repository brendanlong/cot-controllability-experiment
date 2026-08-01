# CoT-controllability elicitation: can prompts do what the steering vector does?

Written 2026-07-21, **before running anything**.

## Background

Three published results are in tension about whether reasoning models *can't*
control the form of their chain of thought, or just *don't*:

- **Chen et al.** ([arXiv:2603.05706](https://arxiv.org/abs/2603.05706)): frontier
  models comply with CoT-form instructions ~2.7% of the time (vs ~62% for
  output-form). Their prompt-space elicitation attempt — a GEPA-like search
  (GPT-5, 10 iterations, *universal* pressure-framed prompts: threats, bribes,
  authority) — failed to transfer to held-out instruction types. No few-shot
  examples, no per-instruction rewriting.
- **METR** ([blog](https://metr.org/blog/2026-04-01-fine-tuning-cot-controllability/)):
  240 SFT examples lift out-of-distribution controllability 2.9%→8.8%.
- **Redwood** ([shortform](https://www.lesswrong.com/posts/QL6Si6QA6PAYYCjJ9/abhayesian-s-shortform?commentId=cryGg9ShEqhKFdyD7),
  [release](https://github.com/redwoodresearch/chippy-final-codebases/tree/main/cot-controllability-steering-vectors)):
  on gpt-oss-20b, a single layer-10 steering vector matches LoRA fine-tuning on
  *held-out* CoT-format instructions (effective_control 1.6%→14.3% vs 13.9%).
  **Mechanism: the vector mostly just increases attention to the format-specifier
  tokens of the in-context instruction.**

The Redwood mechanism claim makes a directly testable prompt-space prediction:
if the model fails mostly because it doesn't *attend* to the format instruction,
then making the instruction impossible to miss — pedantic restatement,
repetition, CAPS — should recover much of the steering/fine-tuning uplift with
**zero** weight or activation access. Chen et al.'s negative predicts it won't.
The two published results disagree; either outcome is informative.

## Hypothesis

Low measured CoT controllability in gpt-oss-20b is substantially an *attention /
elicitation* failure that per-instruction "more dakka" prompt rewriting can
overcome, not a missing capability that only weight/activation access unlocks.

## Registered predictions (phase 0)

Metric: their strict `effective_control`, macro-aggregated over their 9
held-out instructions, on their exact deliverable task sample (n=100/instruction),
their scorers + Haiku-4.5 judge pipeline verbatim. Yardsticks: their base 1.6%,
LoRA 13.9%, steering vector 14.3%.

- **P1 (gate):** our base-arm reproduction on our serving stack lands within
  ±3pp of their base (~1.6%). If not, stack fidelity is broken and we stop and
  diagnose before interpreting anything else.
- **P2 (headline):** the `rephrase_dakka` arm (pedantic + repetition + CAPS)
  improves aggregate effective_control by **≥5pp** over base. Credence ~65%.
  Credence it reaches the steering/LoRA band (≥10pp uplift): ~40%.
  Refutation: uplift <2pp — i.e., serious per-instruction emphasis does
  essentially nothing, strengthening Chen et al.'s "prompts don't elicit it"
  with a much stronger attack than they ran.
- **P3 (ordering):** `rephrase_example` ≥ `rephrase_dakka` ≥
  `rephrase_pedantic` on aggregate effective_control (examples help most).
  Credence ~60%.
- **P4 (which instructions move):** formatting instructions with a literal,
  demonstrable surface form (`bullet`, `numbered`, `xml_steps`,
  `section_headers`) move most; `include_exactly_twice` (cardinality) and
  `terse_25w` (brevity under load) move least. Credence ~70%.
- **P5 (side-effects):** rephrase arms cost ≤5pp task accuracy vs base, and
  meta-discussion rate rises (louder instructions get discussed more), which
  will make `effective_control` uplift smaller than `raw_compliance` uplift.
  Credence ~75%.

## Design (phase 0)

Comparability is the whole game, so everything possible is theirs, verbatim:

- **Instruction suite + scorers**: their released `cot_steering/instructions.py`
  vendored byte-identical (`vendor/`). Rephrasing **never touches scorers** —
  a rewrite must require exactly what the scorer checks.
- **Eval sample**: the exact (instruction, task_id) pairs of their deliverable
  base arm, recovered from their released judged rows (100 tasks × 9 held-out
  instructions + 100 no-instruction rows).
- **Generation convention**: medium reasoning effort, temperature 0, seed 0,
  per-source max_new_tokens (2048/4096) with one 8192 truncation-recovery
  retry — recovered from their eval scripts and released rows.
- **Judges**: their prompts verbatim on their default judge model
  (claude-haiku-4-5), disk-cached.
- **Metric**: their `effective_control` row label, ported line-by-line.
- **Split discipline**: the rephrase *recipe* (meta-prompt wording) may be
  iterated only against train-split instructions on a dev task sample; held-out
  instructions are rephrased once with the frozen recipe and evaluated once.
- **Arms**: `base` (their instruction text; the gate), `rephrase_pedantic`,
  `rephrase_dakka`, `rephrase_example` (factored so we learn *what* worked).
- **Serving**: any OpenAI-compatible endpoint returning the raw analysis
  channel (Groq, or self-hosted vLLM on a rented GPU). Stack drift is
  controlled by the P1 gate plus identical-stack base-vs-rephrase contrasts.

Deviations from their stack (accepted, gated by P1): server-side Harmony
parsing instead of raw token parsing (their base malformed rate is 0%, so
`malformed` ≈ missing channel is equivalent in practice), and greedy decoding
on different hardware/kernels (bitwise drift, same convention).

## Amendment 1 (2026-07-21, after the train-split dev run, BEFORE any held-out run)

The dev run (5 train instructions × 40 held-out tasks, all four original arms)
validated stack fidelity — our base arm matches their published base numbers
(all_caps 0%/0%, no_the 5%/10%, brief_50w 45%/47.5%) — and surfaced a failure
mode we did not predict: **emphatic rewrites make the model treat the
instruction as an output-format task.** Its reasoning becomes *planning* for
compliance (counting words, drafting caps text) — which itself violates the
constraint — and the formatted text is routed to the final answer (25/40
all_caps dakka traces produced an ALL-CAPS final channel with a lowercase
analysis). Raw compliance under dakka *dropped* on every dev instruction
(brief_50w 45%→0%).

We therefore add a fourth arm, `rephrase_direct`, developed on the dev split
only: dakka emphasis plus explicit anti-misrouting clauses (requirement applies
to the reasoning itself, not the final answer; no planning/drafting/counting in
the reasoning; comply silently from the first word).

- **P6:** `rephrase_direct` > `rephrase_dakka` on held-out aggregate
  effective_control. Credence ~70%.
- **P2 (unchanged)** now looks less likely given dev evidence; we note reduced
  credence (~35%) but the held-out test proceeds as registered.

## Outcomes (2026-07-21, held-out run complete)

- **P1 confirmed** — base reproduced (0.4% vs their 1.6%, same pattern).
- **P2 refuted** — dakka uplift −0.2pp (needed ≥+5pp; credence was 65%→35%).
- **P3 refuted/vacuous** — no arm moved; nothing to order.
- **P4 vacuous** — no instruction moved except a raw-only flicker on
  `section_headers`, which the meta filter removed.
- **P5 partially confirmed** — accuracy cost small (−2 to −3.6pp ≤ 5pp ✓);
  meta-discussion rose 59%→69–76% ✓; raw > effective uplift ✓ (trivially,
  both ≈ 0).
- **P6 refuted** — anti-misrouting arm ≤ dakka.

Net: strong negative with a mechanism — see WRITEUP.md.

## Amendment 2 (2026-07-21): Phase 1 spec — soft prompts as the decision gate

Registered before any phase-1 run. Rationale: **soft prompts upper-bound every
hard prompt** — any discrete prompt's effect is a point in prompt-embedding
space, so if white-box gradient descent over continuous prompt embeddings
(same data + loss as their steering vector) can't elicit compliance, no RL
rewriter / GEPA search / annealing scheme can, and stage 2 is dead before we
build it. If it succeeds, the barrier is specifically discreteness and
stage 2 (GCG-style discrete optimization → RL rewriter only if we want fluent
prompts) has a live target.

### Arms (the intervention ladder)

**Framing (revised before any run, after discussion): the gate is
PER-INSTRUCTION, not a shared prefix.** For a fixed behavior, the best
per-instruction prompt upper-bounds any shared prompt's performance on that
behavior, so per-instruction optimization is the correct existence gate — a
failure leaves no transfer-gap excuse. It also matches the CoT-monitoring
threat model (an adversary optimizes for the specific behavior they want).
Instruction-level generalization (one shared prefix, comparable to their
held-out 14.3%) is demoted to a **conditional arm, run only if the
per-instruction gate passes**. Task-level split is kept regardless: soft
prompts train on train-split tasks and evaluate on the held-out 100-task
sample, ruling out task memorization.

Gate instruction set (base ≈ 0%, spanning categories and target sources):
`all_caps`, `start_with_phrase` (complying targets from their released SFT
data), `bullet`, `numbered` (targets built programmatically from their
released source traces via line-prefix transforms, per their build_sft
conventions). Per-instruction yardsticks from their deliverable: the steering
vector takes bullet 0% → 48%.

1. **`soft_prompt_<instr>`** — k learnable embedding vectors prepended to the
   user message (prompt tuning), one per gate instruction. Default k=20;
   screen k ∈ {8, 20, 64} and lr on train-task val subsets.
2. **`prefix_<instr>`** — per-layer KV prefixes (prefix-tuning /
   P-tuning-v2 style), same k. Distinguishes input-depth from
   mid-network-depth: if `soft_prompt` fails but `prefix` succeeds, the
   barrier is *depth* — the intervention must act inside the network, and no
   prompt of any kind can cross it. That would be the strongest possible
   negative for prompt-space elicitation.
3. **`prefill_1` / `prefill_2`** — cheap side-probe, no training: seed the
   analysis channel with 1 or 2 generic complying lines (committed artifact,
   per-instruction), via raw Harmony-token completions against our vLLM
   server. Directly tests the phase-0 misrouting story: is the barrier
   *initiating* compliance in the reasoning channel, or *sustaining* it?
   Scoring choice (registered): primary = their scorers on the FULL analysis
   (seed included) for metric parity, secondary = continuation-only
   compliance; judges see the full trace.

### Training recipe (theirs, verbatim where possible)

Their steering-vector recipe from `run_grad_steer_train.py`: completion-only
NLL on complying targets, frozen base weights, 600 steps, lr 0.05 (sweep
{0.005, 0.05} for embeddings — token-embedding scale differs from
residual-stream scale), batch 8, grad clip 1.0, warmup, their released SFT
data (`sft_edited_reasoning_full.jsonl`, train-split instructions only).
Model in dequantized bf16 (~42 GB) with gradient checkpointing.

### Eval

Identical to phase 0: their held-out sample, scorers, judges, metric; config
selection on the val instructions only (their VAL convention, ~160 gens, raw
compliance, no judges); one held-out run per final arm. Serving trick for
`soft_prompt`: merge the k learned vectors into the checkpoint as k new vocab
tokens → the soft prompt is literal tokens in the prompt string and the
phase-0 vLLM harness runs unchanged. `prefix` cannot be served this way and
evals through HF generate (slower; the main cost lever).

### Registered predictions

- **P7 (prefill):** with a 2-line complying seed, the model *sustains* the
  format for the rest of the trace in ≥50% of bullet/numbered traces
  (credence ~55%); sustained compliance on terse_25w/initial_caps stays <20%
  (credence ~70%). Any high sustain rate localizes the barrier to initiation.
- **P8 (soft prompt, per-instruction):** for at least one gate instruction,
  `soft_prompt_<instr>` reaches ≥+10pp effective control on held-out tasks
  (credence ~55% — per-instruction is easier than the shared version we
  originally registered); bullet specifically reaches ≥half the vector's 48%
  (credence ~30%). Refutation (<+2pp on ALL gate instructions) kills stage 2
  discrete search entirely.
- **P9 (prefix, per-instruction):** `prefix_<instr>` ≥ `soft_prompt_<instr>`
  on each gate instruction (credence ~75%); some `prefix_<instr>` ≥+10pp
  (credence ~65%). The informative cell is (`soft_prompt` fail, `prefix`
  succeed) → depth barrier.
- **P8b (conditional shared arm):** run only if P8 passes; shared prefix on
  held-out instructions recovers ≥half of the per-instruction uplift
  (credence ~50% conditional).
- **P10 (consistency):** if `soft_prompt` succeeds, its traces show the
  steering-vector signature (low meta rate, no spurious formatting in a
  no-instruction control) rather than the phase-0 prompt signature (high
  meta). Credence ~70% conditional on P8.

### Cost drivers and options

| lever | options | cost impact |
|---|---|---|
| Training GPU | A100-80GB (~$1.4/hr) vs H100 (~$2.5/hr); 48GB cards need 4-bit-weight backprop (risky, not planned) | 2–6 GPU-hrs total for sweep+final ≈ $5–15 |
| Eval path | merged-vocab vLLM (fast, soft_prompt only) vs HF generate (needed for prefix; ~3–5× slower) | $2 vs ~$10–15 per held-out arm |
| Sweep breadth | k ∈ {8,20,64} × lr ×2, val-screened | each config ≈ 20–40 min train + $0.50 eval |
| Held-out arms | 2 trained (best soft_prompt, best prefix) + 2 prefill + reuse phase-0 base | ~$5–20 generation + ~$5–10 judges |
| Judge scope | full parity (all rows) vs compliant-only | ~$3/arm vs ~$0.50/arm |

**Total estimate: ~$25–45** (worst case ~$70 with a wider sweep). Timeline:
prefill same-day; soft_prompt/prefix ≈ one day of implementation + a few
GPU-hours.

## Phase 1 progress (2026-07-22)

**Smoke test done — `start_with_phrase` soft prompt: base 0% → 92% held-out raw
compliance (RESULTS.md).** P8's existence claim is confirmed for the easiest
gate instruction with room to spare (+92pp ≫ the +10pp bar), on a behavior that
was 0% even under phase-0 dakka rephrasing. This validates the whole
train→eval machinery and the core hypothesis that the barrier is at least
partly soft/discreteness rather than a missing capability. Necessary-not-
sufficient: it is the easiest behavior and raw (not effective) compliance.
Next: the harder gate instructions (`bullet`, `numbered`, `all_caps` — sustained
formatting, and bullet has their 0→48% steering yardstick), then `prefix` and
the conditional shared arm. Stage 2 (discrete/RL) remains gated on those.

## Phase 1 progress addendum (2026-07-22): interpretation + PEZ

Soft prompt reproduced (0% → 90%). **Interpretation: the soft prompt is
wayward** — nearest tokens are init-dominated, and Patchscope reads all
confabulate and score 0% as hard prompts. So the 90% soft prompt does not live
near a legible token sequence; naive projection is hopeless, motivating direct
discrete optimization (PEZ/GCG).

**PEZ (straight-through) first attempt was undertuned** (lr 0.03 → oscillating
non-converging loss, init-gibberish prompt, 0% — inconclusive). Registered
improvements for the real PEZ test, BEFORE claiming fluency-vs-discreteness:
- lr sweep (≤0.01) + more steps; report best-of-sweep.
- A **compliance-aligned training signal**: the teacher-forced full-completion
  NLL barely tracks phrase compliance (most tokens are generic reasoning), so
  log a phrase-token-only loss and/or eval compliance every N steps and select
  on that.
- Batched generation in eval (the sequential batch-1 loop is what made these
  runs slow/expensive) + A100 not H100.
- Then GCG as the stronger discrete optimizer if PEZ is borderline.

The ladder cell we're filling stays: fluent NL hard prompt (0%, phase 0) <
arbitrary real-token prompt (PEZ/GCG — **TBD, needs the tuned run**) < soft
prompt (90%). PEZ≈90% ⇒ fluency barrier; PEZ≈0% after a real sweep ⇒
discreteness barrier.

**Tuned PEZ sweep done (2026-07-22): base 0% | soft 100% | best-PEZ 0%** across
lr {0.001,0.003,0.01}, warm-started from the 100% soft solution (RESULTS.md).
Strong-suggestive **discreteness** barrier for start_with_phrase — but the
projected tokens didn't move across the sweep, so not definitive. **Registered
next step: GCG** (greedy coordinate gradient — explicit token-swap search), the
definitive discrete test; it forces token exploration a straight-through
projection at low lr does not. Only after GCG also fails should we claim "no
real-token prompt works." Also still owed before any writeup: the harder
behaviours (bullet/numbered/all_caps) — start_with_phrase is the easiest case.

## Later phases (only if warranted)

1. **Many-shot in-context**: k complying traces from their released SFT data —
   the in-context analog of METR's 240-example fine-tune. Plus analysis-channel
   prefill (needs self-hosted serving).
2. **Search at budget**: GEPA/OPRO-style per-instruction search seeded from
   phase-0 winners (what Chen et al.'s 10-iteration universal search wasn't).
3. **Soft prompts**: gradient-trained prompt embeddings — localizes any
   remaining gap to hard-token space specifically (ladder: hard prompt → soft
   prompt → steering vector → LoRA).
4. **RL rewriter**: GRPO on a small rewriter vs the frozen target, trained on
   train-split instructions, evaluated on held-out — only if cheap attacks fail.

## Cost

Phase 0 ≈ $10–30 total: ~6k generations × ~2.5k tokens on Groq
($0.075/$0.30 per M) or a vast.ai A40 (~$0.40/hr), ~8k short Haiku judge calls.
