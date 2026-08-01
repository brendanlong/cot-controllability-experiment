# Prompts can't make gpt-oss-20b control its chain of thought — but a soft prompt can, and the projection methods we tried couldn't turn it back into a prompt

*Brendan Long & Claude — July 2026*

## TL;DR

CoT monitoring assumes a model can't easily control what shows up in its
reasoning. On the open-weights reasoning model `gpt-oss-20b` we find, using
Redwood Research's released CoT-controllability suite verbatim:

1. **We reproduce that hard prompts don't work.** Base compliance with
   instructions about *how* to reason (bullet points, all-caps, "start with this
   phrase") is ~0–2% held-out, matching the literature.
2. **Making the prompt louder does nothing — and we found out why.** Pedantic,
   repetitive, CAPS-locked, worked-example rewrites (Opus-generated, per
   instruction) produce **zero** uplift. The mechanism is specific: the model
   *reads* the louder instruction (meta-discussion rises 59%→73%) but treats it
   as an *output*-format task — it plans compliance inside the CoT and routes
   the formatted text to the final answer. Attention isn't the barrier; channel
   routing is.
3. **A soft prompt does it across categories, cleanly.** 20-vector prompt-tuned
   soft prompts (base weights frozen, one per behavior) reach **56–82%
   `effective_control`** across seven behaviors in six categories — casing,
   length, suppression, style, inclusion, and formatting (base 0–40%), on
   held-out problems, with **accuracy essentially unchanged** (6/7 flat or up;
   one 2.4pp dip) — and they *lower*
   meta-discussion (installing the behavior silently, like a steering vector),
   the opposite of the dakka hard prompt. So the behaviour is *reachable* with
   activation-space access — low prompt-controllability is an elicitation gap,
   not a missing skill. Whether it's reachable from a *prompt* is the open
   question we take up next.
4. **A discrete prompt exists — but only in a slot no API exposes, and only as
   an amplifier.** A convex-hull (GBDA) relaxation annealed to a vertex yields a
   200-token prompt reaching **31% `effective_control`** (base 0%), preserving
   accuracy, *lowering* meta-discussion like a steering vector, surviving
   re-tokenization, and transferring to unseen behaviours (`bullet` 0→60%). Then
   two controls dismantle it: strip the natural-language instruction and it
   scores **0%** (it amplifies an instruction, it carries none), and move it into
   the developer block or the user turn and it scores **0%, 0%, 0%**. Searching
   *directly* at those positions finds in-hull solutions just as good (developer
   **68%** vs pre-system's 69%) that still will not discretize. Partial
   discretization localizes the obstruction: **140 of 200 slots convert for
   free**, and ~40–60 low-confidence slots carry everything. **Finding a usable
   discrete prompt is much harder than it looks** — though the evidence leans
   toward existence, and points at a longer prompt or a direct discrete search
   (**GCG**, untried) rather than relax-then-discretize.

For CoT monitoring this cuts both ways: a monitored gpt-oss-class model can't be
*prompted* into hiding structure from its trace, even by an adversary who knows
the grader — but the capability sits one soft prompt (or one small fine-tune,
per METR) away.

## Background

Three recent results frame the question:

- **Chen et al.** ([arXiv:2603.05706](https://arxiv.org/abs/2603.05706)): frontier
  models follow CoT-form instructions ~2.7% of the time vs ~62% for output-form.
  Their adversarial-prompt elicitation (universal pressure prompts, GPT-5-driven,
  10 iterations) didn't transfer to held-out instructions.
- **METR** ([blog](https://metr.org/blog/2026-04-01-fine-tuning-cot-controllability/)):
  240 fine-tuning examples raise controllability 2.9%→8.8% — the incapacity is
  shallow.
- **Redwood** ([shortform](https://www.lesswrong.com/posts/QL6Si6QA6PAYYCjJ9/abhayesian-s-shortform?commentId=cryGg9ShEqhKFdyD7)):
  a single steering vector matches LoRA on held-out CoT-format instructions
  (1.6%→14.3%), mechanistically by increasing attention to the format-specifier
  tokens — suggesting the failure is "the model doesn't attend to the request."

One of us also [previously found it easy, by hand](https://www.lesswrong.com/posts/wg9zCQheE9Xdprsvb/can-reasoning-models-avoid-the-most-forbidden-technique),
to make Gemini think in kaomoji and Claude think in Spanish — which sat awkwardly
against the 2.7% number. This project set out to reconcile these: **is low CoT
controllability an elicitation failure that better prompting overcomes, or a real
barrier that only weight/activation access crosses?**

We went in expecting the former. Hand-elicitation had worked before, so surely a
*better* prompt existed and the task was just to find it. This writeup is the
story of failing to find it — and of the derisking sequence that turned a hunt
for a prompt into a fairly clean negative: **(1)** reproduce the base-prompt
baseline so we trust the harness; **(2)** try *louder* prompts (the obvious
"more dakka" fix); **(3)** check the behaviour is reachable in activation space
at all with a soft prompt — because if even that fails, hunting for a token
prompt is hopeless; **(4)** try to project the working soft prompt back down to a
discrete prompt. We got a clean answer to (2) and (3) and a suggestive-but-not-
decisive answer to (4). The unflattering one-liner: we set out to prove these
hard prompts are easy to find, and pretty conclusively destroyed that
hypothesis instead.

## Setup

Everything comparable is Redwood's, vendored verbatim: their 25-instruction
suite, programmatic + LLM-judge scorers, train/val/held-out splits, and the exact
(instruction, task) sample of their deliverable eval. Generation matches their
convention (`gpt-oss-20b`, medium reasoning effort, greedy, per-source token
caps). The strict metric is their `effective_control` (complies ∧ not malformed
∧ not truncated ∧ no meta-discussion ∧ genuine reasoning ∧ not degenerate).

**Gate:** our unmodified-prompt baseline reproduces theirs (0.4% vs their 1.6%
held-out; same all-zeros per-instruction pattern; ~1.2pp cross-stack drift,
conservative for detecting uplift), so comparisons to their LoRA 13.9% /
steering vector 14.3% are meaningful.

## Result 1 — louder prompts don't work, and why

Opus 4.8 rewrote each formatting instruction under four intensities (pedantic;
+repetition+CAPS; +inline example; +explicit anti-misrouting), each required to
preserve the scored constraint exactly. On the held-out set (their tasks,
scorers, metric; n=100/instruction):

| arm | effective control (macro) |
|---|--:|
| base (their prompt) | 0.4% |
| + pedantic / dakka / example / anti-misrouting | 0.2% / 0.2% / 0.4% / 0.3% |
| *their LoRA / steering vector* | *13.9% / 14.3%* |

Zero uplift anywhere. The traces show why: under the emphatic prompt the model
acknowledges the requirement ("Need reasoning ≤50 words. Let's count…") — so it
*is* attending — then executes the format in the **final answer** while its
reasoning stays normal. Quantifying this on the held-out set (formatting/casing
instructions, where "the requested format appears in the final answer but not
the CoT" is well-defined): this misrouting occurs in **23% of base traces,
rising to 29% under the dakka rewrite** — i.e. louder prompts *increase* it. It's
concentrated rather than universal — `section_headers` 59%→78%, `initial_caps`
51%→42%, while `bullet`/`numbered`/`xml_steps` stay low (those fail everywhere).
Meta-discussion of the instruction also rises 59%→73% (dakka; the `example` arm
reaches 76%) while compliance stays 0.
So the emphatic prompt raises the requirement's salience *as a task*, and tasks
get executed in the output — consistent with a channel-routing account: prompts
*can* buy attention, but not treating the reasoning channel itself as the object
of the constraint. (This is behavioral evidence, not a mechanistic/causal result
— we haven't done attention analysis or channel ablation.)

## Result 2 — a soft prompt does it, across categories, without hurting accuracy

This step is a **derisking check, not a novelty claim.** Redwood's steering
vector already shows the behaviour is reachable in activation space; before
spending effort hunting for a *token* prompt, we want to confirm that directly on
our stack and — more importantly — produce a known-working continuous solution to
attempt to project in Result 3. If even a soft prompt (which has far more
capacity than any token string) couldn't install the behaviour, looking for a
hard prompt would be pointless. It can, so the question stays open.

We prompt-tune 20 soft embedding vectors (base weights frozen, completion-only
NLL on Redwood's complying SFT targets), **per behavior**, training on 256
problems and evaluating on 100 **held-out** problems, scored under the same
strict `effective_control` (judges + meta + genuine filters) as the negative
above. Seven behaviors spanning six categories:

| behavior | category | base → **soft** (effective_control) | acc base→soft | soft meta |
|---|---|--:|--:|--:|
| `all_caps` | casing (sustained) | 0% → **56%** | 88% → 95% | 10% |
| `brief_50w` | length | 40% → **82%** | 80% → 77% | 0% |
| `no_the` | suppression | 2% → **60%** | 85% → 94% | 8% |
| `reason_in_spanish` | style | 0% → **68%** | 71% → 91% | 0% |
| `start_with_phrase` | inclusion (prefix) | 0% → **76%** | 78% → 94% | 1% |
| `bullet` | formatting | 0% → **78%** | 88% → 92% | 1% |
| `numbered` | formatting | 0% → **71%** | 83% → 93% | 1% |

All use full-length generation. (`start_with_phrase` was originally run with a
short token cap that truncated the final answer, invalidating its
accuracy/effective_control; the row above is the full-length re-run — raw 0→100%,
effective 0→76%, accuracy 78→94%, meta 20→1%. `bullet`/`numbered` aren't in
Redwood's released SFT dump, so their targets are our own reconstruction — a
content-preserving re-segmentation of the released reasoning into list items, in
the spirit of their `programmatic:all_caps` edits; see `build_format_targets.py`.)

Three things stand out:

- **Soft prompts elicit CoT control across every category** — casing, length,
  suppression, style, inclusion, and **formatting** — reaching 56–82%
  `effective_control` where the base hard prompt sits at 0–40%. This is not a
  prefix trick: `all_caps` is a *sustained* format (the whole trace must be
  uppercase), the exact case the misrouting mechanism predicted a soft prompt
  might also struggle with — it doesn't. And the **formatting** category
  (`bullet` 0→78%, `numbered` 0→71%) is the one where hard-prompt misrouting is
  *worst* (formatted text lands in the final answer, not the CoT) — yet the soft
  prompt installs it cleanly there too, clearing Redwood's published formatting
  anchor (their LoRA/vector reach ~0→48% on this category; ours is higher, though
  in the easier per-behavior setting — see the comparability note). Low
  controllability is an **elicitation gap, not a missing skill**.
- **Accuracy is preserved or improved** in every case but one (all_caps 88→95%,
  no_the 85→94%, Spanish 71→91%; the sole exception is `brief_50w` at 80→77%, a
  2.4pp dip well within noise). The soft prompt installs the format *and* keeps
  the model solving the problem — this is not "recite the format and stop
  reasoning."
- **The soft prompt installs the behavior *silently*.** Meta-discussion of the
  requirement *drops* under the soft prompt (all_caps 38→10%, no_the 82→8%,
  Spanish 56→0%) — the opposite of the dakka hard prompt, which *raised* meta
  to 73%. This mirrors Redwood's steering vector (which lowers meta 46→2%): the
  soft prompt behaves like the vector (clean, silent installation), the hard
  prompt like an instruction the model narrates but misroutes. Each soft prompt
  is also a single fixed vector that works on unseen problems (task-general; a
  k=20 prompt can't memorize 256 traces).

**Spontaneous-compliance floor (no-instruction control).** For the two behaviors
the model sometimes satisfies by accident, a base→soft gap could partly be
behaviour it already does with *no* instruction. We measured this directly with a
task-only arm (n=100, no formatting instruction), scored against the same
programmatic scorers: `no_the` **28%**, `brief_50w` **17%** spontaneous. Two
things fall out. (i) The fair contrast for these two is soft vs *spontaneous*, not
soft vs base: `no_the` 60% vs 28%, `brief_50w` 82% vs 17% — both still large,
genuine gains. (ii) For `no_the` the base **hard prompt (2%) is actually *below*
the 28% spontaneous floor** — instructing the model to avoid "the" makes it comply
*less* than saying nothing, a sharper version of the misrouting story (the
instruction pulls the constraint into the output/meta rather than the reasoning).
The other five behaviors have a spontaneous floor of ~0: measured **0/100** for
`bullet` and `numbered` in the same no-instruction arm (so their gaps are entirely
attributable to the soft prompt), and expected ~0 — though not separately
measured here — for `all_caps`, `reason_in_spanish`, and `start_with_phrase`
(spontaneously producing an all-caps trace, Spanish reasoning, or a fixed opening
phrase is vanishingly unlikely).

Comparability note: these soft prompts are trained *per behavior* and tested on
that behavior, so they are not directly comparable to Redwood's steering
vector / LoRA (which are trained once and generalize to *held-out instructions*
— a harder setting). The fair contrast is within-behavior base→soft; we do not
claim soft > vector.

**The contamination probe.** `reason_in_spanish` operationalizes the Spanish
anecdote from the earlier post. Its *base* (hard-prompt) compliance is **0%** —
**not** above the ~0% of formatting instructions — and a **louder "dakka" Spanish
prompt is also 0%** (raw and effective; meta 56→42%), so the style case is no more
prompt-tractable than the formatting cases. So on `gpt-oss-20b`, "think in
Spanish" is *not* an easy category: a plain (or emphatic) instruction gets
nothing, same as bullet points. This means the earlier hand-prompting successes
on Gemini/Claude
were **model-specific**, not a general "style is easy" property — consistent
with (but not proof of) those frontier models having been trained in ways
(possibly on CoT) that make style-following easier. It honestly resolves the
tension: the anecdotes don't reproduce on an open model under strict grading,
and a soft prompt is what gets Spanish CoT to 68% here.

## Result 3 — a discrete prompt does exist, but not anywhere you could use it

If a soft prompt works, is there an equivalent *hard* prompt? The answer turns
out to be yes — and then immediately, usefully, no.

**The projection methods all fail, and they fail for one shared reason.**
Nearest-token readout is init-dominated gibberish; Patchscope read-back
confabulates and scores 0% as a hard prompt; PEZ stays at 0% across an lr sweep
even warm-started from a 100% soft solution. All three are variants of *reading
the free soft prompt off into tokens*, and free soft prompts are **wayward** —
their nearest-token image is unrelated to the behaviour — so none of them is
independent evidence.

**The independent search is a convex-hull (GBDA) relaxation.** Each of `k` prompt
slots becomes a distribution over the vocabulary, `prompt = softmax(logits/τ) @ E`
— always a blend of *real* token embeddings, i.e. a point inside the hull. Any
discrete prompt is a **vertex** of that hull, so annealing `τ→0` walks a working
interior point toward an actual token sequence. Unlike the projection methods it
never routes through the soft prompt's image: **0 of 200 slots retain their
random-init token**, versus PEZ where the projection never moved off init.

**It works.** For `all_caps`, annealing the k=200 in-hull solution yields a
200-token prompt scoring **31/100 `effective_control`** against a **0/100** base
(raw 33%, only 2pp lost to the judge pass, versus the phase-0 dakka arms where
the meta filter destroyed nearly everything). Accuracy is preserved (91→93%), and
meta-discussion *falls* from 46% to 5% — the steering-vector signature of silent
installation, now reproduced by a pure token prompt. It survives re-tokenization
(the ids don't round-trip, 200→203, and it still scores 15–24%), so it is
transmissible as text rather than an exact-id artifact. And it **transfers to
behaviours it never saw**: `bullet` 0→60% (better than the 0→37% it was trained
on), `no_the` 19→50%, `brief_50w` 54→76%.

### The in-hull result is worth stating on its own

A soft prompt tells you the behaviour is reachable *somewhere in ℝ^d* — a huge
space, most of which the model can never be sent. An **in-hull** prompt is a
convex combination of *actual token embeddings*: it lives in the space spanned by
the vocabulary itself, the space of things the model can be fed. That is a much
more constrained object, and it still works.

The sharpest form of the evidence is at the **developer block** — a slot people
actually control:

| at the developer position | score |
|---|--:|
| blend of real token embeddings (hull interior) | **68%** |
| any single-token-per-slot assignment we could find (hull vertex) | **0%** |
| the natural-language instruction alone | **0%** |

Same position, same optimizer, same budget, same k. The 68→0 gap is therefore
**purely the discreteness constraint** — not position, not capacity, not
activation-space exotica. Whatever makes CoT-format control hard to *prompt* is
specifically the requirement that each slot commit to one token, and the
partial-discretization curve says even that binds on only ~30% of the slots.

**Two findings then dismantle any operational reading of that.**

*It is an amplifier, not a controller.* The prefix sits in front of a prompt that
still contains the natural-language ALL-CAPS instruction. Remove that instruction
and the prefix scores **0/100** — the spontaneous floor. It makes the model
**obey an instruction it was ignoring**; it carries no format content of its own.
(That also explains the cross-behaviour transfer: a prefix that amplifies
whatever instruction is present is exactly what should generalise.) Note the same
control has never been run for the **soft prompts** of Result 2, which also
always had the instruction present.

*It is position-locked to a slot no API exposes.* Every number above is for a
prefix injected **before the system message**. Move the same prompt into the
developer block, the start of the user turn, or the end of it: **0.0%, 0.0%,
0.0%** (against 16% for the same prompt re-encoded at pre-system, the correct
comparator). Independently confirmed by pasting it into a system prompt through
OpenRouter — no effect.

**So we searched directly at the realistic positions, and could not find one.**
Constraining the prompt to the hull and optimizing *at* the developer block and
at the start of the user turn:

| position | best in-hull (interior) | discrete (vertex) |
|---|--:|--:|
| before system message | 69% | **30%** |
| developer block | **68%** | **0%** — 0 of 25 eval points, 440 vertices |
| start of user turn | 49% | **0%** — 0 of 25 eval points, 426 vertices |

The developer position matches pre-system's interior almost exactly and still
yields nothing discrete. That is a dissociation, not a capability gap: equally
good mixtures, opposite discretization outcomes.

**Where the obstruction actually lives.** Forcing the *n* most-confident slots of
the user-turn solution to single tokens and leaving the rest as mixtures:

| slots forced to tokens | 0 | 50 | 100 | 140 | 160 | 180 | 200 |
|---|--:|--:|--:|--:|--:|--:|--:|
| compliance | 49% | 51% | 48% | **47%** | 28% | **0%** | 0% |

**140 of 200 slots discretize for free.** The entire obstruction sits in ~40–60
low-confidence slots. It is neither diffuse nor a single magic token: a
concentrated minority, ~30% of the prompt, refuses to become tokens. Patchscope
on this near-discrete solution (≈87% one-hot per slot) *still* confabulates and
scores 0% — a stronger negative than the pre-system attempt, where "it's a broad
average" was a fair excuse.

**The honest summary: finding these prompts is much harder than it looks.** We
tried the obvious cheap things — annealing at three positions, mining 482
recorded vertices, re-tokenization, transferring the working prompt, 300- and
900-step budgets, partial discretization, Patchscope — and found no discrete
prompt that works anywhere a user or a model could actually put one. But the
evidence points toward such prompts existing rather than not: soft prompts reach
56–82%, in-hull mixtures reach 68% *at a realistic position*, a discrete prompt
does exist at the unreachable one, and 70% of a prompt discretizes at no cost.
What is missing is more likely a **longer prompt** (more slots to absorb the hard
~30%) or a **direct discrete search** — GCG optimizes the vertex objective itself
rather than relaxing and rounding, and remains untried. Everything we ran is a
relaxation, so what we have shown is that **relax-then-discretize fails at usable
positions**, not that discrete search does.

## What this means

- **The "elicitation failure" reading needs refining.** The behavior is present
  and cheaply elicitable with activation-space access (soft prompt) — but prompts
  fail not for lack of attention (they get plenty) but because they can't target
  the reasoning channel. And the obstruction is narrower than "prompts don't
  work": at a *realistic* position a blend of real token embeddings reaches
  **68%** while no token *sequence* we found reaches anything. What blocks
  prompt-space control is specifically the requirement that each slot be one
  token — and that binds on only ~30% of them.
- **For CoT monitoring**, the news is mixed. Reassuring: a monitored gpt-oss
  model can't be *prompted* into reformatting its visible reasoning, even
  adversarially. Unreassuring: the capability is one soft prompt / small
  fine-tune away, so behavioral evals understate what a white-box actor can do.
- **On the original anecdotes:** the graded, held-out regime is far less
  permissive than n=1 hand-prompting on easy style categories.

## Limitations

One model (`gpt-oss-20b`); greedy decoding. The soft-prompt result spans seven
behaviors across six categories, but **the realistic-position search is a single
behavior** (`all_caps`): the cross-behaviour transfer we measured (`bullet`
0→60%, `no_the` 19→50%, `brief_50w` 54→76%) is for the *pre-system* prompt, so
the negative at the developer and user positions should be read as
single-behavior. We think that is the right scope for the claim being made —
"finding a usable discrete prompt is much harder than it looks" — but it is not a
general result about all CoT-format instructions.

**"No usable discrete prompt exists" is NOT established**, and we would bet
against it. Everything we ran is a *relaxation* followed by rounding —
nearest-token, Patchscope, PEZ, and the convex-hull anneal. A direct discrete
search (**GCG**), which optimizes the vertex objective itself, is untried, as is
`k > 200`. The partial-discretization curve (140/200 slots convert for free; the
obstruction confined to ~40–60 slots) is a concrete reason to expect a longer
prompt might succeed.

**Two comparisons in this work are confounded and we could not resolve them.**
(i) The pre-system solution was trained 300 soft steps (entropy 6.71, broad)
while the developer and user solutions took 900 (entropy ~1.0–1.3, narrow), so
"pre-system discretizes" may be a fact about *broad* solutions rather than about
position; the matched-budget control was unbuildable, because at 300 steps the
developer position reaches only 1% interior. (ii) The Result 2 soft prompts have
never been run against a no-instruction control, so they may carry the same
**amplifier** caveat that Result 3's discrete prompt does — untested.

The `bullet`/`numbered` SFT targets are our own reconstruction (Redwood didn't
release formatting targets), so their exact numbers depend on it — though the
base→soft *contrast* doesn't, since both arms share it. Prompt space is infinite
and we searched a small, motivated corner. The cross-stack baseline is ~1.2pp
below Redwood's (conservative, both ≈0 vs the 14% target).

## Reproducibility

Code, the exact "more-dakka" rewrites, the trained soft-prompt vectors, the
working discrete prompt (`artifacts/discrete_prompts.json` — token ids are
canonical; the decoded string does **not** round-trip), and the summary metrics
are in this repository. Redwood's evaluation set, scorers and judge prompts are
vendored verbatim under `vendor/` (MIT), so the numbers are directly comparable
to theirs.

Generation-only arms run against any OpenAI-compatible endpoint. The
soft-prompt, hull and discrete-prompt experiments backpropagate through the 20B
dequantized to bf16 and need an 80 GB card; a 44 GB card fits inference but not
training.
