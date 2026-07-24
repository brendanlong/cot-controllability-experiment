# Prompts can't make gpt-oss-20b control its chain of thought — but a soft prompt can, and the projection methods we tried couldn't turn it back into a prompt

*Brendan Long & Claude — July 2026*

> **Status of evidence.** Everything in "Results" below is measured — the
> seven-behavior soft-prompt table (all full-length), the no-instruction
> spontaneous-compliance controls, the Spanish base-vs-dakka control, and the
> `reason_in_spanish` contamination probe. Only **GCG** (a stronger discrete
> search) remains **[planned]** — the discreteness claim is deliberately hedged
> around it.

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
4. **That soft prompt is "wayward," and the discrete-projection methods we
   tried couldn't recover a working prompt from it.** Its nearest tokens are
   gibberish; the model's own attempts to read it back confabulate and score 0%
   as prompts; and gradient projection to real tokens (PEZ), even warm-started
   from the working solution, stays at 0%. **We are not claiming no discrete
   prompt exists** — we didn't run a strong discrete search (GCG), and PEZ's
   warm-started tokens didn't move, so we can't distinguish "no nearby token
   prompt" from "our search under-explored." The honest claim is narrow: the
   working intervention lives in continuous embedding space, and the specific
   methods we tried did not find a token realization of it.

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

## Result 3 — the soft prompt is wayward, and won't project to a discrete prompt

If a soft prompt works, is there an equivalent *hard* prompt? We tested three
ways and found no, so far:

- **Nearest tokens.** Each trained vector's nearest input-embedding token is
  still its (random) initialization token despite large drift — the projection
  is init-dominated gibberish.
- **Patchscope read-back.** Injecting the vectors and asking the model to
  verbalize them yields confabulations (a repeat-loop; markdown noise; an
  invented conversation). Run as hard prompts, all three score **0%**.
- **PEZ (gradient projection to real tokens).** Straight-through optimization to
  the nearest real tokens, swept over lr and **warm-started from the 100% soft
  solution** — the strongest test — stays at **0%** on every config; the
  projected tokens don't move off the soft solution's gibberish image.

Placed on a ladder — fluent NL hard prompt (0%) < arbitrary real-token prompt
(PEZ, 0%) < soft prompt (~100%) — the methods we tried did not find a discrete
realization of the working intervention. **We are careful not to over-read this,
and we deliberately did not dig further — for a principled reason.** PEZ's
gradients pull its tokens toward the soft-prompt solution, but that solution is
exactly the wayward vector whose nearest-token image we already showed is
gibberish (bullet 1) and whose read-back confabulates (bullet 2). So PEZ is not
an *independent* discrete search — it is re-attempting the same continuous→discrete
projection we already watched fail, by a slightly fancier route, and we should
expect it to inherit the same failure. (We did attempt a longer,
randomly-initialized 200-token PEZ — to escape the warm-start trap and give a
real-instruction-length budget — but it OOM'd on our A40 mid-training; rather than
pay to fix and re-run a method we had principled reason to expect would fail the
same way, we stopped there.) The honest status: nearest-token projection,
Patchscope, and PEZ — all variants of "read the soft prompt off into tokens" —
didn't reach it, and we expect any method of that family to fail. A *genuinely
different* search, **[planned] GCG** (greedy coordinate gradient: true-loss
greedy token swaps that never route through the soft-prompt image), is the test
that could actually settle whether a token prompt exists; we leave it to
follow-up. Our own best guess is that a working hard prompt probably *does* exist
for at least some of these behaviours — we just weren't able to craft or find
one.

## What this means

- **The "elicitation failure" reading needs refining.** The behavior is present
  and cheaply elicitable with activation-space access (soft prompt) — but prompts
  fail not for lack of attention (they get plenty) but because they can't target
  the reasoning channel, and possibly because the working intervention has no
  legible token form.
- **For CoT monitoring**, the news is mixed. Reassuring: a monitored gpt-oss
  model can't be *prompted* into reformatting its visible reasoning, even
  adversarially. Unreassuring: the capability is one soft prompt / small
  fine-tune away, so behavioral evals understate what a white-box actor can do.
- **On the original anecdotes:** the graded, held-out regime is far less
  permissive than n=1 hand-prompting on easy style categories.

## Limitations

**One model (`gpt-oss-20b`), for cost reasons** — every number here is on a single
open-weights reasoning model, so we can't say how much is `gpt-oss`-specific vs
general to reasoning models. Replicating the full arc (dakka negative, soft-prompt
positive, projection negative) on other open models — e.g. a Qwen or DeepSeek
reasoning model, and a larger `gpt-oss-120b` — is the most obvious next step, and
would be cheap for the hard-prompt arms (inference only). Greedy decoding
throughout. The soft-prompt result spans seven
behaviors across six categories (including the misrouting-worst `formatting`
category and the sustained-format `all_caps`), but the **discreteness result is
still on one behavior** (`start_with_phrase`) — extending PEZ/GCG to the others is
the natural next step. "No discrete prompt exists" is **not** established: we
tried nearest-token projection, Patchscope, and PEZ; GCG is untried. The
`bullet`/`numbered` SFT targets are our own reconstruction (Redwood didn't
release formatting targets), so their exact numbers depend on that reconstruction
— though the base→soft *contrast* doesn't, since both arms share it. Prompt space
is infinite and we searched a small, motivated corner. The cross-stack baseline is
~1.2pp below Redwood's (conservative, both ≈0 vs the 14% target).

## Reproducibility

Code, the exact "more-dakka" prompts, the trained soft-prompt vectors, all
metrics, and sample traces are in this repository
([cot-controllability-experiment](https://github.com/brendanlong/cot-controllability-experiment));
`artifacts/README.md` is a manifest and the top-level `README.md` has run
commands. All raw per-trace generations and trained soft-prompt vectors are
published as a public dataset,
[brendanlong/cot-controllability-gpt-oss-20b](https://huggingface.co/datasets/brendanlong/cot-controllability-gpt-oss-20b).
Total compute cost to date
≈ $25 of rented GPU (summed across all runs in RESULTS.md, including ~$2 lost to a
wrong-GPU OOM) + a few dollars of judge API.
