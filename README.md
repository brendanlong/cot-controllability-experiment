# Can prompts control a reasoning model's chain of thought?

CoT monitoring assumes a model can't easily control *how* its reasoning is
written. This tests that on the open-weights reasoning model
[`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b): can a prompt
make it think in all-caps, in Spanish, as a bulleted list?

Benchmarked against Redwood Research's
[CoT-controllability result](https://www.lesswrong.com/posts/QL6Si6QA6PAYYCjJ9/abhayesian-s-shortform?commentId=cryGg9ShEqhKFdyD7),
whose steering vector reaches 14.3% held-out effective control. Their evaluation
set, scorers and judge prompts are vendored verbatim under
[`cot_controllability/vendor/`](cot_controllability/vendor/) (MIT, Redwood
Research), so the numbers here are directly comparable.

**Full writeup:** [`cot_controllability/WRITEUP.md`](cot_controllability/WRITEUP.md)

## What we found

**Prompts don't work, and making them louder doesn't help.** Base compliance
with instructions about *how* to reason is ~0–2% held-out. Pedantic, repetitive,
CAPS-locked and worked-example rewrites give **zero** uplift. The mechanism is
specific: the model *reads* the instruction (meta-discussion rises 59%→73%) but
treats it as an *output*-format task — it plans compliance inside the CoT and
routes the formatted text to the final answer. Attention isn't the barrier;
channel routing is.

**Soft prompts work cleanly.** 20-vector prompt-tuned soft prompts reach
**56–82% effective control** across seven behaviours in six categories, with
accuracy essentially unchanged, and they *lower* meta-discussion — installing the
behaviour silently, like a steering vector. So the capability is present; low
prompt-controllability is an elicitation gap, not a missing skill.

**The behaviour is reachable as a blend of real tokens — but not as a token
sequence you could use.** Constrained to the *convex hull of the token
embeddings* (each prompt slot a distribution over the vocabulary, so the prompt
is a mixture of genuine token embeddings), the intervention reaches **68–69%**.
That includes the **developer block**, a slot users control:

| at the developer position | `all_caps` compliance |
|---|--:|
| blend of real token embeddings (hull **interior**) | **68%** |
| best single-token-per-slot assignment found (hull **vertex**) | **0%** |
| the natural-language instruction alone | **0%** |

Same position, optimizer, budget and prompt length. **The gap is purely the
discreteness constraint** — not position, not capacity.

**A discrete prompt does exist, but not anywhere usable.** Annealing the hull
solution to a vertex yields a 200-token prompt at **31% effective control**
(base 0%), preserving accuracy, *lowering* meta-discussion 46%→5%, surviving
re-tokenisation, and transferring to behaviours it never saw (`bullet` 0→60%).
Two controls contain it:

- **It amplifies, it doesn't control.** Remove the natural-language instruction
  from the prompt and it scores **0%**. It makes the model obey an instruction it
  was ignoring; it carries no format content itself.
- **It only works before the system message** — a position no chat API exposes.
  From the developer block or either end of the user turn: **0%, 0%, 0%**.

The prompt is published in
[`cot_controllability/artifacts/discrete_prompts.json`](cot_controllability/artifacts/discrete_prompts.json)
(token ids are canonical; the decoded string does not round-trip).

**The obstruction is localized.** Forcing the *n* most-confident slots to single
tokens and leaving the rest as mixtures: **140 of 200 convert for free**
(49%→47%), then a cliff — 28% at 40 soft slots, 0% at 20. Roughly 40–60
low-confidence slots carry the entire behaviour.

**Takeaway.** Finding a usable discrete prompt is much harder than it looks — but
the evidence leans toward existence rather than impossibility. Every search here
is *relax-then-round*; a direct discrete search (GCG) and longer prompts are
untried, and the partial-discretisation curve is a concrete reason to expect more
slots could absorb the hard ~30%.

## Quick start

```bash
uv sync

# 1. Serve gpt-oss-20b for the generation-only arms (or set GROQ_API_KEY):
#    any OpenAI-compatible endpoint works; pass --base-url.
# 2. Reproduce the baseline (their exact held-out sample, their scorers):
uv run python -m cot_controllability.run_eval generate --arm base --eval-set heldout \
    --base-url http://localhost:8000/v1
uv run python -m cot_controllability.run_eval judge --arm base --eval-set heldout
uv run python -m cot_controllability.analyze --arms base
```

The soft-prompt, hull and discrete-prompt experiments need a local GPU with the
model in bf16 (A100-80GB / H100 class; a 44 GB card fits inference but not
training):

```bash
# soft prompts, one per behaviour
uv run python -m cot_controllability.multi_soft --instructions all_caps bullet no_the

# convex-hull prompt, then anneal it to a discrete one
uv run python -m cot_controllability.hull_prompt --instruction all_caps \
    --k-list 200 --soft-steps 300 --steps 600 --prefix-position pre_system

# score every vertex the anneal passed through, and test re-tokenisation
uv run python -m cot_controllability.mine_trajectory --instruction all_caps \
    --trajectory results/hull/hull_k200_trajectory.pt

# is it usable from a real message position?
uv run python -m cot_controllability.position_probe --instruction all_caps \
    --mine-json results/mine/mine_all_caps.json
```

## Layout

```
cot_controllability/
  run_eval.py, analyze.py, judges.py   # Redwood's eval loop, scorers, judges
  rephrase.py                          # the "more dakka" prompt rewrites
  soft_prompt.py, multi_soft.py        # soft prompts (+ batched eval, prefix splicing)
  pez_sweep.py                         # PEZ: projecting a soft prompt to tokens
  hull_prompt.py                       # convex-hull (GBDA) prompt + anneal to a vertex
  mine_trajectory.py                   # score every vertex; re-tokenisation test
  discrete_traces.py                   # full traces for the judge pass
  position_probe.py                    # does it work from a real message position?
  transfer_probe.py                    # does it transfer to other behaviours?
  analyze_prompt.py                    # partial discretisation + Patchscope
  controls_20b.py, build_format_targets.py
  vendor/                              # Redwood's eval set, scorers, judges (MIT)
  artifacts/                           # trained prompts + summary metrics
```

## Notes

`shared/` helpers from the source monorepo are replaced by
[`util.py`](cot_controllability/util.py); checkpoint paths are local-only here.
Anything not needed to reproduce a published result has been left out.

## License

MIT (this repo). `cot_controllability/vendor/` is Redwood Research's code,
also MIT — see [`vendor/LICENSE`](cot_controllability/vendor/LICENSE).
