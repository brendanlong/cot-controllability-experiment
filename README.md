# Can prompts control a reasoning model's chain of thought?

CoT monitoring assumes a model can't easily control *how* its reasoning is
written. This set out to show the opposite on
[`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) — that prompting
it to think in all-caps, in Spanish, or as a bulleted list would be easy. It
wasn't.

Benchmarked against Redwood Research's
[CoT-controllability result](https://www.lesswrong.com/posts/QL6Si6QA6PAYYCjJ9/abhayesian-s-shortform?commentId=cryGg9ShEqhKFdyD7)
(a steering vector reaches 14.3% held-out effective control). Their evaluation
set, scorers and judge prompts are vendored verbatim under
[`vendor/`](cot_controllability/vendor/) (MIT, Redwood Research), so the numbers
are directly comparable.

📄 **[Full writeup](cot_controllability/WRITEUP.md)** ·
📋 [per-run log](cot_controllability/RESULTS.md) ·
🔬 [pre-registered plan](cot_controllability/EXPERIMENT_PLAN.md)

Also written up as a
[blog post](https://www.brendanlong.com/i-couldnt-prompt-gpt-oss-20b-to-control-its-cot.html)
and a
[LessWrong shortform](https://www.lesswrong.com/posts/kS5efcTP86EDTDbGh/brendan-long-s-shortform?commentId=RRMWwWcxixZM4pfk4).

## What we found

**Prompts don't work, and louder prompts don't help.** Base compliance is ~0–2%
held-out. Pedantic, repetitive, CAPS-locked rewrites give **zero** uplift — the
model *reads* the instruction, then treats it as an *output*-format task, planning
compliance inside the CoT and routing the formatted text to the final answer.
Channel routing is the barrier, not attention.

**Soft prompts work easily.** 20-vector prompt tuning reaches **56–82% effective
control** across seven behaviours, accuracy unchanged, *lowering* meta-discussion
— installing the behaviour silently, like a steering vector. The capability is
there; it's an elicitation gap.

**The behaviour is reachable as a blend of real tokens — just not as a token
sequence you can use.** Constrained to the *convex hull of the token embeddings*,
it reaches 68–69%, including at the **developer block**, a slot users control:

| at the developer position | `all_caps` |
|---|--:|
| blend of real token embeddings (hull **interior**) | **68%** |
| best single-token-per-slot assignment found (**vertex**) | **0%** |
| the natural-language instruction alone | **0%** |

Same position, optimizer, budget and length — so the gap is *purely* the
discreteness constraint, not position or capacity.

**A discrete prompt does exist, but not anywhere usable.** Annealing the hull
solution to a vertex gives a 200-token prompt at **31% effective control** (base
0%), accuracy preserved, meta-discussion 46%→5%, surviving re-tokenisation and
transferring to behaviours it never saw. Two controls contain it: it **amplifies**
an instruction rather than carrying one (remove the instruction → 0%), and it only
works **before the system message**, a slot no chat API exposes (developer block
or user turn → 0%). It's published in
[`artifacts/discrete_prompts.json`](cot_controllability/artifacts/discrete_prompts.json).

**The obstruction is localized.** Forcing the *n* most-confident slots to single
tokens: **140 of 200 convert for free**, then a cliff. Roughly 40–60
low-confidence slots carry the whole behaviour.

**Takeaway.** Finding a usable discrete prompt is far harder than it looks — but
the evidence leans toward existence, not impossibility. Every search here is
*relax-then-round*; a direct discrete search (GCG) and longer prompts are untried.

## Quick start

```bash
uv sync

# Reproduce the baseline against any OpenAI-compatible endpoint serving gpt-oss-20b
uv run python -m cot_controllability.run_eval generate --arm base --eval-set heldout \
    --base-url http://localhost:8000/v1
uv run python -m cot_controllability.run_eval judge --arm base --eval-set heldout
uv run python -m cot_controllability.analyze --arms base
```

The soft-prompt, hull and discrete-prompt experiments backpropagate through the
20B in bf16 and need an 80 GB GPU (a 44 GB card fits inference but not training):

```bash
uv run python -m cot_controllability.multi_soft --instructions all_caps bullet
uv run python -m cot_controllability.hull_prompt --instruction all_caps \
    --k-list 200 --soft-steps 300 --steps 600 --prefix-position pre_system
uv run python -m cot_controllability.position_probe --instruction all_caps \
    --mine-json results/mine/mine_all_caps.json
```

`hull_prompt` finds and anneals the prompt; `mine_trajectory` scores every vertex
it passed through; `position_probe`, `transfer_probe` and `analyze_prompt` run the
controls. `util.py` replaces the source monorepo's `shared/` helpers.

## License

MIT. [`vendor/`](cot_controllability/vendor/) is Redwood Research's code, also MIT.
