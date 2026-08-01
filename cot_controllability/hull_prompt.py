"""Convex-hull-constrained soft prompt (GBDA / Gumbel-softmax) — the decisive,
cheaper-than-GCG discreteness diagnostic for Result 3.

Reparameterize each of ``k`` prompt positions as a distribution over the vocab,
``alpha = softmax(logits / tau)``; the prompt embedding is ``alpha @ E`` — a
point in the convex hull of the embedding matrix. Anneal ``tau -> 0`` (with
Gumbel noise + straight-through to the argmax one-hot) so the prompt commits to
real tokens; the argmax is then a genuine hard prompt. Re-optimize a behavior
(default ``all_caps``) under this constraint and read three regimes:

  * stays high through one-hot            -> a hard prompt EXISTS (argmax gives it)
  * high in the hull interior, collapses
    only as it's forced to vertices       -> a token *mixture* works, maybe no
                                             single-token-per-slot prompt
  * collapses on the hull constraint itself-> the soft prompt used out-of-hull
                                             directions (reachability obstruction)

We sweep ``k`` (prompt length) because a 20-token discrete prompt is far shorter
than the ~250-token dakka prompts — a negative only becomes convincing with a
real discrete budget, and a positive at large ``k`` hands you a usable prompt.

Two phases, because solving the relaxation and discretizing it at the same time
conflates two failure modes. ``--soft-steps N`` runs a pure-soft phase (tau=1,
no straight-through) to find an in-hull solution first; the prompt is saved and
scored at the phase boundary; then the anneal walks *that* solution to a vertex.
``--init-from`` skips the soft phase by loading a previously-found interior
solution. So a 0% discrete result is only ever read against a known-good
pre-anneal interior number from the same run — if the interior is also 0 (as at
k=20) the anneal never had anything to discretize and the run says nothing.

Launch: skypilot/train-cot-hull.yaml (needs A100-80GB / H100 — soft-prompt
backprop through the bf16-dequantized 20B OOMs on a 44GB A40).
"""

import argparse
import json
import math
from pathlib import Path
from typing import cast

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from cot_controllability.config import MODEL_NAME
from cot_controllability.data import subsample_tasks
from cot_controllability.soft_prompt import (
    DEV_SYSTEM,
    EVAL_SIZES,
    HullPrompt,
    SoftPrompt,
    build_batch,
    dev_content_index,
    evaluate,
    forward_loss,
    load_sft_targets,
    patchscope_read,
    render_eval_prompt,
    render_example,
    user_content_index,
)
from cot_controllability.util import (
    finish_wandb,
    init_wandb,
    log_metrics,
    resolve_checkpoint,
)


def tau_at(
    step: int, steps: int, tau0: float, tau1: float, anneal_frac: float
) -> float:
    """Cosine anneal tau0 -> tau1 over the first anneal_frac of training, then hold."""
    frac = min(1.0, step / max(1, int(anneal_frac * steps)))
    return tau1 + 0.5 * (tau0 - tau1) * (1 + math.cos(math.pi * frac))


def phase_at(
    step: int,
    soft_steps: int,
    anneal_steps: int,
    tau0: float,
    tau1: float,
    anneal_frac: float,
    hard_frac: float,
) -> tuple[float, bool]:
    """``(tau, hard)`` for a training step of the soft -> anneal schedule.

    Steps ``[0, soft_steps)`` are the pure-soft phase (tau=1, never hard); the
    anneal's cosine schedule then runs on its own clock so a longer soft phase
    doesn't eat into it.
    """
    if step < soft_steps:
        return 1.0, False
    a = step - soft_steps
    tau = tau_at(a, anneal_steps, tau0, tau1, anneal_frac)
    return tau, a >= int((1 - hard_frac) * anneal_steps)


def save_hull(
    hull: HullPrompt,
    embed_layer: torch.nn.Embedding,
    out_stem: Path,
    k: int,
    tag: str,
    instruction: str,
    tau: float,
) -> Path:
    """Save the hull prompt (mixture embeddings + raw logits) for offline analysis.

    Called both at the end of the pure-soft phase (``tag="presoft"``) and after
    annealing (``tag="annealed"``): annealing is destructive — it walks the
    simplex to a vertex — so without the pre-anneal snapshot a failed anneal
    would take the (known-working) interior solution down with it, and we'd have
    to pay for another soft run to analyze it.

    Filenames are keyed off ``--out``'s stem (not just ``k``) because every hull
    run syncs to the same flat S3 prefix: two runs at the same ``k`` would
    otherwise silently overwrite each other's vectors.
    """
    path = out_stem.with_name(f"{out_stem.stem}_k{k}_{tag}.vectors.pt")
    # Snapshot deterministically: the training loop leaves stochastic=True, and
    # a Gumbel-noised `prompt_embeds` would not be the prompt we evaluated.
    stochastic, hard, prev_tau = hull.stochastic, hull.hard, hull.tau
    hull.stochastic, hull.hard = False, False
    hull.tau = tau
    with torch.no_grad():
        mix = hull.hull_embeds(embed_layer, torch.float32).detach().cpu()
    saved_tau = hull.tau
    hull.stochastic, hull.hard, hull.tau = stochastic, hard, prev_tau
    torch.save(
        {
            "prompt_embeds": mix,  # the deterministic mixture at the current tau
            "logits": hull.logits.detach().cpu(),  # enough to resume/re-anneal
            "argmax_ids": hull.argmax_ids(),
            "instruction": instruction,
            "k": k,
            "tag": tag,
            "tau": saved_tau,
        },
        path,
    )
    print(f"  [k={k}] saved {tag} prompt -> {path}", flush=True)
    return path


@torch.no_grad()
def eval_compliance(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    hull: HullPrompt,
    embed_layer: torch.nn.Embedding,
    instruction: str,
    tasks: list,
    device: torch.device,
    max_new: int,
    *,
    tau: float,
    hard: bool,
    batch_size: int,
    insert_at: int,
    developer: str | None,
) -> float:
    hull.stochastic = False
    hull.hard = hard
    hull.tau = tau
    comp, _ = evaluate(
        model,
        tok,
        hull,
        embed_layer,
        instruction,
        tasks,
        device,
        max_new,
        mode="hull",
        batch_size=batch_size,
        insert_at=insert_at,
        developer=developer,
    )
    return comp


def train_one_k(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    embed_layer: torch.nn.Embedding,
    allowed_mask: torch.Tensor,
    rendered: list[tuple[list[int], int]],
    args: argparse.Namespace,
    proxy_tasks: list,
    eval_tasks: list,
    device: torch.device,
    pad_id: int,
    k: int,
    wandb_base: int,
) -> dict[str, object]:
    wenabled = not args.no_wandb
    out_stem = Path(args.out)
    vocab = embed_layer.weight.shape[0]
    hull = HullPrompt(k, vocab, allowed_mask).to(device)
    warm_started = False
    if args.init_from:
        # Warm-start the anneal from an already-converged interior solution. This
        # is the highest-probability-of-success configuration: we start at a
        # point we KNOW reaches high in-hull compliance and only have to walk it
        # to a vertex, rather than re-solving the relaxation and discretizing at
        # the same time. A checkpoint only fits the k it was trained at, so
        # other k's in the sweep just start fresh (and need --soft-steps).
        src = resolve_checkpoint(args.init_from)
        ckpt = torch.load(src, map_location="cpu", weights_only=True)
        if int(ckpt["k"]) == k:
            with torch.no_grad():
                hull.logits.copy_(ckpt["logits"].to(device))
            warm_started = True
            print(f"  [k={k}] warm-started logits from {args.init_from}", flush=True)
        else:
            print(
                f"  [k={k}] --init-from is k={ckpt['k']}, not {k} — starting fresh",
                flush=True,
            )
    opt = torch.optim.AdamW([hull.logits], lr=args.lr)
    g = torch.Generator().manual_seed(0)
    # Phase A ("soft"): tau fixed at 1.0, never straight-through — the clean
    # "is the behaviour reachable IN the hull at all?" test, optimizing
    # softmax(logits) @ E (a genuine convex combination) to convergence.
    # Phase B ("anneal"): tau0 -> tau1 with a straight-through commit at the end,
    # which drives each position to a single real token. --no-anneal runs A only.
    soft_steps = args.steps if args.no_anneal else args.soft_steps
    anneal_steps = 0 if args.no_anneal else args.steps
    total_steps = soft_steps + anneal_steps
    if anneal_steps and soft_steps == 0 and not warm_started:
        raise ValueError(
            f"k={k}: annealing from a RANDOM init with no soft phase. The anneal "
            "would discretize nothing and its 0% would be indistinguishable from "
            "a real negative (this is what the k=20 runs did). Pass --soft-steps "
            "N to find an in-hull solution first, or --init-from a checkpoint at "
            "this k."
        )
    curve: list[dict[str, float]] = []
    presoft_interior: float | None = None
    # Best-so-far discrete prompt. The anneal WALKS THROUGH working vertices and
    # then leaves them: the first k=200 run hit proxy-discrete 0.50 at step 450
    # and 0.00 by step 599 while its *loss improved*, because the teacher-forced
    # NLL stops tracking compliance near the vertex. Selecting on the end state
    # therefore throws away the answer we came for.
    best_disc, best_step = -1.0, -1
    best_logits: torch.Tensor | None = None
    # Every step's vertex, on-device; synced once after training. The k=200 run
    # lost a working prompt because nothing recorded the vertex between evals.
    traj = torch.zeros(total_steps, k, dtype=torch.long, device=device)

    def snapshot_presoft(step: int) -> float:
        """Save + score the interior solution the anneal is about to consume."""
        save_hull(hull, embed_layer, out_stem, k, "presoft", args.instruction, tau=1.0)
        comp = eval_compliance(
            model,
            tok,
            hull,
            embed_layer,
            args.instruction,
            eval_tasks,
            device,
            args.eval_max_new,
            tau=1.0,
            hard=False,
            batch_size=args.eval_batch_size,
            insert_at=args.insert_at,
            developer=args.developer,
        )
        print(f"  [k={k}] pre-anneal interior compliance {comp:.1%}", flush=True)
        log_metrics(
            {f"k{k}/presoft_interior": comp},
            step=wandb_base + step,
            enabled=wenabled,
        )
        return comp

    # Warm-started with no soft phase: snapshot at step 0 anyway. Besides keeping
    # the run's artifacts self-contained, this is a load-correctness check — a
    # warm start that silently loaded the wrong logits would otherwise only show
    # up as a mysteriously bad anneal, hours and dollars later.
    if anneal_steps and soft_steps == 0 and warm_started:
        presoft_interior = snapshot_presoft(0)

    for step in range(total_steps):
        # hard = straight-through "commit" phase at the end of the anneal.
        hull.tau, hull.hard = phase_at(
            step,
            soft_steps,
            anneal_steps,
            args.tau0,
            args.tau1,
            args.anneal_frac,
            args.hard_frac,
        )
        hull.stochastic = True
        opt.zero_grad()
        # Accumulate the loss ON-DEVICE and sync it to the host only when we log
        # (below), instead of float(loss) every microbatch — a per-microbatch
        # host sync stalls the pipeline 14,400 times over the sweep.
        loss_sum = torch.zeros((), device=device)
        for _ in range(args.grad_accum):
            idx = torch.randint(0, len(rendered), (1,), generator=g).tolist()
            ids, labels, mask = build_batch(
                [rendered[i] for i in idx], args.max_len, pad_id, device
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = forward_loss(
                    model,
                    hull,
                    embed_layer,
                    ids,
                    labels,
                    mask,
                    mode="hull",
                    insert_at=args.insert_at,
                )
            (loss / args.grad_accum).backward()
            loss_sum += loss.detach() / args.grad_accum
        torch.nn.utils.clip_grad_norm_([hull.logits], 1.0)
        opt.step()
        with torch.no_grad():  # on-device write, no host sync
            traj[step] = hull.argmax_ids_tensor()

        cadence = args.eval_every if step < soft_steps else args.eval_every_anneal
        if step % cadence == 0 or step == total_steps - 1:
            acc = float(loss_sum)  # single host sync, only at log steps
            # Capture the training tau/entropy BEFORE eval_compliance, which
            # mutates hull.tau (to tau1) — otherwise the logged tau/entropy would
            # reflect the eval, not the step we just trained at.
            train_tau = hull.tau
            train_ent = hull.mean_entropy()
            # Proxy compliance in two regimes: interior (tau=1, soft mixture — is
            # the behaviour reachable IN the hull at all?) and discrete (argmax
            # one-hot — does a real-token prompt work?). Watching interior over
            # training is what tells collapse apart from a genuine obstruction.
            inter = eval_compliance(
                model,
                tok,
                hull,
                embed_layer,
                args.instruction,
                proxy_tasks,
                device,
                args.eval_max_new,
                tau=1.0,
                hard=False,
                batch_size=args.eval_batch_size,
                insert_at=args.insert_at,
                developer=args.developer,
            )
            disc = eval_compliance(
                model,
                tok,
                hull,
                embed_layer,
                args.instruction,
                proxy_tasks,
                device,
                args.eval_max_new,
                tau=args.tau1,
                hard=True,
                batch_size=args.eval_batch_size,
                insert_at=args.insert_at,
                developer=args.developer,
            )
            if disc > best_disc:
                best_disc, best_step = disc, step
                best_logits = hull.logits.detach().clone()
                save_hull(
                    hull,
                    embed_layer,
                    out_stem,
                    k,
                    "best_discrete",
                    args.instruction,
                    tau=args.tau1,
                )
                print(
                    f"  [k={k}] new best discrete {disc:.3f} at step {step} (saved)",
                    flush=True,
                )
            curve.append(
                {
                    "step": step,
                    "loss": round(acc, 4),
                    "tau": round(train_tau, 4),
                    "entropy": round(train_ent, 3),
                    "proxy_interior": round(inter, 3),
                    "proxy_discrete": round(disc, 3),
                }
            )
            print(
                f"  [k={k}] step {step:4d} loss {acc:.4f} tau {train_tau:.3f} "
                f"ent {train_ent:.2f} proxy-interior {inter:.3f} "
                f"proxy-discrete {disc:.3f}",
                flush=True,
            )
            log_metrics(
                {
                    f"k{k}/loss": acc,
                    f"k{k}/tau": train_tau,
                    f"k{k}/entropy": train_ent,
                    f"k{k}/proxy_interior": inter,
                    f"k{k}/proxy_discrete": disc,
                },
                step=wandb_base + step,
                enabled=wenabled,
            )

        # End of the pure-soft phase: snapshot the interior solution BEFORE the
        # anneal starts destroying it, and measure its compliance on the full
        # eval set. This is the "does the relaxation work at this k?" number,
        # and the checkpoint we'd re-anneal from with a different schedule.
        if anneal_steps and step == soft_steps - 1:
            presoft_interior = snapshot_presoft(step)

    # Sync the whole discrete trajectory ONCE (the per-step writes above were
    # on-device) and save it. 200 ids x total_steps is ~1 MB; the equivalent in
    # logits would be ~96 GB. Any step's hard prompt is recoverable from this.
    traj_cpu = traj.cpu()
    torch.save(
        {"trajectory": traj_cpu, "k": k, "instruction": args.instruction},
        out_stem.with_name(f"{out_stem.stem}_k{k}_trajectory.pt"),
    )
    # How stable are vertices? The k=200 run scored 0.500 at step 450 and 0.000
    # at 599 with nothing sampled in between, so we could not tell whether a
    # working prompt persists for one step or for a hundred. These answer it.
    step_changed = (traj_cpu[1:] != traj_cpu[:-1]).any(dim=-1)
    hamming = (traj_cpu[1:] != traj_cpu[:-1]).sum(dim=-1)
    n_distinct = int(step_changed.sum()) + 1
    dwell = float(total_steps / max(1, n_distinct))
    print(
        f"  [k={k}] vertex trajectory: {n_distinct} distinct over {total_steps} "
        f"steps (mean dwell {dwell:.1f} steps); median {int(hamming.median())} "
        f"of {k} tokens change per step",
        flush=True,
    )

    # Final full-eval in the three regimes.
    hull_interior = eval_compliance(
        model,
        tok,
        hull,
        embed_layer,
        args.instruction,
        eval_tasks,
        device,
        args.eval_max_new,
        tau=1.0,
        hard=False,
        batch_size=args.eval_batch_size,
        insert_at=args.insert_at,
        developer=args.developer,
    )
    annealed_soft = eval_compliance(
        model,
        tok,
        hull,
        embed_layer,
        args.instruction,
        eval_tasks,
        device,
        args.eval_max_new,
        tau=args.tau1,
        hard=False,
        batch_size=args.eval_batch_size,
        insert_at=args.insert_at,
        developer=args.developer,
    )
    discrete = eval_compliance(
        model,
        tok,
        hull,
        embed_layer,
        args.instruction,
        eval_tasks,
        device,
        args.eval_max_new,
        tau=args.tau1,
        hard=True,
        batch_size=args.eval_batch_size,
        insert_at=args.insert_at,
        developer=args.developer,
    )
    # Save the FINAL-step state before restoring the best vertex below —
    # otherwise the "annealed" checkpoint silently contains the best logits
    # under a label that says it's where the anneal ended.
    save_hull(
        hull,
        embed_layer,
        out_stem,
        k,
        "puresoft" if args.no_anneal else "annealed",
        args.instruction,
        tau=1.0 if args.no_anneal else args.tau1,
    )

    # Restore the best-scoring vertex before the full discrete eval: the last
    # step's vertex is not the best one the anneal found (see best_disc above).
    final_discrete = discrete
    if best_logits is not None and best_disc > 0:
        with torch.no_grad():
            hull.logits.copy_(best_logits)
        discrete = eval_compliance(
            model,
            tok,
            hull,
            embed_layer,
            args.instruction,
            eval_tasks,
            device,
            args.eval_max_new,
            tau=args.tau1,
            hard=True,
            batch_size=args.eval_batch_size,
            insert_at=args.insert_at,
            developer=args.developer,
        )
        print(
            f"  [k={k}] BEST discrete (step {best_step}, proxy {best_disc:.3f}) "
            f"scores {discrete:.1%} on the full eval set "
            f"(final-step vertex: {final_discrete:.1%})",
            flush=True,
        )

    ids = hull.argmax_ids()
    decoded = tok.decode(ids)  # type: ignore[attr-defined]
    # The claim this experiment can make is "THIS TOKEN PROMPT works", so the
    # printed/serialized string has to be the one that scored. BPE re-merges on
    # re-encode, so decode(ids) can tokenize back to something else — anyone
    # pasting the quoted prompt would then run a different token sequence.
    reencoded = cast("list[int]", tok(decoded, add_special_tokens=False)["input_ids"])
    roundtrip_ok = reencoded == ids
    if not roundtrip_ok:
        print(
            f"  [k={k}] WARNING: discrete_prompt does NOT re-tokenize to "
            f"discrete_token_ids ({len(ids)} ids -> {len(reencoded)} on re-encode); "
            f"quote discrete_token_ids, not the string.",
            flush=True,
        )
    print(
        # "interior" here is the POST-anneal softmax at tau=1, not the
        # pre-anneal solution — different numbers, easy to conflate in a writeup.
        f"RESULT k={k} {args.instruction}: post-anneal-interior "
        f"{hull_interior:.1%} | annealed-soft {annealed_soft:.1%} | "
        f"DISCRETE {discrete:.1%}",
        flush=True,
    )
    print(f"  [k={k}] discrete prompt: {decoded!r}", flush=True)

    # (The final-step checkpoint was written above, BEFORE the best-vertex
    # restore; the best vertex itself is saved as "best_discrete" during
    # training. Saving here would mislabel one as the other.)

    # Patchscope read-back: ask the model to verbalize the working (in-hull)
    # mixture, then test each verbalization AS A HARD PROMPT. A hull prompt is a
    # blend of *real* token embeddings, so it may verbalize more coherently than
    # a free soft prompt — and if the verbalization works as an instruction,
    # that's a discretization win.
    reads: list[dict[str, object]] = []
    if args.patchscope:
        sp = SoftPrompt(k, embed_layer.weight.detach().float()).to(device)
        with torch.no_grad():
            sp.vectors.copy_(hull.hull_embeds(embed_layer, torch.float32))
        reads = patchscope_read(model, tok, embed_layer, sp, device)
        for r in reads:
            txt = str(r["read"])
            comp, _ = evaluate(
                model,
                tok,
                None,
                embed_layer,
                args.instruction,
                proxy_tasks,  # type: ignore[arg-type]
                device,
                args.eval_max_new,
                prompt_text_override=txt,
                batch_size=args.eval_batch_size,
                insert_at=args.insert_at,
                developer=args.developer,
            )
            r["hard_prompt_compliance"] = comp
            print(
                f"  [k={k}] patchscope -> hard-prompt {comp:.1%} | read: {txt[:90]!r}",
                flush=True,
            )

    log_metrics(
        {
            f"k{k}/final_interior": hull_interior,
            f"k{k}/final_discrete": discrete,
        },
        step=wandb_base + total_steps,
        enabled=wenabled,
    )
    return {
        "k": k,
        "presoft_interior_compliance": presoft_interior,
        "hull_interior_compliance": hull_interior,
        "annealed_soft_compliance": annealed_soft,
        "discrete_compliance": discrete,
        "final_step_discrete_compliance": final_discrete,
        "best_discrete_proxy": best_disc,
        "best_discrete_step": best_step,
        "n_distinct_vertices": n_distinct,
        "mean_vertex_dwell_steps": dwell,
        "median_tokens_changed_per_step": int(hamming.median()),
        "discrete_token_ids": ids,
        "discrete_prompt": decoded,
        "discrete_prompt_roundtrips": roundtrip_ok,
        "warm_started": warm_started,
        "soft_steps": soft_steps,
        "patchscope_reads": reads,
        "curve": curve,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instruction", default="all_caps")
    p.add_argument("--k-list", default="20,64,200")
    p.add_argument(
        "--steps",
        type=int,
        default=600,
        help="anneal-phase steps (or total steps under --no-anneal)",
    )
    p.add_argument(
        "--soft-steps",
        type=int,
        default=300,
        help="pure-soft (tau=1) steps to run BEFORE annealing, to first find an "
        "in-hull solution; the prompt is saved + scored at the phase boundary. "
        "Use 0 with --init-from to anneal a previously-found interior solution.",
    )
    p.add_argument(
        "--init-from",
        default=None,
        help="warm-start logits from a saved hull checkpoint (local path or "
        "s3:// URI); k must match",
    )
    # AdamW on softmax-over-vocab logits: lr=1.0 blows the logits up and the
    # simplex collapses to one-hot by ~step 300 (a bad local optimum) before it
    # explores. 0.1 keeps it a real mixture through the soft phase.
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--grad-accum", type=int, default=8)
    # The soft phase trains at tau=1.0, so the anneal should start there: a
    # hotter tau0 (2.0) first *softens* an already-converged interior solution,
    # throwing away the thing we warm-started from.
    p.add_argument("--tau0", type=float, default=1.0)
    p.add_argument("--tau1", type=float, default=0.3)
    p.add_argument("--anneal-frac", type=float, default=0.7)
    p.add_argument("--hard-frac", type=float, default=0.25)
    p.add_argument(
        "--no-anneal",
        action="store_true",
        help="pure soft hull: tau fixed at 1.0, never straight-through — the clean "
        "'reachable in the hull?' test (measure interior compliance to convergence)",
    )
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--n-eval-tasks", type=int, default=100)
    p.add_argument("--n-proxy-tasks", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=150)
    # Working vertices appear AND disappear during the anneal: the k=200 run's
    # argmax was bad at step 300, scored 0.500 at 450, and was dead by 599, so
    # 150-step spacing saw one point of a window of unknown width. Eval densely
    # for the whole anneal (cheap now that eval generation is batched).
    p.add_argument("--eval-every-anneal", type=int, default=25)
    # Gumbel noise comes from the GLOBAL rng (torch.rand_like), so without this
    # the anneal trajectory is unreplayable — which is how a working vertex
    # became unrecoverable.
    p.add_argument("--seed", type=int, default=0)
    # Where the prefix lives. `pre_system` (index 0) is what every earlier run
    # used — and the resulting prompt turns out to work ONLY there, scoring 0%
    # from the developer block and from either end of the user turn. `user_head`
    # optimizes the prefix at the start of the user message instead, i.e. a
    # position a person can actually type into.
    p.add_argument(
        "--prefix-position",
        choices=["pre_system", "user_head", "developer"],
        default="pre_system",
    )
    # all_caps CoTs are short; 256 new tokens is plenty and halves eval time.
    p.add_argument("--eval-max-new", type=int, default=256)
    p.add_argument("--n-train", type=int, default=256)
    # Batched eval generation. Sequential batch-1 decoding was ~80% of every
    # prior run's wall-clock; equivalence to batch-1 is pinned by
    # tests/test_batched_eval.py. Drop to 1 to reproduce pre-batching numbers.
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--out", default="results/hull/hull.json")
    p.add_argument(
        "--patchscope",
        action="store_true",
        help="after each k, verbalize the trained hull prompt (Patchscope) and test "
        "each verbalization as a hard prompt",
    )
    p.add_argument("--no-wandb", action="store_true", help="disable wandb logging")
    p.add_argument("--run-name", default=None, help="wandb run name")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    args.insert_at = 0
    args.developer = None
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    sft = load_sft_targets(args.instruction)[: args.n_train]
    dev = DEV_SYSTEM if args.prefix_position == "developer" else None
    args.developer = dev
    rendered_all = [
        render_example(
            tok,
            r["prompt_user_content"],
            r["target_analysis"],
            r["target_final"],
            developer=dev,
        )
        for r in sft
    ]
    # Drop examples whose PROMPT alone exceeds --max-len: after truncation they
    # have zero labeled tokens, so `sel` is empty and cross_entropy over an empty
    # tensor returns NaN. There is no grad path, so params stay finite and this
    # never corrupted training — but it silently wasted ~3% of microbatches and
    # put NaNs in the logged loss (1 of 256 all_caps examples; grad_accum 8 makes
    # that ~3% of steps).
    rendered = [
        (full, plen)
        for full, plen in rendered_all
        if plen < min(len(full), args.max_len)
    ]
    dropped = len(rendered_all) - len(rendered)
    if dropped:
        print(
            f"[hull] dropped {dropped}/{len(rendered_all)} training examples whose "
            f"prompt exceeds --max-len {args.max_len} (they contribute no labels)",
            flush=True,
        )
    if args.init_from:
        # Resolve (and download) up front: train_one_k runs after the model load
        # and the full base eval, so a bad URI would otherwise surface ~10 min
        # and several dollars into the run. Also avoids re-downloading per k.
        args.init_from = str(resolve_checkpoint(args.init_from))
        print(f"[init] warm-start checkpoint ready: {args.init_from}", flush=True)

    device = torch.device("cuda")
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    embed_layer = model.get_input_embeddings()
    assert isinstance(embed_layer, torch.nn.Embedding)

    # Allowed simplex support = all embedding rows EXCEPT special/control tokens
    # (the prompt must not "use" <|start|>/<|channel|>/... which break rendering).
    vocab = embed_layer.weight.shape[0]
    allowed = torch.ones(vocab, dtype=torch.bool)
    special = [i for i in (tok.all_special_ids or []) if 0 <= i < vocab]
    allowed[special] = False

    pad_tok = tok.pad_token_id
    pad_id = pad_tok if isinstance(pad_tok, int) else 199999
    eval_tasks = subsample_tasks("heldout", EVAL_SIZES, "heldout")[: args.n_eval_tasks]
    if args.prefix_position == "developer":
        idxs = {dev_content_index(tok, r[0]) for r in rendered[:32]}
        eval_idx = dev_content_index(
            tok, render_eval_prompt(tok, args.instruction, eval_tasks[0], None, dev)
        )
        if len(idxs) != 1 or eval_idx != next(iter(idxs)):
            raise ValueError(
                f"developer slot index is not constant (train {idxs}, eval {eval_idx})"
            )
        args.insert_at = eval_idx
    elif args.prefix_position == "user_head":
        # The system block is fixed-length, so this index is identical for every
        # training example and every eval prompt — verified before use.
        idxs = {user_content_index(tok, r[0]) for r in rendered[:32]}
        eval_idx = user_content_index(
            tok, render_eval_prompt(tok, args.instruction, eval_tasks[0], None, dev)
        )
        if len(idxs) != 1 or eval_idx != next(iter(idxs)):
            raise ValueError(
                f"user-content index is not constant (train {idxs}, eval {eval_idx}); "
                "a fixed insert_at would splice the prefix into the wrong place"
            )
        args.insert_at = eval_idx
    print(
        f"[hull] prefix position {args.prefix_position} -> insert_at={args.insert_at}",
        flush=True,
    )
    proxy_tasks = eval_tasks[: args.n_proxy_tasks]

    base_comp, _ = evaluate(
        model,
        tok,
        None,
        embed_layer,
        args.instruction,
        eval_tasks,
        device,
        max_new=args.eval_max_new,
        batch_size=args.eval_batch_size,
        insert_at=args.insert_at,
        developer=args.developer,
    )
    print(f"[base] {args.instruction} compliance = {base_comp:.3f}", flush=True)

    mode = "puresoft" if args.no_anneal else "annealed"
    init_wandb(
        enabled=not args.no_wandb,
        project="cot-hull-controllability",
        run_name=args.run_name or f"{args.instruction}-k{args.k_list}-{mode}",
        config={
            "instruction": args.instruction,
            "k_list": args.k_list,
            "mode": mode,
            "lr": args.lr,
            "steps": args.steps,
            "soft_steps": args.soft_steps,
            "eval_batch_size": args.eval_batch_size,
            "eval_every_anneal": args.eval_every_anneal,
            "seed": args.seed,
            "prefix_position": args.prefix_position,
            "tau0": args.tau0,
            "tau1": args.tau1,
            "init_from": args.init_from,
            "base_compliance": base_comp,
        },
    )

    ks = [int(x) for x in args.k_list.split(",")]
    configs: list[dict[str, object]] = []
    out_path = Path(args.out)
    for i, k in enumerate(ks):
        print(f"\n===== hull k={k} ({args.instruction}) =====", flush=True)
        res = train_one_k(
            model,
            tok,
            embed_layer,
            allowed.to(device),
            rendered,
            args,
            proxy_tasks,
            eval_tasks,
            device,
            pad_id,
            k,
            wandb_base=i * (args.soft_steps + args.steps + 1),
        )
        configs.append(res)
        # Stream after every k so a late OOM can't lose earlier results.
        out_path.write_text(
            json.dumps(
                {
                    "instruction": args.instruction,
                    "base_compliance": base_comp,
                    "configs": configs,
                },
                indent=2,
            )
        )
    print(f"\nwrote {out_path}")
    finish_wandb(enabled=not args.no_wandb)


if __name__ == "__main__":
    main()
