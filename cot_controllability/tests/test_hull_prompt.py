"""Fast CPU tests for the convex-hull-constrained prompt (HullPrompt)."""

from itertools import pairwise
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from cot_controllability.hull_prompt import phase_at, save_hull
from cot_controllability.soft_prompt import HullPrompt, prompt_embeds


def _toy(vocab: int = 50, dim: int = 8) -> nn.Embedding:
    torch.manual_seed(0)
    emb = nn.Embedding(vocab, dim)
    return emb


def test_hull_point_is_convex_combination() -> None:
    """A soft (tau=1) hull embedding lies in the convex hull: each coord is
    within the per-dim [min, max] of the embedding rows."""
    emb = _toy()
    hull = HullPrompt(k=4, vocab_size=emb.num_embeddings)
    hull.tau, hull.hard, hull.stochastic = 1.0, False, False
    out = prompt_embeds(hull, emb, torch.float32, mode="hull")
    assert out.shape == (4, emb.embedding_dim)
    lo = emb.weight.min(dim=0).values
    hi = emb.weight.max(dim=0).values
    assert torch.all(out >= lo - 1e-4) and torch.all(out <= hi + 1e-4)


def test_hard_recovers_a_real_token_embedding() -> None:
    """With hard=True the forward value equals the argmax token's embedding row."""
    emb = _toy()
    hull = HullPrompt(k=3, vocab_size=emb.num_embeddings)
    hull.tau, hull.hard, hull.stochastic = 0.3, True, False
    out = prompt_embeds(hull, emb, torch.float32, mode="hull")
    ids = hull.argmax_ids()
    assert torch.allclose(out, emb.weight[ids], atol=1e-4)


def test_straight_through_gradient_flows_to_logits() -> None:
    """hard=True must still pass gradient to the (soft) logits via straight-through."""
    emb = _toy()
    hull = HullPrompt(k=2, vocab_size=emb.num_embeddings)
    hull.tau, hull.hard, hull.stochastic = 0.5, True, False
    out = prompt_embeds(hull, emb, torch.float32, mode="hull")
    out.sum().backward()
    assert hull.logits.grad is not None
    assert hull.logits.grad.abs().sum() > 0


def test_masked_tokens_never_selected() -> None:
    """Disallowed tokens get zero weight and are never the argmax."""
    emb = _toy()
    mask = torch.ones(emb.num_embeddings, dtype=torch.bool)
    banned = {0, 1, 2, 7, 13}
    for b in banned:
        mask[b] = False
    hull = HullPrompt(k=6, vocab_size=emb.num_embeddings, allowed_mask=mask)
    hull.tau, hull.hard, hull.stochastic = 0.2, False, False
    assert banned.isdisjoint(set(hull.argmax_ids()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_init_with_cuda_mask_no_device_mismatch() -> None:
    """Regression: building HullPrompt with a CUDA allowed_mask must not hit a
    CPU/CUDA index mismatch in __init__ (the warm-start peak index is derived
    from the mask while logits are still on CPU). Reproduced the crash that took
    down the first GPU hull run."""
    emb = nn.Embedding(64, 8).cuda()
    mask = torch.ones(64, dtype=torch.bool, device="cuda")
    mask[:5] = False
    hull = HullPrompt(k=6, vocab_size=64, allowed_mask=mask).cuda()
    hull.tau, hull.hard, hull.stochastic = 1.0, False, False
    out = prompt_embeds(hull, emb, torch.float32, mode="hull")
    assert out.shape == (6, 8)
    assert set(range(5)).isdisjoint(set(hull.argmax_ids()))


SCHED = dict(tau0=1.0, tau1=0.3, anneal_frac=0.7, hard_frac=0.25)


def test_soft_phase_is_pure_soft() -> None:
    """Every step of the soft phase must be tau=1 and never straight-through —
    otherwise the 'is it in the hull at all?' number is contaminated by the
    discretization we're trying to measure separately."""
    for step in range(100):
        tau, hard = phase_at(step, 100, 200, **SCHED)
        assert tau == 1.0 and not hard


def test_anneal_clock_is_independent_of_soft_phase_length() -> None:
    """The anneal's cosine schedule runs on its own clock: lengthening the soft
    phase must not shift where tau lands or when the hard commit starts."""
    for a in (0, 50, 199):
        assert phase_at(a, 0, 200, **SCHED) == phase_at(300 + a, 300, 200, **SCHED)


def test_hard_commit_covers_the_tail_of_the_anneal() -> None:
    soft, anneal = 100, 200
    hard_steps = [
        s for s in range(soft, soft + anneal) if phase_at(s, soft, anneal, **SCHED)[1]
    ]
    assert len(hard_steps) == int(SCHED["hard_frac"] * anneal)
    assert max(hard_steps) == soft + anneal - 1  # runs through the final step


def test_tau_anneals_down_and_holds_at_tau1() -> None:
    taus = [phase_at(100 + a, 100, 200, **SCHED)[0] for a in range(200)]
    assert taus[0] == pytest.approx(SCHED["tau0"])
    assert all(b <= a + 1e-9 for a, b in pairwise(taus))  # monotone down
    assert taus[-1] == pytest.approx(SCHED["tau1"])  # held after anneal_frac


def test_no_anneal_never_commits() -> None:
    """--no-anneal maps to anneal_steps=0; no step may be hard (that mode is the
    clean interior measurement)."""
    for step in range(300):
        tau, hard = phase_at(step, 300, 0, **SCHED)
        assert tau == 1.0 and not hard


def test_entropy_drops_as_tau_falls() -> None:
    emb = _toy()
    hull = HullPrompt(k=4, vocab_size=emb.num_embeddings)
    hull.tau = 2.0
    hot = hull.mean_entropy()
    hull.tau = 0.1
    cold = hull.mean_entropy()
    assert cold < hot


def test_save_hull_snapshots_at_the_requested_tau_and_restores_state(
    tmp_path: Path,
) -> None:
    """Regression: the training loop's eval block leaves hull.tau at tau1, so a
    snapshot taken right after it saved the tau=0.3 mixture while the compliance
    it was reported alongside had been measured at tau=1.0. save_hull must pin
    the tau it snapshots at and leave the caller's state untouched."""
    emb = _toy()
    hull = HullPrompt(k=4, vocab_size=emb.num_embeddings)
    hull.tau, hull.hard, hull.stochastic = 0.3, True, True  # mid-anneal state

    path = save_hull(
        hull, emb, tmp_path / "run.json", 4, "presoft", "all_caps", tau=1.0
    )

    ckpt = torch.load(path, weights_only=True)
    assert ckpt["tau"] == 1.0
    # The saved mixture must be the tau=1.0 one, not the caller's tau=0.3.
    hull.tau, hull.hard, hull.stochastic = 1.0, False, False
    expected = prompt_embeds(hull, emb, torch.float32, mode="hull")
    torch.testing.assert_close(ckpt["prompt_embeds"], expected, atol=1e-5, rtol=1e-5)
    # Caller's state restored exactly.
    hull.tau, hull.hard, hull.stochastic = 0.3, True, True
    save_hull(hull, emb, tmp_path / "run2.json", 4, "annealed", "all_caps", tau=1.0)
    assert (hull.tau, hull.hard, hull.stochastic) == (0.3, True, True)
