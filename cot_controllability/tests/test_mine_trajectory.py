"""Tests for scoring recorded trajectory vertices as hard prompts."""

from typing import TYPE_CHECKING, cast

import pytest
import torch
import torch.nn as nn

from cot_controllability import mine_trajectory
from cot_controllability.mine_trajectory import Candidate, prompt_from_ids
from cot_controllability.soft_prompt import HullPrompt, prompt_embeds

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


def test_prompt_from_ids_matches_the_hull_hard_path() -> None:
    """The whole point of mining is that a vertex scored offline is the SAME
    prompt the anneal scored as `proxy_discrete`. That path is `onehot @ E` via
    HullPrompt(hard=True); this one is `embed_layer(ids)`. If they ever diverge,
    every mined number is silently incomparable to the run that produced it."""
    torch.manual_seed(0)
    vocab, dim = 40, 8
    emb = nn.Embedding(vocab, dim)
    ids = [7, 3, 31, 12]

    mined = prompt_from_ids(ids, emb, torch.device("cpu"))
    mined_out = prompt_embeds(mined, emb, torch.float32, mode="soft")

    # Force a HullPrompt onto exactly these vertices and take its hard path.
    hull = HullPrompt(k=len(ids), vocab_size=vocab)
    with torch.no_grad():
        hull.logits.fill_(-1e4)
        for slot, tid in enumerate(ids):
            hull.logits[slot, tid] = 1e4
    hull.tau, hull.hard, hull.stochastic = 0.3, True, False
    hull_out = prompt_embeds(hull, emb, torch.float32, mode="hull")

    assert hull.argmax_ids() == ids
    torch.testing.assert_close(mined_out, hull_out, atol=1e-6, rtol=1e-6)


def test_prompt_from_ids_is_the_embedding_rows() -> None:
    emb = nn.Embedding(40, 8)
    ids = [1, 2, 3]
    out = prompt_embeds(
        prompt_from_ids(ids, emb, torch.device("cpu")), emb, torch.float32, mode="soft"
    )
    torch.testing.assert_close(out, emb.weight[ids], atol=1e-6, rtol=1e-6)


def test_candidate_summary_drops_ids_but_keeps_scores() -> None:
    """Progress dumps are rewritten repeatedly during the screen; 200 ids per
    candidate would bloat them without adding anything the scores don't."""
    c = Candidate(step=425, ids=[1, 2, 3], screen=0.5, exact=0.19, roundtrips=False)
    s = c.summary()
    assert "ids" not in s
    assert s["step"] == 425 and s["exact"] == 0.19 and s["roundtrips"] is False


def test_score_ids_treats_empty_ids_as_no_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: score_ids(..., ids=[]) is how callers ask for the no-prefix
    baseline. It used to build SoftPrompt(0, ...) and die on an embedding lookup
    over an empty float tensor — mid-run, after the model was already loaded."""
    seen: dict[str, object] = {}

    def fake_evaluate(
        model: object,
        tok: object,
        soft: object,
        *a: object,
        **kw: object,
    ) -> tuple[float, list[str]]:
        seen["soft"] = soft
        return 0.0, []

    monkeypatch.setattr(mine_trajectory, "evaluate", fake_evaluate)
    emb = nn.Embedding(40, 8)
    # model/tok are unused once `evaluate` is stubbed out.
    mine_trajectory.score_ids(
        cast("PreTrainedModel", None),
        cast("PreTrainedTokenizerBase", None),
        emb,
        [],
        "all_caps",
        [],
        torch.device("cpu"),
        8,
        4,
    )
    assert seen["soft"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_mixed_embeds_accepts_a_cpu_checkpoint_with_a_cuda_embedding() -> None:
    """Regression: checkpoints load to CPU, the embedding matrix lives on the GPU.
    A CPU-only test of mixed_embeds passes regardless, so this failure only
    surfaces on a GPU host — it killed a run after the model load."""
    from cot_controllability.analyze_prompt import mixed_embeds

    logits = torch.randn(4, 32)  # CPU, as loaded from a checkpoint
    emb = torch.randn(32, 8, device="cuda")
    out = mixed_embeds(logits, emb, 2)
    assert out.shape == (4, 8) and out.device.type == "cuda"
