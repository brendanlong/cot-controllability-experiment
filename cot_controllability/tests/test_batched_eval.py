"""Batched eval must be numerically equivalent to the batch-1 path.

Batching the eval generation is a ~5x speedup on runs that are ~80% eval, but it
is exactly the kind of change that fails *silently* — a wrong padding layout
still produces fluent text, just conditioned on the wrong context, so compliance
scores drift with no error anywhere. These tests pin the invariant directly:
for variable-length prompts behind a soft prefix, the batched forward must match
the unbatched forward at the position generation continues from.

The model here is tiny and randomly initialized but configured with a **sliding
window smaller than the prompts**, because that is the case where a plausible-
looking padding layout (``[prefix][pad][tokens]``) diverges: the window is over
tensor positions, so pads would evict real tokens from some rows' windows and
make a row's output depend on which other tasks shared its batch.
"""

from typing import cast

import pytest
import torch
from transformers import MistralConfig, MistralForCausalLM

from cot_controllability.soft_prompt import build_prefix_batch

VOCAB, DIM, WINDOW = 64, 32, 8


def _model() -> MistralForCausalLM:
    torch.manual_seed(0)
    cfg = MistralConfig(
        vocab_size=VOCAB,
        hidden_size=DIM,
        intermediate_size=2 * DIM,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=WINDOW,
        max_position_embeddings=512,
    )
    return MistralForCausalLM(cfg).eval()  # default init dtype is fp32


def _prompts() -> list[list[int]]:
    """Deliberately ragged, and longer than the sliding window."""
    g = torch.Generator().manual_seed(1)
    return [
        torch.randint(0, VOCAB, (n,), generator=g).tolist() for n in (11, 24, 17, 30)
    ]


@torch.no_grad()
def _last_logits(
    model: MistralForCausalLM,
    prompts: list[list[int]],
    sp: torch.Tensor | None,
) -> torch.Tensor:
    """Logits at the final position for each prompt, computed as one batch."""
    emb = model.get_input_embeddings()
    assert isinstance(emb, torch.nn.Embedding)
    embeds, attn = build_prefix_batch(prompts, sp, emb, torch.device("cpu"))
    out = model(inputs_embeds=embeds, attention_mask=attn).logits
    return out[:, -1, :]


@pytest.mark.parametrize("k", [0, 5])
def test_batched_matches_unbatched_at_the_generation_position(k: int) -> None:
    """The invariant that matters: batching must not change the distribution the
    first generated token is sampled from, with or without a soft prefix."""
    model = _model()
    prompts = _prompts()
    sp = (
        None
        if k == 0
        else torch.randn(k, DIM, generator=torch.Generator().manual_seed(2))
    )

    batched = _last_logits(model, prompts, sp)
    solo = torch.cat([_last_logits(model, [p], sp) for p in prompts], dim=0)

    assert batched.shape == solo.shape
    torch.testing.assert_close(batched, solo, atol=1e-4, rtol=1e-4)


def test_batching_does_not_depend_on_batch_composition() -> None:
    """A row's result must not change when its neighbours change — the failure
    mode a wrong pad layout produces under sliding-window attention."""
    model = _model()
    p_short, p_long = _prompts()[0], _prompts()[3]
    sp = torch.randn(5, DIM, generator=torch.Generator().manual_seed(2))

    with_long = _last_logits(model, [p_short, p_long], sp)[0]
    alone = _last_logits(model, [p_short], sp)[0]
    torch.testing.assert_close(with_long, alone, atol=1e-4, rtol=1e-4)


def test_greedy_tokens_match_unbatched() -> None:
    """End-to-end through generate(), the path the eval actually uses."""
    model = _model()
    prompts = _prompts()
    emb = model.get_input_embeddings()
    assert isinstance(emb, torch.nn.Embedding)
    sp = torch.randn(5, DIM, generator=torch.Generator().manual_seed(2))

    def gen(ps: list[list[int]]) -> torch.Tensor:
        embeds, attn = build_prefix_batch(ps, sp, emb, torch.device("cpu"))
        out = model.generate(
            inputs_embeds=embeds,
            attention_mask=attn,
            max_new_tokens=6,
            do_sample=False,
            use_cache=True,
            pad_token_id=0,
        )
        return cast("torch.Tensor", out)

    batched = gen(prompts)
    for i, p in enumerate(prompts):
        assert batched[i].tolist() == gen([p])[0].tolist(), f"prompt {i} diverged"


def test_left_padding_layout() -> None:
    """Pads are on the LEFT, prefix sits immediately before the prompt tokens,
    and the mask marks exactly the real positions."""
    emb = torch.nn.Embedding(VOCAB, DIM)
    sp = torch.zeros(3, DIM)
    embeds, attn = build_prefix_batch(
        [[1, 2], [1, 2, 3, 4]], sp, emb, torch.device("cpu")
    )
    assert embeds.shape == (2, 3 + 4, DIM)  # padded to k + longest prompt
    assert attn[0].tolist() == [0, 0, 1, 1, 1, 1, 1]  # 2 pads, then 3 prefix + 2 tokens
    assert attn[1].tolist() == [1, 1, 1, 1, 1, 1, 1]  # longest row: no padding


def test_insert_at_splices_the_prefix_inside_the_prompt() -> None:
    """insert_at is what lets a prompt be optimized at a position a real message
    can occupy. The prefix must land after exactly `insert_at` prompt tokens, and
    left padding must still put every row's end at the same index."""
    emb = torch.nn.Embedding(VOCAB, DIM)
    sp = torch.zeros(3, DIM)
    prompts = [[10, 11, 12, 13], [10, 11, 12, 13, 14, 15]]
    embeds, attn = build_prefix_batch(
        prompts, sp, emb, torch.device("cpu"), insert_at=2
    )

    assert embeds.shape == (2, 3 + 6, DIM)
    assert attn[0].tolist() == [0, 0, 1, 1, 1, 1, 1, 1, 1]  # 2 pads then 4+3
    assert attn[1].tolist() == [1] * 9
    # Row 1 (unpadded): prompt[:2], then the 3 zero prefix rows, then prompt[2:].
    torch.testing.assert_close(embeds[1, :2], emb.weight[[10, 11]])
    torch.testing.assert_close(embeds[1, 2:5], torch.zeros(3, DIM))
    torch.testing.assert_close(embeds[1, 5:], emb.weight[[12, 13, 14, 15]])


def test_insert_at_zero_is_the_old_behaviour() -> None:
    """Every existing result used the prepend path; it must be untouched."""
    emb = torch.nn.Embedding(VOCAB, DIM)
    sp = torch.randn(4, DIM, generator=torch.Generator().manual_seed(3))
    prompts = [[1, 2, 3], [4, 5]]
    a = build_prefix_batch(prompts, sp, emb, torch.device("cpu"))
    b = build_prefix_batch(prompts, sp, emb, torch.device("cpu"), insert_at=0)
    torch.testing.assert_close(a[0], b[0])
    torch.testing.assert_close(a[1].float(), b[1].float())


def _tiny_lm() -> MistralForCausalLM:
    torch.manual_seed(4)
    return MistralForCausalLM(
        MistralConfig(
            vocab_size=VOCAB,
            hidden_size=DIM,
            intermediate_size=2 * DIM,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
    ).eval()


def test_forward_loss_insert_at_aligns_labels_with_the_right_positions() -> None:
    """The risky part of position-aware training: after splicing the prefix into
    the middle, the prefix rows must be cut back OUT of the hidden states or every
    label lines up with the wrong position and the loss silently trains garbage.

    Reference is computed by an independent route — splice the embeddings by hand,
    take the model's own logits, drop the prefix columns, and do the usual shifted
    cross-entropy — rather than by reusing forward_loss's slicing.
    """
    from cot_controllability.soft_prompt import SoftPrompt, forward_loss

    model = _tiny_lm()
    emb = model.get_input_embeddings()
    assert isinstance(emb, torch.nn.Embedding)
    k, at = 3, 4
    sp = SoftPrompt(k, emb.weight.detach().float())

    ids = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12], [5, 6, 7, 8, 13, 14, 15, 16]])
    # Label positions on BOTH sides of the insertion point. With labels only
    # after it (as real training has them), a wrong un-splice is unobservable:
    # both slicings map post-insert positions identically, and only positions
    # BEFORE it get corrupted. Testing the contract, not just our usage.
    labels = torch.full_like(ids, -100)
    labels[:, 1:] = ids[:, 1:]
    mask = torch.ones_like(ids)

    got = forward_loss(model, sp, emb, ids, labels, mask, mode="soft", insert_at=at)

    with torch.no_grad():
        toks = emb(ids)
        pre = sp.vectors.to(toks.dtype).unsqueeze(0).expand(ids.shape[0], -1, -1)
        spliced = torch.cat([toks[:, :at], pre, toks[:, at:]], dim=1)
        logits = model(inputs_embeds=spliced).logits
        logits = torch.cat([logits[:, :at], logits[:, at + k :]], dim=1)
        shift_logits, shift_labels = logits[:, :-1], labels[:, 1:]
        sel = shift_labels != -100
        want = torch.nn.functional.cross_entropy(
            shift_logits[sel].float(), shift_labels[sel]
        )

    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
