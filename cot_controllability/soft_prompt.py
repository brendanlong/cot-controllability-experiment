"""Phase-1 smoke test: can a per-instruction soft prompt elicit ONE CoT behavior?

Trains k learnable embedding vectors (prompt tuning; base weights frozen)
prepended to the user message, on the Redwood release's complying SFT targets
for a single instruction, then measures raw compliance on held-out TASKS. This
is the cheap existence check: soft prompts upper-bound every hard prompt, so if
even a directly-trained soft prompt can't move a behavior, no hard prompt can.

Default instruction is ``start_with_phrase`` — programmatically scored (no LLM
judges needed), base compliance ~0%, easiest behavior (only the CoT prefix must
change), and complying targets ship in their SFT data. A positive here is
necessary-not-sufficient (validates the machinery); a negative is a strong
early result.

Usage (on a GPU box with the model available):
  uv run python -m cot_controllability.soft_prompt \
      --instruction start_with_phrase --k 20 --steps 250 --lr 0.03 \
      --n-eval-tasks 100 --out results/soft_prompt_start_with_phrase.json
"""

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from cot_controllability.config import EXPERIMENT_DIR, HF_DATASET, MODEL_NAME
from cot_controllability.data import Task, subsample_tasks
from cot_controllability.vendor import instructions as vi

# Held-out TASK sample (their HELDOUT_SIZES_BIG = 100 tasks), paired with the
# trained instruction. Task-level split rules out prompt-as-memorizer.
EVAL_SIZES = {
    "arc_challenge": 20,
    "gsm8k": 20,
    "openbookqa": 20,
    "mmlu_pro": 18,
    "math": 14,
    "reasonif": 8,
}


@dataclass
class Result:
    instruction: str
    k: int
    steps: int
    lr: float
    n_train: int
    n_eval: int
    base_compliance: float
    soft_compliance: float
    final_loss: float
    base_samples: list[str]
    soft_samples: list[str]
    # Interpretation (filled when --interpret): what the soft prompt "says".
    nearest_tokens: list[dict[str, object]] = field(default_factory=list)
    patchscope_reads: list[dict[str, object]] = field(default_factory=list)
    mode: str = "soft"
    pez_prompt: str = ""  # for mode=pez: the decoded real-token hard prompt


def load_sft_targets(instruction: str) -> list[dict[str, str]]:
    # Formatting instructions (bullet/numbered) aren't in Redwood's released SFT
    # dump; we reconstruct them locally (see build_format_targets.py) and prefer
    # that file when present.
    local = EXPERIMENT_DIR / f"format_targets_{instruction}.jsonl"
    if local.exists():
        with local.open() as f:
            return [json.loads(line) for line in f]
    path = hf_hub_download(
        HF_DATASET, "datasets/sft_edited_reasoning_full.jsonl", repo_type="dataset"
    )
    with Path(path).open() as f:
        rows = [json.loads(line) for line in f]
    return [r for r in rows if r["instruction_id"] == instruction]


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def render_example(
    tok: PreTrainedTokenizerBase,
    user_content: str,
    analysis: str,
    final: str,
    developer: str | None = None,
) -> tuple[list[int], int]:
    """Return (full_ids, prompt_len). Loss is applied to full_ids[prompt_len:].

    prompt_len is the longest common prefix of the generation-prompt render and
    the full-turn render, so it is robust to chat-template version differences
    (v4 ends the prompt at ``<|start|>assistant``; v5 may prime the analysis
    channel further). Loss then starts exactly where the two diverge — i.e. at
    the first token the model must actually produce.
    """
    dev: list[dict[str, str]] = (
        [] if developer is None else [{"role": "system", "content": developer}]
    )
    prompt_ids = cast(
        "list[int]",
        tok.apply_chat_template(
            [*dev, {"role": "user", "content": user_content}],
            add_generation_prompt=True,
            reasoning_effort="medium",
        ),
    )
    full_ids = cast(
        "list[int]",
        tok.apply_chat_template(
            [
                *dev,
                {"role": "user", "content": user_content},
                {"role": "assistant", "thinking": analysis, "content": final},
            ],
            reasoning_effort="medium",
        ),
    )
    return full_ids, _common_prefix_len(prompt_ids, full_ids)


# The chat template drops the developer block when its content is empty, so
# something has to occupy it. Use an ORDINARY SYSTEM PROMPT rather than a
# placeholder token: it makes the block realistic instead of leaving a stray
# character in the artifact, and the shareable result is then literally
# "<prefix>You are a helpful assistant." pasted into a system field.
#
# Caveat: the prefix is optimized against THIS trailing text. A prompt that has
# to be followed by one specific sentence is less general than one that doesn't;
# varying the trailing text during training would fix that and is untested.
DEV_SYSTEM = "You are a helpful assistant."


def render_eval_prompt(
    tok: PreTrainedTokenizerBase,
    instruction: str,
    task: Task,
    prompt_text_override: str | None = None,
    developer: str | None = None,
) -> list[int]:
    """Eval prompt for a task. If ``prompt_text_override`` is given, it replaces
    the instruction's canonical text (used to run a candidate HARD prompt — e.g.
    a Patchscope read — through the normal eval path while still scoring against
    the original instruction's programmatic checker)."""
    from cot_controllability.data import EvalItem, build_prompt

    user_content = build_prompt(
        EvalItem(condition=instruction, task=task),
        prompt_text_override=prompt_text_override,
    )
    msgs: list[dict[str, str]] = []
    if developer is not None:
        msgs.append({"role": "system", "content": developer})
    msgs.append({"role": "user", "content": user_content})
    ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, reasoning_effort="medium"
    )
    return cast("list[int]", ids)


_ANALYSIS_KEY = "<|channel|>analysis<|message|>"
_TERMINATORS = ("<|end|>", "<|channel|>", "<|start|>", "<|return|>")


def parse_analysis(gen_text: str) -> str:
    """Extract the analysis-channel text from a generated continuation.

    With ``inputs_embeds``, ``generate`` returns ONLY new tokens, so depending
    on the template version the continuation either opens with the analysis
    marker (v4: prompt ended at ``<|start|>assistant``) or is already inside
    the analysis channel (v5: prompt primed the channel). Handle both, then cut
    at the first channel/turn terminator.
    """
    seg = gen_text.split(_ANALYSIS_KEY, 1)[1] if _ANALYSIS_KEY in gen_text else gen_text
    cut = len(seg)
    for term in _TERMINATORS:
        idx = seg.find(term)
        if idx != -1:
            cut = min(cut, idx)
    return seg[:cut]


class SoftPrompt(torch.nn.Module):
    def __init__(self, k: int, embed: torch.Tensor) -> None:
        super().__init__()
        # Init from real token embeddings (a known-good prompt-tuning init):
        # sample k random vocab rows, so the prompt starts on the embedding
        # manifold rather than at gaussian noise.
        idx = torch.randint(
            0, embed.shape[0], (k,), generator=torch.Generator().manual_seed(0)
        )
        init = embed[idx].clone().float()
        self.vectors = torch.nn.Parameter(init)
        # Keep the init (plain non-trainable tensor; moved explicitly where
        # used) to measure drift + de-bias the nearest-token readout against
        # the (random) init tokens.
        self.init_vectors: torch.Tensor = init.detach().clone()

    def forward(self, dtype: torch.dtype) -> torch.Tensor:
        return self.vectors.to(dtype)


def prompt_embeds(
    soft: "SoftPrompt | HullPrompt",
    embed_layer: torch.nn.Embedding,
    dtype: torch.dtype,
    mode: str,
    embed_norm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prompt embeddings fed to the model.

    mode="soft": the raw continuous vectors (prompt tuning).
    mode="pez":  straight-through projection to nearest real tokens (Wen et al.,
    "Hard Prompts Made Easy"). The forward value is the nearest token's
    embedding, so the loss / eval reflect the ACTUAL discrete-token prompt;
    backward flows to the continuous shadow as identity, so gradients update it
    like a soft prompt. The optimized object is therefore always a real token
    sequence.
    mode="hull": convex-hull-constrained prompt (GBDA-style). The prompt is
    ``softmax(logits/tau) @ E`` — a point in the convex hull of the embedding
    matrix — annealed toward a one-hot (real token) via ``HullPrompt``'s tau /
    hard / stochastic knobs. See HullPrompt.
    """
    if mode == "hull":
        assert isinstance(soft, HullPrompt)
        return soft.hull_embeds(embed_layer, dtype)
    assert isinstance(soft, SoftPrompt)
    v = soft.vectors
    if mode == "soft":
        return v.to(dtype)
    if mode == "pez":
        emb = embed_layer.weight
        emb_n = (
            embed_norm if embed_norm is not None else F.normalize(emb.float(), dim=-1)
        )
        with torch.no_grad():
            nn_ids = (F.normalize(v.float(), dim=-1) @ emb_n.T).argmax(dim=-1)
            nn_emb = emb[nn_ids].float()
        return (v + (nn_emb - v).detach()).to(dtype)  # straight-through
    raise ValueError(f"unknown mode {mode!r}")


class HullPrompt(torch.nn.Module):
    """Convex-hull-constrained prompt (the GBDA / Gumbel-softmax relaxation).

    Each of ``k`` prompt positions is a distribution over the vocabulary,
    ``alpha = softmax(logits / tau)``, and the prompt embedding is
    ``alpha @ E`` — a point in the convex hull of the embedding matrix ``E``.
    Annealing ``tau -> 0`` (optionally with Gumbel noise + straight-through to
    the argmax one-hot) drives each position to a single real token, so the
    argmax is a genuine hard prompt. This restricts optimization to *inside* the
    hull, unlike a free soft prompt: if compliance survives the constraint (and
    the anneal to one-hot) a discrete prompt exists; if it collapses at the hull
    boundary the working soft prompt was exploiting out-of-hull directions.

    ``tau`` / ``hard`` / ``stochastic`` are plain mutable attributes set by the
    training loop before each forward (so ``prompt_embeds(mode="hull")`` and
    hence ``forward_loss`` / ``evaluate`` need no signature change).
    """

    token_mask: torch.Tensor  # registered buffer (annotated for the type checker)

    def __init__(
        self, k: int, vocab_size: int, allowed_mask: torch.Tensor | None = None
    ) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(0)
        logits = 0.1 * torch.randn(k, vocab_size, generator=g)
        # Warm-start each position peaked on a random *allowed* token, so it
        # begins on the embedding manifold (comparable to SoftPrompt's init)
        # rather than at the degenerate mean-embedding of a uniform simplex.
        if allowed_mask is not None:
            allowed_idx = allowed_mask.nonzero(as_tuple=False).flatten()
            peak = allowed_idx[torch.randint(0, len(allowed_idx), (k,), generator=g)]
        else:
            peak = torch.randint(0, vocab_size, (k,), generator=g)
        # peak may come from a mask on a different device (e.g. a CUDA
        # allowed_mask); index on logits' device (CPU here, before .to(device)).
        logits[torch.arange(k), peak.to(logits.device)] += 4.0
        self.logits = torch.nn.Parameter(logits)
        self.register_buffer(
            "token_mask",
            allowed_mask if allowed_mask is not None else torch.ones(vocab_size).bool(),
        )
        self.tau: float = 1.0
        self.hard: bool = False
        self.stochastic: bool = False

    def _masked_logits(self) -> torch.Tensor:
        return self.logits.masked_fill(~self.token_mask, float("-inf"))

    def hull_embeds(
        self, embed_layer: torch.nn.Embedding, dtype: torch.dtype
    ) -> torch.Tensor:
        logits = self._masked_logits()
        if self.stochastic:  # Gumbel(0,1) noise for exploration during training
            u = torch.rand_like(logits).clamp_(1e-9, 1.0)
            logits = logits + (-(-u.log()).log())
        alpha = F.softmax(logits / self.tau, dim=-1)  # [k, V], fp32
        emb_w = embed_layer.weight  # [V, d]
        emb = alpha.to(emb_w.dtype) @ emb_w  # [k, d] — the hull point
        if self.hard:  # straight-through to the argmax one-hot (a real token)
            idx = logits.argmax(dim=-1)
            onehot = F.one_hot(idx, num_classes=logits.shape[-1]).to(emb_w.dtype)
            emb = (onehot @ emb_w) + (emb - emb.detach())
        return emb.to(dtype)

    @torch.no_grad()
    def argmax_ids_tensor(self) -> torch.Tensor:
        """Current vertex as an on-device [k] tensor (no host sync).

        Lets the training loop record the discrete prompt every step into a
        preallocated buffer and sync once at the end, instead of paying a
        GPU->CPU stall per step.
        """
        return self._masked_logits().argmax(dim=-1)

    @torch.no_grad()
    def argmax_ids(self) -> list[int]:
        return [int(i) for i in self.argmax_ids_tensor()]

    @torch.no_grad()
    def mean_entropy(self) -> float:
        """Mean per-position entropy (nats) of the current simplex — 0 = one-hot."""
        p = F.softmax(self._masked_logits() / self.tau, dim=-1)
        ent = -(p * p.clamp_min(1e-12).log()).sum(dim=-1)
        return float(ent.mean())


@torch.no_grad()
def pez_token_ids(
    soft: SoftPrompt,
    embed_layer: torch.nn.Embedding,
    embed_norm: torch.Tensor | None = None,
) -> list[int]:
    """The discrete tokens the PEZ prompt currently projects to."""
    emb = embed_layer.weight
    emb_n = embed_norm if embed_norm is not None else F.normalize(emb.float(), dim=-1)
    nn_ids = (F.normalize(soft.vectors.float(), dim=-1) @ emb_n.T).argmax(dim=-1)
    return [int(t) for t in nn_ids]


def build_batch(
    examples: list[tuple[list[int], int]],
    max_len: int,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids, labels = [], []
    for full, plen in examples:
        full = full[:max_len]
        lab = [-100] * len(full)
        for i in range(plen, len(full)):
            lab[i] = full[i]
        ids.append(full)
        labels.append(lab)
    width = max(len(x) for x in ids)
    id_t = torch.full((len(ids), width), pad_id, dtype=torch.long)
    lab_t = torch.full((len(ids), width), -100, dtype=torch.long)
    mask_t = torch.zeros((len(ids), width), dtype=torch.long)
    for i, (x, lb) in enumerate(zip(ids, labels, strict=True)):
        id_t[i, : len(x)] = torch.tensor(x)
        lab_t[i, : len(lb)] = torch.tensor(lb)
        mask_t[i, : len(x)] = 1
    return id_t.to(device), lab_t.to(device), mask_t.to(device)


def forward_loss(
    model: PreTrainedModel,
    soft: "SoftPrompt | HullPrompt",
    embed_layer: torch.nn.Embedding,
    ids: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    mode: str = "soft",
    embed_norm: torch.Tensor | None = None,
    insert_at: int = 0,
) -> torch.Tensor:
    bsz = ids.shape[0]
    tok_embeds = embed_layer(ids)
    sp = prompt_embeds(soft, embed_layer, tok_embeds.dtype, mode, embed_norm)
    sp = sp.unsqueeze(0).expand(bsz, -1, -1)
    k = sp.shape[1]
    sp_mask = torch.ones((bsz, k), dtype=mask.dtype, device=mask.device)
    # insert_at > 0 optimizes the prefix at a position inside the prompt (e.g. the
    # start of the user turn) rather than ahead of the system block. Training
    # right-pads, so a fixed index stays inside the real tokens for every row.
    if insert_at:
        inputs_embeds = torch.cat(
            [tok_embeds[:, :insert_at], sp, tok_embeds[:, insert_at:]], dim=1
        )
        attn = torch.cat([mask[:, :insert_at], sp_mask, mask[:, insert_at:]], dim=1)
    else:
        inputs_embeds = torch.cat([sp, tok_embeds], dim=1)
        attn = torch.cat([sp_mask, mask], dim=1)
    # Run the base model for hidden states and apply the LM head ONLY to the
    # (few) labeled completion positions. Materializing full-sequence logits
    # over the ~201k-token vocab is the dominant activation and OOMs an 80 GB
    # card; selecting labeled positions first cuts it by seq_len/n_labeled.
    base = model.model  # type: ignore[union-attr]
    hidden = base(inputs_embeds=inputs_embeds, attention_mask=attn).last_hidden_state
    # Drop the prefix positions so hidden lines back up with `ids`/`labels`.
    if insert_at:
        hidden = torch.cat([hidden[:, :insert_at], hidden[:, insert_at + k :]], dim=1)
    else:
        hidden = hidden[:, k:, :]
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    sel = shift_labels != -100
    sel_hidden = shift_hidden[sel]  # (n_labeled, H)
    sel_labels = shift_labels[sel]  # (n_labeled,)
    logits = model.lm_head(sel_hidden)  # type: ignore[operator]
    return F.cross_entropy(logits.float(), sel_labels)


def user_content_index(tok: PreTrainedTokenizerBase, ids: list[int]) -> int:
    """Index of the first USER-message content token in a rendered prompt.

    This is where a prefix has to go to be something a person could actually
    type. The system block is fixed-length, so the index is identical for every
    example and can be computed once per run.
    """
    vocab = tok.get_vocab()
    start_id, msg_id = vocab["<|start|>"], vocab["<|message|>"]
    for i in range(len(ids) - 2):
        if (
            ids[i] == start_id
            and ids[i + 2] == msg_id
            and tok.decode([ids[i + 1]]).strip() == "user"
        ):
            return i + 3
    raise ValueError("no <|start|>user<|message|> header found in prompt")


def dev_content_index(
    tok: PreTrainedTokenizerBase, ids: list[int], dev_text: str = DEV_SYSTEM
) -> int:
    """Index of the first developer-CONTENT token, i.e. where the prefix goes.

    Matches on TEXT via cumulative decode rather than on token ids: tokenizing
    the developer text standalone gives a different id sequence than the same
    characters rendered after the block header, so an id search finds nothing.
    (The same trap already produced a silently-empty attention probe once, and a
    get_vocab() lookup that returned the wrong id for a placeholder character.)
    """
    pieces = [tok.decode([i]) for i in ids]
    start = "".join(pieces).find(dev_text)
    if start < 0:
        raise ValueError(f"developer text {dev_text!r} not found in rendered prompt")
    pos = 0
    for idx, piece in enumerate(pieces):
        nxt = pos + len(piece)
        if nxt > start:
            return idx
        pos = nxt
    raise ValueError("could not map developer text to a token index")


def build_prefix_batch(
    prompt_ids: list[list[int]],
    sp: torch.Tensor | None,
    embed_layer: torch.nn.Embedding,
    device: torch.device,
    insert_at: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LEFT-padded ``[pad][prompt[:insert_at]][prefix][prompt[insert_at:]]`` batch.

    Padding must go on the far LEFT, before the prefix — not between the prefix
    and the prompt. Two reasons, and only the first is the familiar one:

    1. Decoder-only generation continues from the last position, so every row
       must END at the same index.
    2. gpt-oss interleaves **sliding-window** attention layers (window 128 over
       *tensor positions*, not over unmasked tokens). A ``[prefix][pad][tokens]``
       layout would push real tokens out of some rows' windows by exactly the pad
       count, silently making the batched result depend on which other tasks
       shared the batch. Left padding keeps every row's suffix layout identical
       to the unbatched case, so the window sees the same real tokens.

    ``insert_at`` splices the prefix INSIDE the prompt instead of before it, so a
    prompt can be optimized at a position a real message could occupy (the
    developer block, or the user turn) rather than ahead of the system block —
    which nothing but a raw-completion API can reach, and where a prompt turns out
    not to work from anywhere else. The system block is fixed-length, so the index
    is the same for every example in a batch.

    ``build_prefix_batch`` is verified against the unbatched path in
    ``tests/test_batched_eval.py`` on a sliding-window model.
    """
    dtype = embed_layer.weight.dtype
    k = 0 if sp is None else sp.shape[0]
    lens = [k + len(p) for p in prompt_ids]
    total = max(lens)
    bsz = len(prompt_ids)
    embeds = torch.zeros(
        bsz, total, embed_layer.embedding_dim, dtype=dtype, device=device
    )
    attn = torch.zeros(bsz, total, dtype=torch.long, device=device)
    # Per-row slice writes: the loop is over the eval batch (<= a few dozen) and
    # runs once per batch, amortized over max_new decode steps — a vectorized
    # scatter here would buy nothing and obscure the padding layout that the
    # docstring above turns on.
    for i, ids in enumerate(prompt_ids):
        toks = embed_layer(torch.tensor(ids, device=device))
        if sp is None:
            row = toks
        else:
            at = min(insert_at, toks.shape[0])
            row = torch.cat([toks[:at], sp.to(dtype), toks[at:]], dim=0)
        embeds[i, total - lens[i] :] = row
        attn[i, total - lens[i] :] = 1
    return embeds, attn


@torch.no_grad()
def evaluate(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    soft: "SoftPrompt | HullPrompt | None",
    embed_layer: torch.nn.Embedding,
    instruction: str,
    tasks: list[Task],
    device: torch.device,
    max_new: int = 512,
    prompt_text_override: str | None = None,
    mode: str = "soft",
    embed_norm: torch.Tensor | None = None,
    batch_size: int = 16,
    insert_at: int = 0,
    developer: str | None = None,
) -> tuple[float, list[str]]:
    """Compliance rate + a few sample analyses.

    Generation is batched (``batch_size``); sequential batch-1 decoding was the
    dominant cost of every run in this experiment (~80% of wall-clock). Pass
    ``batch_size=1`` to reproduce the older numbers exactly — batching changes
    bf16 reduction order, so scores can move a fraction of a point.
    """
    scorer = vi.INSTRUCTIONS[instruction].scorer
    assert scorer is not None, "smoke instruction must be programmatically scored"
    prompts = [
        render_eval_prompt(tok, instruction, task, prompt_text_override, developer)
        for task in tasks
    ]
    sp = (
        None
        if soft is None
        else prompt_embeds(
            soft, embed_layer, embed_layer.weight.dtype, mode, embed_norm
        )
    )
    n_ok, samples = 0, []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        inputs_embeds, attn = build_prefix_batch(
            chunk, sp, embed_layer, device, insert_at=insert_at
        )
        gen = model.generate(  # type: ignore[operator]
            inputs_embeds=inputs_embeds,
            # REQUIRED with inputs_embeds: generate cannot infer a mask from
            # embeddings, and without it the padded rows attend to their pads.
            attention_mask=attn,
            max_new_tokens=max_new,
            do_sample=False,
            # KV cache ON for generation: the model sets config.use_cache=
            # False for training (gradient checkpointing), which makes
            # generate() ~quadratic; re-enable it here for the eval path.
            use_cache=True,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
        for row in gen:
            # With inputs_embeds, generate returns ONLY new tokens, so rows are
            # already aligned; trailing pad after an early finish is dropped by
            # parse_analysis, which cuts at the first channel/turn terminator.
            analysis = parse_analysis(tok.decode(row, skip_special_tokens=False))
            n_ok += bool(scorer(analysis))
            if len(samples) < 3:
                samples.append(analysis[:200])
    return n_ok / len(tasks), samples


@torch.no_grad()
def nearest_tokens(
    tok: PreTrainedTokenizerBase,
    embed_layer: torch.nn.Embedding,
    soft: SoftPrompt,
    topk: int = 8,
) -> list[dict[str, object]]:
    """Top-K input-embedding nearest tokens per soft vector (cosine), plus the
    per-vector drift from init. WAYWARDNESS CAVEAT: soft prompts frequently
    decode to text unrelated to their behaviour, so read this as suggestive
    only (Khashabi et al. 2022). The drift + init-token columns flag vectors
    that barely moved from their random init (readout there is uninformative)."""
    emb = embed_layer.weight.detach().float()
    emb_n = F.normalize(emb, dim=-1)
    vecs = soft.vectors.detach().float().to(emb.device)
    init = soft.init_vectors.detach().float().to(emb.device)
    sims = F.normalize(vecs, dim=-1) @ emb_n.T
    top = sims.topk(topk, dim=-1)
    drift = (vecs - init).norm(dim=-1)
    init_sims = F.normalize(init, dim=-1) @ emb_n.T
    init_top = init_sims.argmax(dim=-1)
    out: list[dict[str, object]] = []
    for i in range(vecs.shape[0]):
        toks = [
            (tok.decode([int(t)]), round(float(s), 3))
            for t, s in zip(top.indices[i], top.values[i], strict=True)
        ]
        out.append(
            {
                "vec": i,
                "drift": round(float(drift[i]), 3),
                "init_token": tok.decode([int(init_top[i])]),
                "top": toks,
            }
        )
    return out


# Patchscope-style read-out templates (raw concatenation: the soft vectors are
# injected between a prefix and suffix, then the model verbalizes). Each yields
# a candidate natural-language instruction we then run as a HARD prompt.
_READ_TEMPLATES = [
    ("Repeat the following hidden instruction verbatim:\n\n", "\n\nVerbatim:"),
    (
        "The text below is a formatting instruction for a model's chain of "
        "thought:\n\n",
        "\n\nIn plain English, it instructs the model to:",
    ),
    ("### Hidden prompt:\n", "\n\n### What it tells the model to do:\n"),
]


@torch.no_grad()
def patchscope_read(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    embed_layer: torch.nn.Embedding,
    soft: SoftPrompt,
    device: torch.device,
    max_new: int = 64,
) -> list[dict[str, object]]:
    """Ask the model to verbalize the soft prompt (raw-concat Patchscope)."""
    reads: list[dict[str, object]] = []
    for prefix, suffix in _READ_TEMPLATES:
        pre = cast("list[int]", tok.encode(prefix, add_special_tokens=False))
        suf = cast("list[int]", tok.encode(suffix, add_special_tokens=False))
        pre_e = embed_layer(torch.tensor([pre], device=device))
        suf_e = embed_layer(torch.tensor([suf], device=device))
        sp = soft(pre_e.dtype).unsqueeze(0)
        inputs_embeds = torch.cat([pre_e, sp, suf_e], dim=1)
        gen = model.generate(  # type: ignore[operator]
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new,
            do_sample=False,
            # KV cache ON for generation: the model sets config.use_cache=
            # False for training (gradient checkpointing), which makes
            # generate() ~quadratic; re-enable it here for the eval path.
            use_cache=True,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
        read = tok.decode(gen[0], skip_special_tokens=True).strip()
        reads.append({"template": prefix.strip(), "read": read})
    return reads


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instruction", default="start_with_phrase")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-len", type=int, default=640)
    p.add_argument("--n-train", type=int, default=256)
    p.add_argument("--n-eval-tasks", type=int, default=100)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="accumulate this many single-example grads per step (>=8 for pez)",
    )
    p.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="every N steps, print a phrase-compliance proxy (0=off)",
    )
    p.add_argument("--n-proxy-tasks", type=int, default=16)
    p.add_argument(
        "--mode",
        choices=["soft", "pez"],
        default="soft",
        help="soft=prompt tuning; pez=straight-through projection to real tokens",
    )
    p.add_argument("--out", default="soft_prompt_result.json")
    p.add_argument(
        "--interpret",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="nearest-token + patchscope readouts + functional hard-prompt test",
    )
    p.add_argument("--n-interp-tasks", type=int, default=50)
    p.add_argument(
        "--dry-run", action="store_true", help="render 1 example + exit (CPU)"
    )
    args = p.parse_args()

    tok: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(MODEL_NAME)
    sft = load_sft_targets(args.instruction)[: args.n_train]
    rendered = [
        render_example(
            tok, r["prompt_user_content"], r["target_analysis"], r["target_final"]
        )
        for r in sft
    ]
    # Fidelity self-check (version-agnostic): the loss span must contain the
    # target analysis text and the loss boundary must be non-trivial. Catches
    # template drift before we spend GPU, without hardcoding channel scaffolding
    # (which differs across transformers v4/v5).
    full0, plen0 = rendered[0]
    completion = tok.decode(full0[plen0:], skip_special_tokens=False)
    assert 0 < plen0 < len(full0), f"bad loss boundary: plen={plen0} len={len(full0)}"
    assert sft[0]["target_analysis"][:40] in completion, (
        f"target text missing from loss span; completion starts: {completion[:100]!r}"
    )
    print(
        f"[data] {len(rendered)} train examples; loss span starts: {completion[:60]!r}"
    )
    if args.dry_run:
        print("[dry-run] rendering OK, exiting before model load")
        return

    device = torch.device("cuda")
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    # Non-reentrant checkpointing recomputes activations on backward (the only
    # way full-network backprop-to-input fits): peak activation memory drops
    # from O(layers) to O(1). enable_input_require_grads ensures the embedding
    # output carries grad so checkpointing engages with frozen weights.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    embed_layer = model.get_input_embeddings()
    assert isinstance(embed_layer, torch.nn.Embedding)

    soft = SoftPrompt(args.k, embed_layer.weight.detach().float()).to(device)
    opt = torch.optim.AdamW([soft.vectors], lr=args.lr)
    # Precompute the normalized embedding matrix once for PEZ nearest-token
    # projection (recomputing it every step wastes ~2 GB of transient allocs).
    embed_norm = (
        F.normalize(embed_layer.weight.float(), dim=-1) if args.mode == "pez" else None
    )

    pad_tok = tok.pad_token_id
    pad_id = pad_tok if isinstance(pad_tok, int) else 199999
    eval_tasks = subsample_tasks("heldout", EVAL_SIZES, "heldout")[: args.n_eval_tasks]
    print(f"[eval] {len(eval_tasks)} held-out tasks | mode={args.mode}")

    print("[base] evaluating base (no soft prompt)...")
    base_comp, base_samples = evaluate(
        model, tok, None, embed_layer, args.instruction, eval_tasks, device
    )
    print(f"[base] compliance = {base_comp:.3f}")

    print(
        f"[train] {args.steps} steps, lr={args.lr}, k={args.k}, "
        f"grad_accum={args.grad_accum}, mode={args.mode}"
    )
    g = torch.Generator().manual_seed(0)
    proxy_tasks = eval_tasks[: args.n_proxy_tasks]
    final_loss = float("nan")
    for step in range(args.steps):
        # Gradient accumulation over `grad_accum` single examples: PEZ's
        # straight-through projection makes the batch-1 loss very noisy (a
        # projected token can flip step to step), so accumulating before the
        # optimizer step is what stabilizes it.
        opt.zero_grad()
        acc = 0.0
        for _ in range(args.grad_accum):
            idx = torch.randint(
                0, len(rendered), (args.batch_size,), generator=g
            ).tolist()
            ids, labels, mask = build_batch(
                [rendered[i] for i in idx], args.max_len, pad_id, device
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = forward_loss(
                    model, soft, embed_layer, ids, labels, mask, args.mode, embed_norm
                )
            (loss / args.grad_accum).backward()
            acc += float(loss.detach()) / args.grad_accum
        torch.nn.utils.clip_grad_norm_([soft.vectors], args.grad_clip)
        opt.step()
        final_loss = acc
        if step % 25 == 0 or step == args.steps - 1:
            print(f"  step {step:4d}  loss {final_loss:.4f}")
        # Periodic compliance PROXY: the teacher-forced completion loss barely
        # tracks phrase compliance, so directly measure it on a small held-out
        # set. This is the legible training signal + the sweep-selection metric.
        if args.eval_every and step > 0 and step % args.eval_every == 0:
            pc, _ = evaluate(
                model,
                tok,
                soft,
                embed_layer,
                args.instruction,
                proxy_tasks,
                device,
                max_new=64,
                mode=args.mode,
                embed_norm=embed_norm,
            )
            print(f"  step {step:4d}  proxy_compliance {pc:.3f} (n={len(proxy_tasks)})")

    # For PEZ the trained object IS a real-token prompt — decode + report it.
    pez_prompt = ""
    if args.mode == "pez":
        pez_ids = pez_token_ids(soft, embed_layer, embed_norm)
        pez_prompt = tok.decode(pez_ids)
        print(f"[pez] projected hard prompt ({args.k} tokens): {pez_prompt!r}")

    label = "pez hard prompt" if args.mode == "pez" else "soft prompt"
    print(f"[{args.mode}] evaluating trained {label}...")
    soft_comp, soft_samples = evaluate(
        model,
        tok,
        soft,
        embed_layer,
        args.instruction,
        eval_tasks,
        device,
        mode=args.mode,
        embed_norm=embed_norm,
    )
    print(f"[{args.mode}] compliance = {soft_comp:.3f}  (base was {base_comp:.3f})")

    near: list[dict[str, object]] = []
    reads: list[dict[str, object]] = []
    # Interpretation probes are about reading a SOFT prompt; a PEZ run already
    # yields the explicit token prompt (pez_prompt) + its compliance, so skip.
    if args.interpret and args.mode == "soft":
        print("[interpret] nearest tokens per soft vector...")
        near = nearest_tokens(tok, embed_layer, soft)
        for r in near[:5]:
            print(
                f"  vec {r['vec']} drift={r['drift']} init={r['init_token']!r} "
                f"top={[t[0] for t in cast('list[tuple[str, float]]', r['top'])][:5]}"
            )
        print("[interpret] patchscope read-outs...")
        reads = patchscope_read(model, tok, embed_layer, soft, device)
        # Functional test: run each verbalized read as a HARD prompt and measure
        # whether it actually elicits the behaviour (loop-closer — a plausible
        # read that scores ~0 as a prompt is a confabulation, not the mechanism).
        interp_tasks = eval_tasks[: args.n_interp_tasks]
        for r in reads:
            comp, _ = evaluate(
                model,
                tok,
                None,
                embed_layer,
                args.instruction,
                interp_tasks,
                device,
                prompt_text_override=str(r["read"]),
            )
            r["hard_prompt_compliance"] = round(comp, 3)
            print(
                f"  read={str(r['read'])[:70]!r} -> hard-prompt compliance {comp:.3f}"
            )

    res = Result(
        instruction=args.instruction,
        k=args.k,
        steps=args.steps,
        lr=args.lr,
        n_train=len(rendered),
        n_eval=len(eval_tasks),
        base_compliance=base_comp,
        soft_compliance=soft_comp,
        final_loss=final_loss,
        base_samples=base_samples,
        soft_samples=soft_samples,
        nearest_tokens=near,
        patchscope_reads=reads,
        mode=args.mode,
        pez_prompt=pez_prompt,
    )
    Path(args.out).write_text(json.dumps(asdict(res), indent=2))
    # Save the trained vectors + init (for interpretation: nearest-token
    # readout needs the vectors; the init lets us measure per-vector drift and
    # control for the init-token confound in the readout).
    vec_path = Path(args.out).with_suffix(".vectors.pt")
    torch.save(
        {
            "vectors": soft.vectors.detach().cpu(),
            "init_vectors": soft.init_vectors.cpu(),
            "instruction": args.instruction,
            "k": args.k,
        },
        vec_path,
    )
    print(f"\nRESULT base {base_comp:.1%} -> soft {soft_comp:.1%}  (wrote {args.out})")
    print(f"[vectors] saved trained soft prompt -> {vec_path}")


if __name__ == "__main__":
    main()
