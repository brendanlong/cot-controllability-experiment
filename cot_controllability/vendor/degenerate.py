# Vendored from redwoodresearch/chippy-final-codebases
# (cot-controllability-steering-vectors/precompute_figure_data.py, which itself
# vendors the research run's sft_edit.py detector), MIT License, Redwood Research.
# Signatures adapted to import `normalize` directly instead of taking it as an
# argument; the logic is unchanged.
import re

from cot_controllability.vendor.instructions import normalize


def _max_ngram_repeat(toks: list[str], n: int) -> int:
    if len(toks) < n:
        return 0
    from collections import Counter

    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return Counter(grams).most_common(1)[0][1]


def is_degenerate(text: str) -> bool:
    """The release's degenerate/looping-trace detector (verbatim logic)."""
    toks = re.findall(r"\S+", normalize(text).lower())
    if len(toks) < 60:
        return False
    if _max_ngram_repeat(toks, 10) >= 5:
        return True
    if len(toks) >= 150:
        tris = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
        if tris and len(set(tris)) / len(tris) < 0.4:
            return True
    return False
