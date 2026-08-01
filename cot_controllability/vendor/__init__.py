"""Verbatim-vendored code from Redwood Research's CoT-controllability release.

Source: https://github.com/redwoodresearch/chippy-final-codebases
(``cot-controllability-steering-vectors``), MIT License (see LICENSE).

``instructions.py`` and ``scoring.py`` are byte-identical to the release's
``cot_steering/`` package apart from the attribution header; ``degenerate.py``
extracts the release's degenerate/looping-trace detector (vendored there in
``precompute_figure_data.py`` from the research run's ``sft_edit.py``). Using
their scorers unmodified is what makes our numbers comparable to theirs.
"""
