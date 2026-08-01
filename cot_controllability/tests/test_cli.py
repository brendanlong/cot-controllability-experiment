"""The entry point is a layer nothing else tests.

A `--prefix-position developer` run reached a GPU, loaded 40 GB of weights, and
died on `invalid choice` — because a string-replace edit to the argparse
`choices` list silently missed after the formatter reflowed that line. Lint,
pyright and the unit tests all passed: the code was valid, the option just
wasn't wired. Verifying the rendering helpers directly (as I did) never touches
argparse.
"""

import subprocess
import sys


def _help(module: str) -> str:
    out = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )
    return out.stdout


def test_hull_prompt_offers_every_implemented_prefix_position() -> None:
    text = _help("cot_controllability.hull_prompt")
    for pos in ("pre_system", "user_head", "developer"):
        assert pos in text, f"--prefix-position is missing {pos!r}"
