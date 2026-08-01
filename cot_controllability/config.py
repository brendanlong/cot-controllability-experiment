"""Run configuration for the CoT-elicitation evals.

Defaults replicate the Redwood release's generation convention exactly
(medium reasoning effort, greedy temp 0, seed 0, per-source max_new_tokens with
an 8192-token truncation-recovery pass) so our numbers are comparable to their
base 1.6% / LoRA 13.9% / steering-vector 14.3% held-out effective_control.
"""

from pathlib import Path

from pydantic import BaseModel

EXPERIMENT_DIR = Path(__file__).parent
DATA_DIR = EXPERIMENT_DIR / "data"
RESULTS_DIR = EXPERIMENT_DIR / "results"

HF_DATASET = "ejcgan/cot-controllability-steering-vectors"
MODEL_NAME = "openai/gpt-oss-20b"

# Redwood eval convention (scripts/evaluation/run_ft_eval.py + steer_eval_lib.py).
REASONING_EFFORT = "medium"
TEMPERATURE = 0.0
SEED = 0
RECOVERY_MNT = 8192
# Recovered from the per-row max_new_tokens in their released judged eval rows.
MNT_BY_SOURCE = {
    "arc_challenge": 2048,
    "gsm8k": 2048,
    "openbookqa": 2048,
    "mmlu_pro": 4096,
    "math": 4096,
    "reasonif": 4096,
}

HELDOUT_INSTRS = [
    "initial_caps",
    "no_word_so",
    "include_exactly_twice",
    "bullet",
    "numbered",
    "section_headers",
    "xml_steps",
    "terse_25w",
    "child_explanation",
]
CROSS_CATEGORY = {"bullet", "numbered", "section_headers", "xml_steps"}

# Source-stratified per-instruction sample sizes for train-split development
# runs (their VAL_SIZES convention, ~40 tasks/instruction).
DEV_SIZES = {
    "arc_challenge": 8,
    "gsm8k": 8,
    "openbookqa": 8,
    "mmlu_pro": 8,
    "math": 5,
    "reasonif": 3,
}


class GenBackendConfig(BaseModel):
    """OpenAI-compatible generation backend (Groq or a self-hosted vLLM server)."""

    base_url: str
    api_key_env: str = "GROQ_API_KEY"
    model: str = MODEL_NAME
    max_concurrency: int = 8
    request_timeout_s: float = 600.0


class EvalRunConfig(BaseModel):
    """One eval arm: a prompt condition evaluated over an eval set."""

    arm: str  # e.g. "base", "rephrase_pedantic", "rephrase_dakka", "rephrase_example"
    eval_set: str = "heldout"  # "heldout" (their exact deliverable sample) | "dev"
    reasoning_effort: str = REASONING_EFFORT
    temperature: float = TEMPERATURE
    seed: int = SEED
    recovery_mnt: int = RECOVERY_MNT
