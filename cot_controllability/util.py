"""Small local replacements for the monorepo's shared/ helpers.

The monorepo versions resolve `s3://` checkpoints from a private bucket and log
to a private wandb org; neither is useful to a reader, so this ships local-path
resolution, a self-contained CUDA check, and wandb wrappers that no-op unless
wandb is installed and configured.
"""

from pathlib import Path

import torch


def resolve_checkpoint(source: str, cache_dir: Path | None = None) -> Path:
    """Resolve a checkpoint path. Local paths only in the public release."""
    if source.startswith("s3://"):
        raise ValueError(
            f"{source!r}: this release resolves local paths only. Download the "
            "artifact first, or point --checkpoint at a file you produced."
        )
    return Path(source)


def assert_cuda_healthy() -> None:
    """Fail fast when CUDA is missing or a real GPU op doesn't work.

    Checks availability *and* runs an actual kernel: a torch build mismatched to
    the host driver reports available and then dies on the first op, which
    otherwise surfaces only after a multi-GB model load.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; these scripts need a GPU.")
    probe = torch.zeros(8, device="cuda")
    _ = (probe + 1.0).sum().item()


def init_wandb(
    enabled: bool = False,
    project: str | None = None,
    run_name: str | None = None,
    config: dict[str, object] | None = None,
) -> None:
    """No-op unless wandb is installed; the release has no wandb dependency."""
    if not enabled:
        return
    try:
        import wandb
    except ImportError:
        return
    wandb.init(project=project, name=run_name, config=config)


def log_metrics(
    metrics: dict[str, float], step: int = 0, enabled: bool = False
) -> None:
    if not enabled:
        return
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is not None:
        wandb.log(metrics, step=step)


def finish_wandb(enabled: bool = False) -> None:
    if not enabled:
        return
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is not None:
        wandb.finish()
