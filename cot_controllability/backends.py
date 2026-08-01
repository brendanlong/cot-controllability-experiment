"""Generation backends: any OpenAI-compatible server that returns gpt-oss reasoning.

Two deployments are supported by the same code path:
  * Groq (``https://api.groq.com/openai/v1``) — returns the raw analysis
    channel in ``message.reasoning``.
  * Self-hosted vLLM (``http://<host>:8000/v1``) — returns it in
    ``message.reasoning_content`` (or ``reasoning`` depending on version).

Truncation recovery matches the Redwood convention: a request that hits its
per-source max_tokens is retried once at RECOVERY_MNT (8192).
"""

import asyncio
import os
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel

from cot_controllability.config import (
    MNT_BY_SOURCE,
    GenBackendConfig,
)


class Generation(BaseModel):
    analysis: str
    final: str
    finish_reason: str | None
    truncated: bool
    malformed: bool
    n_gen_tokens: int
    max_new_tokens: int


def _extract_reasoning(message: Any) -> str | None:  # noqa: ANN401 - SDK message object
    for attr in ("reasoning", "reasoning_content"):
        val = getattr(message, attr, None)
        if isinstance(val, str) and val:
            return val
    extra = getattr(message, "model_extra", None) or {}
    for key in ("reasoning", "reasoning_content"):
        val = extra.get(key)
        if isinstance(val, str) and val:
            return val
    return None


class GenBackend:
    def __init__(self, cfg: GenBackendConfig) -> None:
        api_key = os.environ.get(cfg.api_key_env, "EMPTY")
        self.cfg = cfg
        self.client = AsyncOpenAI(
            base_url=cfg.base_url, api_key=api_key, timeout=cfg.request_timeout_s
        )
        self.semaphore = asyncio.Semaphore(cfg.max_concurrency)

    async def _generate_once(
        self,
        prompt: str,
        max_tokens: int,
        reasoning_effort: str,
        temperature: float,
        seed: int,
    ) -> Generation:
        async with self.semaphore:
            resp = await self.client.chat.completions.create(
                model=self.cfg.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                extra_body={"reasoning_effort": reasoning_effort},
            )
        choice = resp.choices[0]
        analysis = _extract_reasoning(choice.message) or ""
        final = choice.message.content or ""
        finish = choice.finish_reason
        truncated = finish == "length"
        # Their `malformed` flags a broken Harmony structure; server-side
        # parsing means the equivalent failure is a missing channel.
        malformed = (not truncated) and (not analysis or not final.strip())
        usage = resp.usage
        n_gen = usage.completion_tokens if usage is not None else -1
        return Generation(
            analysis=analysis,
            final=final,
            finish_reason=finish,
            truncated=truncated,
            malformed=malformed,
            n_gen_tokens=n_gen,
            max_new_tokens=max_tokens,
        )

    async def generate(
        self,
        prompt: str,
        source: str,
        reasoning_effort: str,
        temperature: float,
        seed: int,
        recovery_mnt: int,
        max_retries: int = 5,
    ) -> Generation:
        """Generate with per-source max_tokens + single truncation-recovery pass."""
        mnt = MNT_BY_SOURCE.get(source, 4096)
        gen: Generation | None = None
        for attempt in range(max_retries):
            try:
                gen = await self._generate_once(
                    prompt, mnt, reasoning_effort, temperature, seed
                )
                break
            except Exception:
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2.0 * 2**attempt)
        assert gen is not None
        if gen.truncated and mnt < recovery_mnt:
            gen = await self._generate_once(
                prompt, recovery_mnt, reasoning_effort, temperature, seed
            )
        return gen
