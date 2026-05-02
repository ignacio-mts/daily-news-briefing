"""Shared LLM provider pool with circuit breaker and RPM recovery.

Import `build_provider_pool` to get a pool with Gemini as primary and
OpenAI as fallback (when OPENAI_API_KEY is set).

Use `pool.invoke(fn)` to call any LangChain chain with automatic rotation
and recovery on rate-limit errors across all LLM stages.
"""

import os
import time
import logging
import threading
from typing import List, Optional, TypeVar, Callable

logger = logging.getLogger("news_briefing")

T = TypeVar("T")


def is_rate_limit_error(e: Exception) -> bool:
    s = str(e).upper()
    return (
        "429" in s
        or "RESOURCE_EXHAUSTED" in s
        or "TOO MANY REQUESTS" in s
        or "RATE_LIMIT" in s
        or "503" in s
        or "UNAVAILABLE" in s
    )


class ProviderEntry:
    """One LLM provider tracked by the pool."""

    def __init__(self, llm, name: str):
        self.llm = llm
        self.name = name
        self._failed_at: Optional[float] = None

    @property
    def is_available(self) -> bool:
        return self._failed_at is None

    @property
    def failed_at(self) -> Optional[float]:
        return self._failed_at

    def mark_failed(self):
        self._failed_at = time.time()

    def recover(self):
        self._failed_at = None


class ProviderPool:
    """Thread-safe LLM provider pool with circuit breaker and RPM recovery.

    Rotation policy:
      1. Try the active provider.
      2. On rate-limit error: mark it failed, advance to next available.
      3. If all providers are failed: wait until RECOVERY_WAIT seconds have elapsed
         since the *latest* failure (ensures every provider has a full RPM window),
         then mark all as recovered and try again.
      4. If all providers fail again after max_recoveries attempts: raise.

    Add more providers to the list passed at init to extend routing.
    """

    RECOVERY_WAIT = 60  # seconds — typical RPM window

    def __init__(self, providers: List[ProviderEntry]):
        self._providers = providers
        self._lock = threading.Lock()
        self._active_idx = 0

    def get_active(self) -> Optional[ProviderEntry]:
        """Return the current active provider, or None if all are failed."""
        with self._lock:
            for i in range(len(self._providers)):
                idx = (self._active_idx + i) % len(self._providers)
                if self._providers[idx].is_available:
                    self._active_idx = idx
                    return self._providers[idx]
            return None

    def on_rate_limit(self, failed: ProviderEntry) -> Optional[ProviderEntry]:
        """Mark *failed* as rate-limited and return the next available provider."""
        with self._lock:
            if not failed.is_available:
                # Another thread already handled this — return current active
                for i in range(len(self._providers)):
                    idx = (self._active_idx + i) % len(self._providers)
                    if self._providers[idx].is_available:
                        self._active_idx = idx
                        return self._providers[idx]
                return None

            failed.mark_failed()
            logger.warning(f"Circuit breaker: {failed.name} rate limited.")
            for i in range(1, len(self._providers) + 1):
                idx = (self._active_idx + i) % len(self._providers)
                if self._providers[idx].is_available:
                    self._active_idx = idx
                    logger.warning(f"  → Switching to {self._providers[idx].name}.")
                    return self._providers[idx]
            return None

    def wait_for_recovery(self):
        """Block until ALL providers' RPM windows have reset, then mark all as recovered.

        Waits from the LATEST failure so every provider gets the full RECOVERY_WAIT
        before being retried.
        """
        with self._lock:
            if any(p.is_available for p in self._providers):
                return
            latest = max(p.failed_at for p in self._providers if p.failed_at is not None)

        elapsed = time.time() - latest
        wait = self.RECOVERY_WAIT - elapsed
        if wait > 0:
            logger.warning(f"All LLM providers rate limited. Waiting {wait:.0f}s for RPM window reset...")
            time.sleep(wait)

        with self._lock:
            for p in self._providers:
                p.recover()
            self._active_idx = 0
        logger.info("Recovery complete — retrying all providers.")

    def invoke(self, fn: Callable[[ProviderEntry], T], error_prefix: str = "") -> T:
        """Call fn(provider) with automatic rotation and recovery on rate limits.

        Retries up to len(providers) recovery cycles (one per provider) before
        raising — at that point daily quotas are likely exhausted on all providers.
        """
        max_recoveries = len(self._providers)
        recovery_count = 0
        while True:
            provider = self.get_active()
            if provider is None:
                if recovery_count >= max_recoveries:
                    raise Exception(
                        f"{error_prefix}All LLM providers exhausted after {recovery_count} "
                        "recovery attempt(s) — daily quota likely reached."
                    )
                self.wait_for_recovery()
                recovery_count += 1
                continue
            try:
                return fn(provider)
            except Exception as e:
                if is_rate_limit_error(e):
                    self.on_rate_limit(provider)
                else:
                    raise


def build_provider_pool(
    gemini_model: str,
    openai_model: str = "gpt-4o-mini",
    openrouter_model: str = "openai/gpt-4o-mini",
    temperature: float = 0.0,
    openrouter_first: bool = False,
) -> ProviderPool:
    """Build a ProviderPool with configurable provider priority.

    When *openrouter_first* is False (default):
      1. Gemini (primary, requires GOOGLE_API_KEY)
      2. OpenRouter (requires OPENROUTER_API_KEY) — OpenAI-compatible router
      3. OpenAI direct (requires OPENAI_API_KEY)

    When *openrouter_first* is True (cost-optimized):
      1. OpenRouter (primary, requires OPENROUTER_API_KEY)
      2. Gemini (fallback, requires GOOGLE_API_KEY)
      3. OpenAI direct (last fallback, requires OPENAI_API_KEY)
    """
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")

    gemini_entry = ProviderEntry(
        ChatGoogleGenerativeAI(model=gemini_model, google_api_key=api_key, temperature=temperature),
        "Gemini",
    )

    openrouter_entry: Optional[ProviderEntry] = None
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if openrouter_key:
        openrouter_entry = ProviderEntry(
            ChatOpenAI(
                model=openrouter_model,
                api_key=openrouter_key,
                base_url="https://openrouter.ai/api/v1",
                temperature=temperature,
            ),
            f"OpenRouter ({openrouter_model})",
        )

    openai_entry: Optional[ProviderEntry] = None
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        openai_entry = ProviderEntry(
            ChatOpenAI(model=openai_model, api_key=openai_key, temperature=temperature),
            "OpenAI",
        )

    providers: List[ProviderEntry] = []
    if openrouter_first and openrouter_entry is not None:
        providers.append(openrouter_entry)
        providers.append(gemini_entry)
        if openai_entry is not None:
            providers.append(openai_entry)
    else:
        providers.append(gemini_entry)
        if openrouter_entry is not None:
            providers.append(openrouter_entry)
        if openai_entry is not None:
            providers.append(openai_entry)

    return ProviderPool(providers)
