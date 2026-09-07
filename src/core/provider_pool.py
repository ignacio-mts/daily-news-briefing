"""Shared LLM provider pool with circuit breaker and RPM recovery.

Import `build_provider_pool` to get a pool with Gemini as primary and
OpenAI as fallback (when OPENAI_API_KEY is set).

Use `pool.invoke(fn)` to call any LangChain chain with automatic rotation
and recovery on rate-limit errors across all LLM stages.
"""

import os
import json
import time
import logging
import threading
from typing import List, Optional, TypeVar, Callable
from urllib.request import Request, urlopen

logger = logging.getLogger("news_briefing")

T = TypeVar("T")

# Process-wide cache so we only hit the OpenRouter key endpoint once per run.
# Sentinel "unset" distinguishes "not fetched yet" from "fetched, unknown".
_cached_rps: "Optional[float]" = None
_rps_fetched = False


def _interval_seconds(interval: str) -> float:
    """Parse an OpenRouter interval string ('10s', '1m', '60') into seconds."""
    interval = str(interval).strip().lower()
    try:
        if interval.endswith("ms"):
            return float(interval[:-2]) / 1000.0
        if interval.endswith("s"):
            return float(interval[:-1])
        if interval.endswith("m"):
            return float(interval[:-1]) * 60.0
        if interval.endswith("h"):
            return float(interval[:-1]) * 3600.0
        return float(interval)
    except ValueError:
        return 0.0


def get_account_rps(timeout: float = 8.0) -> Optional[float]:
    """Best-effort lookup of this key's allowed requests-per-second.

    OpenRouter caps concurrency at roughly 1 request/sec per USD of credit
    balance (min 1, max 500), and `GET /api/v1/key` reports the current
    allowance in `data.rate_limit` as {requests, interval}. Returns the
    requests-per-second figure, or None if it can't be determined (caller
    should fall back to a static default). Cached for the process. Never raises.
    """
    global _cached_rps, _rps_fetched
    if _rps_fetched:
        return _cached_rps
    _rps_fetched = True  # only ever try once per run, even on failure

    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    try:
        req = Request(
            "https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {key}"},
        )
        with urlopen(req, timeout=timeout) as resp:
            data = json.load(resp).get("data", {}) or {}
        rl = data.get("rate_limit") or {}
        requests = float(rl.get("requests", 0) or 0)
        secs = _interval_seconds(rl.get("interval", ""))
        if requests <= 0 or secs <= 0:
            logger.warning("OpenRouter rate_limit missing/unparseable — using static defaults.")
            return None
        _cached_rps = requests / secs
        logger.info(
            f"OpenRouter rate limit: {requests:g} req / {rl.get('interval')} "
            f"= {_cached_rps:.2f} rps (is_free_tier={data.get('is_free_tier')})"
        )
        return _cached_rps
    except Exception as e:
        logger.warning(f"Could not fetch OpenRouter rate limit ({e}) — using static defaults.")
        return None


def recommended_max_workers(default: int, cap: int = 8, floor: int = 2) -> int:
    """ThreadPool size that respects OpenRouter's per-key rate limit.

    Maps the account's requests-per-second to a concurrency level, clamped to
    [floor, cap] so we neither serialize unnecessarily nor burst into 429s.
    Falls back to *default* whenever the limit can't be determined.
    """
    rps = get_account_rps()
    if rps is None:
        return default
    return max(floor, min(cap, int(rps)))


def is_rate_limit_error(e: Exception) -> bool:
    s = str(e).upper()
    return (
        "429" in s
        or "RESOURCE_EXHAUSTED" in s
        or "TOO MANY REQUESTS" in s
        or "RATE_LIMIT" in s
        or "503" in s
        or "UNAVAILABLE" in s
        or "THROTTL" in s  # Bedrock ThrottlingException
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

    # OpenRouter upstream-provider throttles reset faster than a 60s RPM window,
    # and provider-level fallback (sort=throughput, allow_fallbacks) handles most
    # 429s server-side before we ever rotate models.
    RECOVERY_WAIT = 20  # seconds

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


# Default OpenRouter fallback chain — ordered cheapest → most expensive.
# All providers travel through OpenRouter so we have a single billing
# surface and a consistent OpenAI-compatible interface.
DEFAULT_OPENROUTER_CHAIN: List[str] = [
    "qwen/qwen3-235b-a22b-2507",   # ~$0.071 / $0.10  per 1M — primary
    "deepseek/deepseek-v3.2",       # ~$0.14  / $0.28  per 1M — first fallback
    "google/gemini-2.5-flash",      # ~$0.30  / $2.50  per 1M — second fallback
    "openai/gpt-4o-mini",           # ~$0.15  / $0.60  per 1M — last resort
]


# Default Bedrock chain (via the native Converse API using a Bedrock API key as
# bearer token). Amazon Nova Pro is the quality primary; Nova Lite the cheaper
# fallback used on throttling. Both return clean text (no inline reasoning), so
# they work directly with PydanticOutputParser and with_structured_output.
# Claude is not usable on this account (marked legacy / EOL); gpt-oss on the
# OpenAI-compatible endpoint leaks <reasoning> into content and is avoided.
DEFAULT_BEDROCK_CHAIN: List[str] = [
    "us.amazon.nova-pro-v1:0",   # quality primary
    "us.amazon.nova-lite-v1:0",  # cheaper fallback on throttling
]


def _build_bedrock_pool(
    models: Optional[List[str]],
    temperature: float,
    max_tokens: int,
) -> ProviderPool:
    """Build a ProviderPool backed by Amazon Bedrock (Converse API).

    Auth uses the Bedrock API key exposed as the AWS_BEARER_TOKEN_BEDROCK
    environment variable, which botocore/langchain-aws pick up automatically.
    Region comes from BEDROCK_REGION (default us-east-1).
    """
    from langchain_aws import ChatBedrockConverse

    if not os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        raise ValueError("AWS_BEARER_TOKEN_BEDROCK not set (required for LLM_BACKEND=bedrock)")

    region = os.getenv("BEDROCK_REGION") or os.getenv("AWS_REGION") or "us-east-1"

    if models is None:
        env_models = os.getenv("BEDROCK_MODELS")
        models = [m.strip() for m in env_models.split(",") if m.strip()] if env_models else DEFAULT_BEDROCK_CHAIN

    providers: List[ProviderEntry] = [
        ProviderEntry(
            ChatBedrockConverse(
                model=model_id,
                region_name=region,
                temperature=temperature,
                max_tokens=max_tokens,
            ),
            f"Bedrock ({model_id})",
        )
        for model_id in models
    ]
    if not providers:
        raise ValueError("No Bedrock models configured — check BEDROCK_MODELS.")
    logger.info(f"LLM backend: Bedrock ({region}) chain={models}")
    return ProviderPool(providers)


def build_provider_pool(
    gemini_model: Optional[str] = None,
    openrouter_model: Optional[str] = None,
    openrouter_models: Optional[List[str]] = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> ProviderPool:
    """Build a ProviderPool for the configured LLM backend.

    The backend is chosen via the LLM_BACKEND env var:
      - "bedrock": Amazon Bedrock Converse (Nova Pro → Nova Lite by default),
        authenticated with a Bedrock API key in AWS_BEARER_TOKEN_BEDROCK.
      - "openrouter" (default): the OpenRouter chain below.

    Parameters
    ----------
    openrouter_models:
        Ordered list of OpenRouter model IDs. Each becomes a separate
        ProviderEntry tried in sequence. Defaults to DEFAULT_OPENROUTER_CHAIN
        (Qwen3 → DeepSeek → Gemini Flash → GPT-4o-mini) when neither this
        nor *openrouter_model* is provided.
    openrouter_model:
        Backwards-compat shorthand for *openrouter_models=[openrouter_model]*.
    gemini_model:
        Deprecated/ignored — kept for call-site backwards compatibility.
    max_tokens:
        Max output tokens (used by the Bedrock backend; the OpenRouter chain
        leaves it unset so each model uses its own default).
    """
    backend = (os.getenv("LLM_BACKEND") or "openrouter").strip().lower()
    if backend == "bedrock":
        return _build_bedrock_pool(None, temperature, max_tokens)

    from langchain_openai import ChatOpenAI

    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_key:
        raise ValueError("OPENROUTER_API_KEY not set")

    # Resolve OpenRouter chain
    if openrouter_models is None:
        if openrouter_model is not None:
            openrouter_models = [openrouter_model]
        else:
            openrouter_models = DEFAULT_OPENROUTER_CHAIN

    # Provider routing: prefer high-throughput upstream providers and let
    # OpenRouter fall back across all providers of a model on 429/5xx. This
    # absorbs most upstream throttling server-side before our circuit breaker
    # ever rotates to the next model in the chain.
    provider_routing = {"sort": "throughput", "allow_fallbacks": True}

    providers: List[ProviderEntry] = [
        ProviderEntry(
            ChatOpenAI(
                model=model_id,
                api_key=openrouter_key,
                base_url="https://openrouter.ai/api/v1",
                temperature=temperature,
                # Don't let the OpenAI SDK retry internally: the ProviderPool
                # already handles 429s by rotating models and waiting for
                # recovery. SDK-level retries stacked on top of pool retries are
                # what compounded throttled-day latency. Fail fast (60s) so a
                # stalled upstream rotates instead of hanging the whole batch.
                max_retries=0,
                timeout=60,
                extra_body={"provider": provider_routing},
            ),
            f"OpenRouter ({model_id})",
        )
        for model_id in openrouter_models
    ]

    if not providers:
        raise ValueError("No LLM providers available — check OPENROUTER_API_KEY.")

    return ProviderPool(providers)
