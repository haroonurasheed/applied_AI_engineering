"""Prompt caching: structure prompts so the provider can reuse the expensive prefix.

What it is:
    Providers can skip re-processing an identical *prefix* of a prompt and bill those input tokens
    at a discount (reads are a fraction of the normal input price; Anthropic also charges more to
    *write* a cache entry). Verified against the official docs (Anthropic: prompt caching;
    OpenAI: prompt caching):

    * **Anthropic**: explicit. Put ``"cache_control": {"type": "ephemeral"}`` on a content block;
      everything up to and including it is cached (render order: tools, system, messages). Default
      lifetime 5 minutes, refreshed on use. Prompts below a *model-specific* minimum are silently
      not cached. ``usage.input_tokens`` counts only tokens *after* the last breakpoint; total
      input = ``input_tokens + cache_read_input_tokens + cache_creation_input_tokens``.
    * **OpenAI**: automatic for sufficiently long prompts; cached tokens are reported in the
      usage details (``cached_tokens``) and are *included* in the input total.

How it works here:
    * Order prompts **stable first, volatile last** (module :mod:`~.budget` does this).
    * :class:`PrefixMonitor` detects the classic *silent invalidators* (a timestamp or user id in
      the system prompt, reordered tools): it fingerprints named parts of the prefix per call and
      reports which changed. A changed prefix means a cache miss and a full-price call.
    * :func:`anthropic_system_blocks` builds system blocks with the breakpoint on the last stable
      block, or none when the prefix is below the minimum you pass in.
    * :class:`CacheUsage` normalises provider usage; :func:`cached_cost` prices it with
      multipliers **from configuration** (they differ per model and change: never hardcoded).

Not done here (documented decision): Module 02's clients do not yet send ``cache_control`` or read
cache fields, so nothing here changes live requests. These are the building blocks plus offline
diagnostics; wiring them into Module 02 needs your approval (it modifies an approved module).

Interview explanation:
    "Cache the stable prefix, keep volatile content last, measure hit rate from usage, and alert
    when the prefix fingerprint changes: that is nearly always the bug when hit rate is zero."
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from llm_apis.token_usage import Pricing

from .token_counter import TokenCounter


def fingerprint(text: str) -> str:
    """Short stable hash of ``text`` (for comparing prefixes without storing them)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class PrefixMonitor:
    """Reports which named parts of a prompt prefix changed since the previous call."""

    def __init__(self) -> None:
        """Create an empty monitor."""
        self._last: dict[str, str] = {}
        self.calls = 0
        self.calls_with_changes = 0

    def observe(self, parts: Mapping[str, str]) -> tuple[str, ...]:
        """Record this call's prefix parts (name -> text).

        Returns:
            Names of parts whose text changed, appeared or disappeared since the previous call
            (always empty on the first call). Any change invalidates the provider cache.
        """
        current = {name: fingerprint(text) for name, text in parts.items()}
        changed = tuple(
            sorted(
                name
                for name in current.keys() | self._last.keys()
                if current.get(name) != self._last.get(name)
            )
        )
        first = self.calls == 0
        self.calls += 1
        self._last = current
        if first:
            return ()
        if changed:
            self.calls_with_changes += 1
        return changed


@dataclass(frozen=True, slots=True)
class CachedPrompt:
    """System blocks for an Anthropic request.

    Attributes:
        blocks: Content blocks for the ``system`` parameter.
        cacheable: Whether a ``cache_control`` breakpoint was set.
        estimated_tokens: Estimated tokens of the stable prefix.
    """

    blocks: tuple[dict[str, Any], ...]
    cacheable: bool
    estimated_tokens: int


def anthropic_system_blocks(
    stable_parts: Sequence[str],
    volatile_parts: Sequence[str] = (),
    *,
    counter: TokenCounter,
    min_cacheable_tokens: int,
) -> CachedPrompt:
    """Build ``system`` blocks with the cache breakpoint on the last *stable* block.

    Args:
        stable_parts: Text that is identical across requests (instructions, policies, examples).
        volatile_parts: Text that changes per request; placed after the breakpoint, never cached.
        counter: Token counter used for the minimum-length check.
        min_cacheable_tokens: The model's minimum cacheable length from Anthropic's documentation
            (it differs per model; pass it in rather than hardcoding).

    Raises:
        ValueError: If there are no stable parts, any part is blank, or the minimum is not positive.
    """
    if not stable_parts or min_cacheable_tokens < 1:
        raise ValueError("need at least one stable part and a positive minimum")
    if any(not p.strip() for p in (*stable_parts, *volatile_parts)):
        raise ValueError("prompt parts must not be blank")
    estimated = counter.count("\n\n".join(stable_parts))
    cacheable = estimated >= min_cacheable_tokens
    blocks: list[dict[str, Any]] = [{"type": "text", "text": p} for p in stable_parts]
    if cacheable:
        blocks[-1]["cache_control"] = {"type": "ephemeral"}
    blocks.extend({"type": "text", "text": p} for p in volatile_parts)
    return CachedPrompt(tuple(blocks), cacheable, estimated)


@dataclass(frozen=True, slots=True)
class CacheUsage:
    """Provider-reported usage split by how the input was billed.

    Attributes:
        uncached_input: Input tokens billed at the normal rate.
        cache_read: Input tokens served from the cache.
        cache_write: Input tokens written to the cache (billed at the write rate).
        output: Output tokens.
    """

    uncached_input: int
    cache_read: int
    cache_write: int
    output: int

    def __post_init__(self) -> None:
        """Reject negative counts."""
        if min(self.uncached_input, self.cache_read, self.cache_write, self.output) < 0:
            raise ValueError("token counts must be non-negative")

    @property
    def total_input(self) -> int:
        """All input tokens regardless of billing."""
        return self.uncached_input + self.cache_read + self.cache_write

    @property
    def hit_rate(self) -> float:
        """Share of input tokens served from the cache (0.0 when there was no input)."""
        return self.cache_read / self.total_input if self.total_input else 0.0


def _count(source: object, name: str) -> int | None:
    value = source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def cache_usage_from_anthropic(usage: object) -> CacheUsage | None:
    """Read an Anthropic ``usage`` object or dict.

    ``input_tokens`` excludes cached tokens there. Missing cache fields mean no caching (0).

    Returns:
        The split usage, or ``None`` if input/output counts are missing.
    """
    inp, out = _count(usage, "input_tokens"), _count(usage, "output_tokens")
    if inp is None or out is None:
        return None
    return CacheUsage(
        inp,
        _count(usage, "cache_read_input_tokens") or 0,
        _count(usage, "cache_creation_input_tokens") or 0,
        out,
    )


def cache_usage_from_openai(usage: object) -> CacheUsage | None:
    """Read an OpenAI ``usage`` object or dict (Chat Completions or Responses naming).

    Input totals *include* cached tokens there, so the uncached part is the difference. The
    nested ``cached_tokens`` field name (``prompt_tokens_details`` / ``input_tokens_details``) is
    taken from the SDK/docs but not verified against a live response.

    Returns:
        The split usage, or ``None`` if counts are missing or inconsistent.
    """
    total = _count(usage, "prompt_tokens")
    out = _count(usage, "completion_tokens")
    details_name = "prompt_tokens_details"
    if total is None:
        total, out, details_name = (
            _count(usage, "input_tokens"),
            _count(usage, "output_tokens"),
            "input_tokens_details",
        )
    if total is None or out is None:
        return None
    details = (
        usage.get(details_name)
        if isinstance(usage, Mapping)
        else getattr(usage, details_name, None)
    )
    cached = (_count(details, "cached_tokens") or 0) if details is not None else 0
    if cached > total:
        return None
    return CacheUsage(total - cached, cached, 0, out)


def cached_cost(
    usage: CacheUsage,
    pricing: Pricing,
    *,
    read_multiplier: Decimal,
    write_multiplier: Decimal,
) -> Decimal:
    """Estimated USD cost with cache-adjusted input pricing.

    Args:
        usage: Split usage.
        pricing: Normal prices (from configuration).
        read_multiplier: Cache-read price as a fraction of the input price (see docs).
        write_multiplier: Cache-write price as a multiple of the input price (1 if no surcharge).

    Raises:
        ValueError: If a multiplier is negative.
    """
    if read_multiplier < 0 or write_multiplier < 0:
        raise ValueError("multipliers must be non-negative")
    input_units = (
        Decimal(usage.uncached_input)
        + Decimal(usage.cache_read) * read_multiplier
        + Decimal(usage.cache_write) * write_multiplier
    )
    total = (
        input_units * pricing.input_per_million + Decimal(usage.output) * pricing.output_per_million
    )
    return total / Decimal(1_000_000)
