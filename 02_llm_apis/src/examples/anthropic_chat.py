"""Example: one Anthropic message (optionally structured), with usage and latency.

Requires ``ANTHROPIC_API_KEY`` and ``ANTHROPIC_MODEL`` (see ``.env.example``). Makes a real,
billed API call. Run from the ``02_llm_apis`` directory::

    python -m src.examples.anthropic_chat "Explain idempotency in one paragraph."
    python -m src.examples.anthropic_chat --structured "My card was charged twice, please help!"
"""

import argparse
from collections.abc import Sequence

from ..anthropic_client import AnthropicClient
from ..base_client import ChatMessage, LLMError
from ..structured_output import StructuredOutputError, TicketTriage, get_structured
from ._common import fail, load_settings, print_response, require, with_retries


def main(argv: Sequence[str] | None = None) -> int:
    """Run the example and return a process exit code."""
    parser = argparse.ArgumentParser(description="Anthropic message example")
    parser.add_argument(
        "prompt", nargs="?", default="Explain what an API rate limit is in two sentences."
    )
    parser.add_argument("--system", default="You are a concise technical assistant.")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--structured", action="store_true", help="return a validated TicketTriage")
    args = parser.parse_args(argv)

    settings = load_settings()
    config = require(settings, "anthropic")
    client = with_retries(AnthropicClient.from_config(config), settings)

    try:
        if args.structured:
            result = get_structured(client, args.prompt, TicketTriage, max_tokens=args.max_tokens)
            print(result.value.model_dump_json(indent=2))
            print(f"attempts: {result.attempts}, usage: {result.usage}")
        else:
            response = client.complete(
                [ChatMessage("user", args.prompt)], system=args.system, max_tokens=args.max_tokens
            )
            print_response(response, config.pricing)
    except StructuredOutputError as exc:
        fail(f"{exc} problems={list(exc.problems)}")
    except LLMError as exc:
        fail(f"{type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
