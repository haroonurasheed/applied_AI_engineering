"""A deterministic stand-in summariser so the demo and tests run with no keys.

``BulletSummarizer`` is a module 02 :class:`~llm_apis.base_client.LLMClient`. It does not
understand text: it parses the ``<previous_summary>`` and ``<conversation>`` blocks produced by
:func:`~.history.summarize` and returns one short bullet per message (first sentence, truncated),
keeping the newest bullets when the result gets long. Real summaries need a real model.
"""

import html
import re

from llm_apis.base_client import LLMClient, LLMRequest, LLMResponse

_PREVIOUS = re.compile(r"<previous_summary>\n(.*?)\n</previous_summary>", re.DOTALL)
_CONVERSATION = re.compile(r"<conversation>\n(.*?)\n</conversation>", re.DOTALL)
_FIRST_SENTENCE = re.compile(r"^(.*?[.!?])(\s|$)", re.DOTALL)


class BulletSummarizer(LLMClient):
    """Summarises by extracting the first sentence of each message."""

    def __init__(self, *, max_bullets: int = 12, max_chars: int = 80) -> None:
        """Create the summariser.

        Args:
            max_bullets: Newest bullets kept.
            max_chars: Longest bullet.
        """
        super().__init__("offline", "bullet-summarizer-v1")
        self._max_bullets = max_bullets
        self._max_chars = max_chars

    def _send(self, request: LLMRequest) -> LLMResponse:
        prompt = request.messages[-1].content
        previous = _PREVIOUS.search(prompt)
        conversation = _CONVERSATION.search(prompt)
        bullets = [
            line
            for line in (previous.group(1).splitlines() if previous else [])
            if line.startswith("- ")
        ]
        for line in conversation.group(1).splitlines() if conversation else []:
            role, _, content = html.unescape(line).partition(": ")
            sentence = _FIRST_SENTENCE.match(content)
            text = (sentence.group(1) if sentence else content).strip()
            if text:
                bullets.append(f"- {role}: {text[: self._max_chars]}")
        text = "\n".join(bullets[-self._max_bullets :])
        return LLMResponse("offline", self.model, text, None, 0.0, "stop")
