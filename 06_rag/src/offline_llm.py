"""A local, deterministic stand-in for an LLM, so the demo runs with no keys.

``ExtractiveClient`` is a module 02 :class:`~llm_apis.base_client.LLMClient`, so it plugs into
:class:`~.generation.RagAnswerer` exactly like a real provider client. It does not "understand"
anything: it parses the context blocks and the question out of the prompt that
:func:`~.generation.build_prompt` produced, picks the context sentences that share the most words
with the question, and replies with the JSON the answerer asks for (``answer``, ``citations``,
``answerable``). When no sentence overlaps enough it replies ``answerable: false``.

This is demo and test infrastructure. It shows the full pipeline (retrieval, prompt, structured
reply, citation validation) end to end, but real answer quality needs a real model.
"""

import html
import json
import re

from llm_apis.base_client import LLMClient, LLMRequest, LLMResponse

from .embeddings import tokenize

_CONTEXT = re.compile(r'<context id="(\d+)"[^>]*>\n(.*?)\n</context>', re.DOTALL)
_QUESTION = re.compile(r"<question>\n(.*?)\n</question>", re.DOTALL)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_MIN_COVERAGE = 0.34


class ExtractiveClient(LLMClient):
    """Answers by extracting the best-matching sentence from the supplied context."""

    def __init__(self) -> None:
        """Create the client."""
        super().__init__("offline", "extractive-v1")

    def _send(self, request: LLMRequest) -> LLMResponse:
        prompt = request.messages[-1].content
        question_match = _QUESTION.search(prompt)
        question = html.unescape(question_match.group(1)) if question_match else ""
        wanted = set(tokenize(question))
        best: tuple[float, int, str] = (0.0, 0, "")
        for number, body in _CONTEXT.findall(prompt):
            for sentence in _SENTENCE.split(html.unescape(body)):
                sentence = sentence.strip(" -*#")
                if not sentence or not wanted:
                    continue
                coverage = len(wanted & set(tokenize(sentence))) / len(wanted)
                if coverage > best[0]:
                    best = (coverage, int(number), sentence)
        if best[0] >= _MIN_COVERAGE:
            reply = {"answer": best[2], "citations": [best[1]], "answerable": True}
        else:
            reply = {"answer": "", "citations": [], "answerable": False}
        return LLMResponse("offline", self.model, json.dumps(reply), None, 0.0, "stop")
