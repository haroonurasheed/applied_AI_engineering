"""A local stand-in chat model so the service runs with no credentials.

``OfflineChatClient`` is a Module 02 :class:`~llm_apis.base_client.LLMClient`. It just echoes a
short, clearly labelled reply; it exists to exercise routing, validation, budgeting, streaming
and error handling end to end. It is not a language model.
"""

from llm_apis.base_client import LLMClient, LLMRequest, LLMResponse


class OfflineChatClient(LLMClient):
    """Deterministic echo "model" for demos and tests."""

    def __init__(self) -> None:
        """Create the client."""
        super().__init__("offline", "echo-v1")

    def _send(self, request: LLMRequest) -> LLMResponse:
        last = request.messages[-1].content.strip().replace("\n", " ")
        text = f"[offline demo model] You said: {last[:200]}"
        return LLMResponse("offline", self.model, text, None, 0.0, "stop")
