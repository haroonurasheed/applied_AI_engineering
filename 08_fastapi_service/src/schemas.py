"""Request and response models: the HTTP contract, validated by Pydantic.

Every input has explicit size limits, ``extra="forbid"`` (unknown fields are errors, not ignored)
and no client-controlled ``system`` role: callers can send ``user`` and ``assistant`` turns only,
so they cannot override the service's instructions.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

MAX_MESSAGE_CHARS = 8_000
MAX_MESSAGES = 50
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Strict(BaseModel):
    """Base model: unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


class Message(Strict):
    """One conversation turn sent by the client."""

    role: Literal["user", "assistant"]
    content: NonBlank = Field(max_length=MAX_MESSAGE_CHARS)


class ChatRequest(Strict):
    """A chat turn: the conversation so far, ending with the user's message."""

    messages: list[Message] = Field(min_length=1, max_length=MAX_MESSAGES)
    max_tokens: int | None = Field(default=None, ge=1, le=100_000)

    @field_validator("messages")
    @classmethod
    def _ends_with_user(cls, value: list[Message]) -> list[Message]:
        if value[-1].role != "user":
            raise ValueError("the last message must come from the user")
        return value


class UsageOut(Strict):
    """Provider-reported token usage."""

    input_tokens: int
    output_tokens: int


class ContextInfo(Strict):
    """What the context budgeter did."""

    estimated_input_tokens: int
    history_dropped: int


class ChatResponse(Strict):
    """A complete chat answer."""

    reply: str
    provider: str
    model: str
    usage: UsageOut | None
    context: ContextInfo
    request_id: str


class RagQueryRequest(Strict):
    """A question for the knowledge base."""

    question: NonBlank = Field(max_length=1_000)


class CitationOut(Strict):
    """A verified citation."""

    number: int
    source: str
    section: str
    score: float


class RagQueryResponse(Strict):
    """A grounded answer with verified citations (or an explicit refusal)."""

    answer: str
    status: Literal["answered", "no_context", "not_answerable", "uncited"]
    citations: list[CitationOut]
    retrieved: int
    request_id: str


class RagSearchRequest(Strict):
    """A retrieval-only query."""

    query: NonBlank = Field(max_length=500)


class PassageOut(Strict):
    """One retrieved passage."""

    rank: int
    score: float
    source: str
    section: str
    text: str


class RagSearchResponse(Strict):
    """Ranked passages (possibly none)."""

    passages: list[PassageOut]
    request_id: str


class ToolInfo(Strict):
    """A tool the service can run."""

    name: str
    description: str
    input_schema: dict[str, Any]


class ToolListResponse(Strict):
    """The available tools."""

    tools: list[ToolInfo]


class ToolCallRequest(Strict):
    """Arguments for one tool call (validated against the tool's own schema)."""

    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallResponse(Strict):
    """The outcome of a tool call; ``ok=False`` is a normal domain outcome."""

    ok: bool
    result: Any | None = None
    error: dict[str, Any] | None = None
    request_id: str


class HealthResponse(Strict):
    """Liveness/readiness."""

    status: Literal["ok", "unavailable"]
    detail: dict[str, Any] = Field(default_factory=dict)
