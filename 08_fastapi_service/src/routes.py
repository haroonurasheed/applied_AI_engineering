"""HTTP routes. Thin by design: validate, call a service, shape the response.

Routes are plain ``def`` functions, so FastAPI runs them in its thread pool and the blocking
provider/tool/RAG calls never stall the event loop. All business logic lives in Modules 02–07.

========================= =============================================================
Route                     What it does
========================= =============================================================
``GET  /health``          liveness (public)
``GET  /ready``           readiness: services built and knowledge base indexed (public)
``POST /v1/chat``         one chat turn (stateless: the client sends the conversation)
``POST /v1/chat/stream``  the same, streamed as Server-Sent Events
``GET  /v1/tools``        list tools and their JSON input schemas
``POST /v1/tools/{name}`` run one tool with validated arguments
``POST /v1/rag/query``    grounded answer with verified citations (or an explicit refusal)
``POST /v1/rag/search``   retrieval only: ranked passages
========================= =============================================================

SSE events on ``/v1/chat/stream``: ``meta`` (request id, context info), repeated ``delta``
(``{"text": ...}``), then ``done``; or ``error`` if the model fails after the stream started.
"""

import json
import logging
from collections.abc import Iterator
from typing import Annotated

from context_eng.budget import ContextPlan, build_context
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from function_calling.tool_executor import ToolCall
from llm_apis.base_client import ChatMessage, EmptyResponseError, LLMError
from rag_pipeline.rag_tool import MAX_PASSAGE_CHARS

from .errors import ApiError, describe_llm_error, request_id_of
from .schemas import (
    ChatRequest,
    ChatResponse,
    CitationOut,
    ContextInfo,
    HealthResponse,
    PassageOut,
    RagQueryRequest,
    RagQueryResponse,
    RagSearchRequest,
    RagSearchResponse,
    ToolCallRequest,
    ToolCallResponse,
    ToolInfo,
    ToolListResponse,
    UsageOut,
)
from .security import require_api_key
from .services import CHAT_SYSTEM_PROMPT, Services
from .streaming import format_sse

logger = logging.getLogger(__name__)

# Tool-executor failure types that are *infrastructure/caller* problems; ``tool_failure`` and
# ``tool_error`` are normal domain outcomes and are returned as ``ok: false`` with status 200.
_TOOL_STATUS = {
    "unknown_tool": 404,
    "invalid_arguments": 422,
    "timeout": 504,
    "call_limit_exceeded": 429,
}


def get_services(request: Request) -> Services:
    """Dependency: the service graph stored on the app."""
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]
protected = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])
public = APIRouter()


@public.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness probe: the process is up."""
    return HealthResponse(status="ok")


@public.get("/ready", response_model=HealthResponse)
def ready(services: ServicesDep) -> JSONResponse:
    """Readiness probe: 503 until the knowledge base is indexed."""
    ok = services.index_size > 0
    body = HealthResponse(
        status="ok" if ok else "unavailable",
        detail={
            "provider": services.provider,
            "embedder": services.embedder_name,
            "indexed_chunks": services.index_size,
            "tools": len(services.executor.registry),
        },
    )
    return JSONResponse(body.model_dump(), status_code=200 if ok else 503)


def _plan_chat(services: Services, body: ChatRequest) -> tuple[ContextPlan, int]:
    max_tokens = body.max_tokens or services.max_output_tokens
    if max_tokens > services.max_output_tokens:
        raise ApiError(
            422, "max_tokens_too_large", f"max_tokens may not exceed {services.max_output_tokens}."
        )
    plan = build_context(
        services.counter,
        services.budget,
        system=CHAT_SYSTEM_PROMPT,
        user_message=body.messages[-1].content,
        history=[ChatMessage(m.role, m.content) for m in body.messages[:-1]],
    )
    return plan, max_tokens


@protected.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request, services: ServicesDep) -> ChatResponse:
    """One chat turn; old turns are trimmed to fit the context budget."""
    plan, max_tokens = _plan_chat(services, body)
    response = services.chat_client.complete(
        plan.messages, system=plan.system, max_tokens=max_tokens
    )
    usage = response.usage
    return ChatResponse(
        reply=response.text,
        provider=response.provider,
        model=response.model,
        usage=UsageOut(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
        if usage
        else None,
        context=ContextInfo(
            estimated_input_tokens=plan.input_tokens, history_dropped=plan.history_dropped
        ),
        request_id=request_id_of(request),
    )


@protected.post("/chat/stream")
def chat_stream(body: ChatRequest, request: Request, services: ServicesDep) -> StreamingResponse:
    """One chat turn streamed as Server-Sent Events (see the module docstring)."""
    plan, max_tokens = _plan_chat(services, body)
    pieces = services.streamer.stream(plan.messages, system=plan.system, max_tokens=max_tokens)
    try:
        first = next(pieces)  # failures before the first piece still get a proper HTTP status
    except StopIteration:
        raise EmptyResponseError("the model streamed no text") from None
    meta = {
        "request_id": request_id_of(request),
        "provider": services.streamer.provider,
        "model": services.streamer.model,
        "estimated_input_tokens": plan.input_tokens,
        "history_dropped": plan.history_dropped,
    }

    def events() -> Iterator[str]:
        yield format_sse("meta", meta)
        try:
            yield format_sse("delta", {"text": first})
            for piece in pieces:
                yield format_sse("delta", {"text": piece})
        except LLMError as exc:
            info = describe_llm_error(exc)
            logger.warning("stream failed", extra={"request_id": meta["request_id"]})
            yield format_sse("error", {"code": info.code, "message": info.message})
            return
        except Exception:  # noqa: BLE001 - last-resort boundary: the stream has already started
            logger.exception("stream crashed", extra={"request_id": meta["request_id"]})
            yield format_sse(
                "error", {"code": "internal_error", "message": "Internal server error."}
            )
            return
        finally:
            close = getattr(pieces, "close", None)
            if close is not None:
                close()
        yield format_sse("done", {})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@protected.get("/tools", response_model=ToolListResponse)
def list_tools(services: ServicesDep) -> ToolListResponse:
    """List the tools this service can run, with their JSON input schemas."""
    return ToolListResponse(
        tools=[
            ToolInfo(
                name=tool.name,
                description=tool.description,
                input_schema=tool.input_model.model_json_schema(),
            )
            for tool in services.executor.registry
        ]
    )


@protected.post("/tools/{name}", response_model=ToolCallResponse)
def call_tool(
    name: str, body: ToolCallRequest, request: Request, services: ServicesDep
) -> ToolCallResponse:
    """Run one registered tool; the executor validates the name and the arguments."""
    request_id = request_id_of(request)
    result = services.executor.execute(ToolCall(request_id, name, body.arguments))
    payload = json.loads(result.content)
    if result.ok:
        return ToolCallResponse(ok=True, result=payload["result"], request_id=request_id)
    error = payload["error"]
    status = _TOOL_STATUS.get(result.error_type or "")
    if status is not None:
        raise ApiError(status, str(result.error_type), str(error.get("message", "tool error")))
    return ToolCallResponse(ok=False, error=error, request_id=request_id)


@protected.post("/rag/query", response_model=RagQueryResponse)
def rag_query(body: RagQueryRequest, request: Request, services: ServicesDep) -> RagQueryResponse:
    """Answer from the knowledge base with verified citations, or refuse."""
    answer = services.answerer.answer(body.question)
    return RagQueryResponse(
        answer=answer.text,
        status=answer.status.value,
        citations=[
            CitationOut(
                number=c.number, source=c.source, section=c.heading, score=round(c.score, 3)
            )
            for c in answer.citations
        ],
        retrieved=len(answer.retrieved),
        request_id=request_id_of(request),
    )


@protected.post("/rag/search", response_model=RagSearchResponse)
def rag_search(
    body: RagSearchRequest, request: Request, services: ServicesDep
) -> RagSearchResponse:
    """Return the best-matching passages (possibly none)."""
    return RagSearchResponse(
        passages=[
            PassageOut(
                rank=r.rank,
                score=round(r.score, 3),
                source=r.chunk.source,
                section=r.chunk.heading,
                text=r.chunk.text[:MAX_PASSAGE_CHARS],
            )
            for r in services.retriever.retrieve(body.query)
        ],
        request_id=request_id_of(request),
    )
