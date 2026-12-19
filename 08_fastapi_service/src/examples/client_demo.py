"""Offline demo: call every endpoint in-process with FastAPI's ``TestClient`` (no port, no keys).

From the ``08_fastapi_service`` directory::

    python -m src.examples.client_demo
"""

import json
import sys
from typing import Any

from fastapi.testclient import TestClient
from httpx2 import Response

from ..app import create_app
from ..settings import ServiceSettings

DEMO_KEY = "demo-key-not-a-secret"


def show(title: str, response_text: str, status: int) -> None:
    """Print one exchange."""
    print(f"\n== {title} -> HTTP {status}\n{response_text.strip()}")


def main() -> int:
    """Exercise the API offline and print the responses."""
    settings = ServiceSettings(_env_file=None, service_api_keys=DEMO_KEY)  # type: ignore[call-arg,arg-type]
    headers = {"X-API-Key": DEMO_KEY}
    with TestClient(create_app(settings)) as client:

        def post(path: str, payload: dict[str, Any], *, auth: bool = True) -> Response:
            return client.post(path, json=payload, headers=headers if auth else {})

        hello = {"messages": [{"role": "user", "content": "Hello there"}]}
        order = {"arguments": {"order_id": "ORD-20001", "customer_id": "CUST-1001"}}
        steps = [
            ("health", client.get("/health")),
            ("ready", client.get("/ready")),
            ("chat", post("/v1/chat", hello)),
            (
                "rag query",
                post("/v1/rag/query", {"question": "How long do I have to return an item?"}),
            ),
            (
                "rag refusal",
                post("/v1/rag/query", {"question": "What is the capital of Australia?"}),
            ),
            ("tool call", post("/v1/tools/order_status", order)),
            ("no API key", post("/v1/chat", hello, auth=False)),
        ]
        for title, response in steps:
            show(title, json.dumps(response.json(), indent=2)[:600], response.status_code)
        with client.stream(
            "POST", "/v1/chat/stream", headers=headers,
            json={"messages": [{"role": "user", "content": "Stream please"}]},
        ) as stream:  # fmt: skip
            body = "".join(stream.iter_text())
        show("chat stream (SSE)", body, stream.status_code)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
