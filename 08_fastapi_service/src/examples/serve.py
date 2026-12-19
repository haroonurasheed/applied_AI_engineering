r"""Run the service with uvicorn (offline by default).

From the ``08_fastapi_service`` directory::

    SERVICE_API_KEYS=dev-key-change-me python -m src.examples.serve
    curl -H 'X-API-Key: dev-key-change-me' -H 'Content-Type: application/json' \\
         -d '{"messages":[{"role":"user","content":"Hello"}]}' http://127.0.0.1:8000/v1/chat
    curl -N -H 'X-API-Key: dev-key-change-me' -H 'Content-Type: application/json' \\
         -d '{"messages":[{"role":"user","content":"Hello"}]}' http://127.0.0.1:8000/v1/chat/stream

Live providers: ``SERVICE_PROVIDER=openai`` (or ``anthropic``) plus the Module 02 variables. The
server binds to ``127.0.0.1`` by default: expose it only behind a TLS-terminating proxy.
"""

import argparse
import sys
from collections.abc import Sequence

import uvicorn
from llm_apis.base_client import ConfigurationError
from llm_apis.examples._common import fail
from rag_pipeline.documents import DocumentLoadError

from ..app import create_app


def main(argv: Sequence[str] | None = None) -> int:
    """Create the app and serve it; exits with status 2 and a message on bad configuration."""
    parser = argparse.ArgumentParser(description="Run the AI service.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        app = create_app()
    except (ConfigurationError, DocumentLoadError) as exc:
        fail(str(exc))
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
