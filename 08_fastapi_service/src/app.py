"""Application factory.

``create_app`` wires settings, services, middleware, error handlers and routes. Dependencies are
injected (``services=`` for tests), nothing is created at import time, and the same factory serves
production (``python -m src.examples.serve``) and the test suite.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from llm_apis.config import Settings
from rag_pipeline.config import RagSettings

from .errors import install_error_handlers
from .middleware import RequestContextMiddleware
from .routes import protected, public
from .services import Services, build_services
from .settings import ServiceSettings

logger = logging.getLogger(__name__)


def create_app(
    settings: ServiceSettings | None = None,
    *,
    services: Services | None = None,
    llm_settings: Settings | None = None,
    rag_settings: RagSettings | None = None,
) -> FastAPI:
    """Create the FastAPI application.

    Args:
        settings: Service settings (read from the environment if omitted).
        services: Pre-built services (tests); built from ``settings`` if omitted.
        llm_settings: Module 02 provider settings (read from the environment if omitted).
        rag_settings: Module 06 settings (embedding model name).

    Raises:
        llm_apis.base_client.ConfigurationError: If authentication is neither configured nor
            explicitly disabled, or a selected provider/embedding model is not configured.
    """
    settings = settings or ServiceSettings()
    digests = settings.api_key_digests()  # fail closed before building anything expensive
    if settings.service_auth_disabled:
        logger.warning("authentication is DISABLED (SERVICE_AUTH_DISABLED=true): local use only")
    built = services or build_services(
        settings, llm_settings=llm_settings, rag_settings=rag_settings
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        built.close()

    docs = settings.service_docs_enabled
    app = FastAPI(
        title="Applied AI Engineering service",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.state.services = built
    app.state.api_key_digests = digests
    app.state.auth_disabled = settings.service_auth_disabled
    install_error_handlers(app)
    app.add_middleware(RequestContextMiddleware, max_body_bytes=settings.service_max_request_bytes)
    app.include_router(public)
    app.include_router(protected)
    return app
