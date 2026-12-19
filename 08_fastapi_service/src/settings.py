"""Service configuration: everything comes from the environment, nothing is hardcoded.

Provider credentials and model names stay in Module 02's ``Settings`` (``OPENAI_API_KEY``,
``OPENAI_MODEL``, ...). This module adds only the service's own knobs:

=========================== ============ ================================================
Variable                    Default      Meaning
=========================== ============ ================================================
``SERVICE_PROVIDER``        ``offline``  ``offline`` | ``openai`` | ``anthropic``
``SERVICE_EMBEDDER``        ``hashing``  ``hashing`` | ``openai`` (needs OPENAI_EMBEDDING_MODEL)
``SERVICE_API_KEYS``        (unset)      comma-separated accepted API keys (secret)
``SERVICE_AUTH_DISABLED``   ``false``    explicit opt-out of authentication (local use only)
``SERVICE_DOCS_ENABLED``    ``false``    expose ``/docs`` and ``/openapi.json``
``SERVICE_MAX_REQUEST_BYTES`` 65536      request body size limit
``SERVICE_CONTEXT_WINDOW``  ``8000``     token window assumed when budgeting prompts
``SERVICE_MAX_OUTPUT_TOKENS`` ``512``    cap on generated tokens per request
``SERVICE_RAG_DIR``         module 06    directory of ``.md``/``.txt`` documents to index
=========================== ============ ================================================

The service **refuses to start without API keys** unless authentication is explicitly disabled:
failing closed is safer than silently serving an open endpoint.
"""

import hashlib
from pathlib import Path
from typing import Literal

from llm_apis.base_client import ConfigurationError
from llm_apis.config import ENV_FILE
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_RAG_DIR = Path(__file__).resolve().parents[2] / "06_rag" / "data" / "docs"


class ServiceSettings(BaseSettings):
    """Service settings (see the module docstring for the variables)."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore",
        frozen=True,
    )  # fmt: skip

    service_provider: Literal["offline", "openai", "anthropic"] = "offline"
    service_embedder: Literal["hashing", "openai"] = "hashing"
    service_api_keys: SecretStr | None = None
    service_auth_disabled: bool = False
    service_docs_enabled: bool = False
    service_max_request_bytes: int = Field(default=65_536, ge=1_024, le=10_000_000)
    service_context_window: int = Field(default=8_000, ge=256)
    service_max_output_tokens: int = Field(default=512, ge=1, le=100_000)
    service_rag_dir: Path = DEFAULT_RAG_DIR

    def api_key_digests(self) -> frozenset[str]:
        """SHA-256 digests of the configured keys (the plain keys are not kept around).

        Raises:
            ConfigurationError: If no key is configured and authentication is not disabled.
        """
        raw = self.service_api_keys.get_secret_value() if self.service_api_keys else ""
        keys = [k.strip() for k in raw.split(",") if k.strip()]
        if not keys and not self.service_auth_disabled:
            raise ConfigurationError(
                "SERVICE_API_KEYS is not set; set it, or SERVICE_AUTH_DISABLED=true for local use"
            )
        return frozenset(digest(k) for k in keys)


def digest(key: str) -> str:
    """SHA-256 hex digest of an API key (fixed length, so comparisons are constant-time)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()
