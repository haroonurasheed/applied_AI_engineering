"""RAG configuration: the embedding model comes from the environment, never from code.

Module 02's ``Settings`` ignores unknown variables, so the one extra setting this module needs
(``OPENAI_EMBEDDING_MODEL``) lives in its own small settings class that reads the same ``.env``
file.
Look up current embedding model IDs in OpenAI's official documentation.
"""

from llm_apis.base_client import ConfigurationError
from llm_apis.config import ENV_FILE
from pydantic_settings import BaseSettings, SettingsConfigDict


class RagSettings(BaseSettings):
    """Settings specific to retrieval-augmented generation."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
    )

    openai_embedding_model: str | None = None

    def require_embedding_model(self) -> str:
        """Return the embedding model name.

        Raises:
            ConfigurationError: If ``OPENAI_EMBEDDING_MODEL`` is not set.
        """
        if not self.openai_embedding_model or not self.openai_embedding_model.strip():
            raise ConfigurationError(
                "OPENAI_EMBEDDING_MODEL is not set (see .env.example and OpenAI's embeddings docs)"
            )
        return self.openai_embedding_model
