"""Agent memory: a small, bounded, per-run scratchpad the model reaches only through tools.

What it is:
    :class:`AgentMemory` holds short notes (key → text) that the agent can write and read during one
    run, exposed to the model as two ordinary tools, ``memory_write`` and ``memory_read``.

Why it matters:
    The model's "memory" is just the message history, which is re-sent (and billed) every step and
    eventually trimmed. A scratchpad lets an agent keep a few durable facts (a customer id it
    resolved, a partial total) in a place that is explicit, bounded and inspectable.

Safety and limits:
    * Bounded: at most ``max_entries`` notes of ``max_value_chars`` each, so a looping model cannot
      grow it without limit or overflow the tool-result size limit.
    * Keys are restricted to ``[a-z][a-z0-9_]{0,31}``; values are plain text that is only ever
      returned to the model as tool output (data, never executed or interpolated into prompts).
    * Per run and in-process only: nothing is persisted. Persistent memory (and what may be stored
      about a user) is a separate design problem (module 07).

Production problems:
    * Prompt injection can try to write instructions into memory; treat memory contents like any
      other tool output (untrusted data) and never place them in the system prompt.
    * Not thread-safe by design of the *agent* (calls of one step run concurrently in the executor),
      so writes are guarded by a lock.

Interview explanation:
    "Memory is state the runtime owns, not something the model owns. I give the model two bounded
    tools over it, and the same object lets me inspect and test what the agent remembered."
"""

import threading
from typing import Any

from function_calling.tool_schema import Tool, ToolFailureError, ToolInput
from pydantic import Field

_KEY_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"

WRITE_TOOL = "memory_write"
READ_TOOL = "memory_read"


class MemoryWriteInput(ToolInput):
    """Arguments for ``memory_write``."""

    key: str = Field(pattern=_KEY_PATTERN, description="Short snake_case name for the note.")
    value: str = Field(min_length=1, description="The note to remember (short plain text).")


class MemoryReadInput(ToolInput):
    """Arguments for ``memory_read``."""

    key: str | None = Field(
        default=None,
        pattern=_KEY_PATTERN,
        description="Note to read. Omit to list every stored note.",
    )


class AgentMemory:
    """Bounded key → text scratchpad for one agent run."""

    def __init__(self, *, max_entries: int = 20, max_value_chars: int = 300) -> None:
        """Create an empty memory.

        Args:
            max_entries: Maximum number of distinct keys.
            max_value_chars: Maximum length of one note.

        Raises:
            ValueError: If a limit is not positive.
        """
        if max_entries < 1 or max_value_chars < 1:
            raise ValueError("max_entries and max_value_chars must be positive")
        self._max_entries = max_entries
        self._max_chars = max_value_chars
        self._items: dict[str, str] = {}
        self._lock = threading.Lock()

    def write(self, key: str, value: str) -> None:
        """Store ``value`` under ``key`` (overwriting an existing note).

        Raises:
            ToolFailureError: If the note is too long or the memory is full.
        """
        if len(value) > self._max_chars:
            raise ToolFailureError(f"Note too long: at most {self._max_chars} characters.")
        with self._lock:
            if key not in self._items and len(self._items) >= self._max_entries:
                raise ToolFailureError(
                    f"Memory is full ({self._max_entries} notes). Overwrite an existing key."
                )
            self._items[key] = value

    def read(self, key: str) -> str:
        """Return the note stored under ``key``.

        Raises:
            ToolFailureError: If no such note exists.
        """
        with self._lock:
            if key not in self._items:
                raise ToolFailureError("No note stored under that key.")
            return self._items[key]

    def snapshot(self) -> dict[str, str]:
        """Return a copy of every note."""
        with self._lock:
            return dict(self._items)

    def tools(self) -> tuple[Tool[Any], Tool[Any]]:
        """Return the ``memory_write`` and ``memory_read`` tools bound to this memory."""

        def write(args: MemoryWriteInput) -> dict[str, object]:
            self.write(args.key, args.value)
            return {"stored": args.key}

        def read(args: MemoryReadInput) -> dict[str, object]:
            if args.key is None:
                return {"notes": self.snapshot()}
            return {args.key: self.read(args.key)}

        return (
            Tool(
                WRITE_TOOL,
                "Save a short note (key and text) to your scratchpad for later steps. "
                "Use for facts you will need again, not for the final answer.",
                MemoryWriteInput,
                write,
            ),
            Tool(
                READ_TOOL,
                "Read a note from your scratchpad by key, or list all notes if no key is given.",
                MemoryReadInput,
                read,
            ),
        )
