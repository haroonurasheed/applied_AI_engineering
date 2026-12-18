"""Classes and OOP: provider abstractions, conversations and agents.

What it does:
    Demonstrates classes and constructors (``__init__``), inheritance (``ABC`` plus
    ``super()``), encapsulation (conventions, ``@property``), dataclasses, composition,
    ``Protocol`` (structural typing) and dunder methods.

Why it matters in AI engineering:
    Code must swap providers (OpenAI, Anthropic, a fake for tests) without changing callers.
    An abstract ``LLMProvider`` plus small subclasses is exactly the adapter pattern used in
    module 02. Secrets belong behind encapsulation so they never leak into logs.

Practical example:
    ``LLMProvider`` (abstract), ``EchoProvider`` and ``ScriptedProvider`` (concrete),
    ``Conversation`` (state) and ``SimpleAgent`` (composition).

PHP comparison:
    * ``__init__`` ~ ``__construct``; ``self`` ~ ``$this`` (explicit first parameter).
    * No ``private``/``protected`` keywords: ``_name`` means "internal, please don't touch";
      ``__name`` triggers name-mangling (a deterrent, not real privacy).
    * ``@property`` ~ getter/setter methods with attribute-style access.
    * ``ABC`` + ``@abstractmethod`` ~ ``abstract class`` / ``abstract function``.
    * ``@dataclass(frozen=True)`` ~ PHP 8.1 ``readonly`` constructor-promoted properties.
    * ``Protocol`` ~ an interface that classes satisfy *implicitly*, with no ``implements``.
    * Multiple inheritance exists; prefer composition (as with PHP traits, use sparingly).
    * ``__repr__`` ~ ``__debugToString``/``var_dump`` output; ``__str__`` ~ ``__toString``.

Interview explanation:
    "I code against an abstract provider interface and inject the concrete one, so tests use
    a scripted fake and production uses a real client. Credentials are private to the
    provider and excluded from ``repr``."

Run:
    python 01_python_foundations/src/03_classes_and_oop.py
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol, Self

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})


@dataclass(frozen=True, slots=True)
class Message:
    """An immutable chat message.

    Attributes:
        role: One of ``system``, ``user``, ``assistant`` or ``tool``.
        content: The message text.
    """

    role: str
    content: str

    def __post_init__(self) -> None:
        """Validate the role after the generated ``__init__`` has run."""
        if self.role not in VALID_ROLES:
            raise ValueError(f"Invalid role: {self.role!r}")


class LLMProvider(ABC):
    """Abstract base class for any model provider.

    Subclasses implement :meth:`_generate`; callers use :meth:`complete`. This is the
    *template method* pattern: the base class owns validation and bookkeeping.
    """

    def __init__(self, name: str, api_key: str | None = None) -> None:
        """Create a provider.

        Args:
            name: Short provider name used in logs.
            api_key: Credential, stored privately and never shown in ``repr``.
        """
        self.name = name
        self._api_key = api_key  # single underscore: internal by convention
        self.__calls = 0  # double underscore: name-mangled to _LLMProvider__calls

    @property
    def call_count(self) -> int:
        """Number of completed calls (read-only: no setter is defined)."""
        return self.__calls

    @property
    def has_credentials(self) -> bool:
        """Whether an API key was supplied, without exposing it."""
        return bool(self._api_key)

    def __repr__(self) -> str:
        """Return a debug string that deliberately omits the API key."""
        state = "set" if self.has_credentials else "unset"
        return f"{type(self).__name__}(name={self.name!r}, api_key={state})"

    @abstractmethod
    def _generate(self, messages: Sequence[Message]) -> str:
        """Produce the reply text. Implemented by subclasses."""

    def complete(self, messages: Sequence[Message]) -> str:
        """Validate input, call the provider and count the call.

        Args:
            messages: The conversation so far.

        Returns:
            The model's reply text.

        Raises:
            ValueError: If ``messages`` is empty.
        """
        if not messages:
            raise ValueError("messages must not be empty")
        reply = self._generate(messages)
        self.__calls += 1
        return reply


class EchoProvider(LLMProvider):
    """Offline provider that repeats the last message (handy for demos)."""

    def __init__(self) -> None:
        """Create the provider; it needs no credentials."""
        super().__init__("echo")

    def _generate(self, messages: Sequence[Message]) -> str:
        return f"echo: {messages[-1].content}"


class ScriptedProvider(LLMProvider):
    """Test double that returns pre-written replies in order."""

    def __init__(self, replies: Iterable[str]) -> None:
        """Create the provider.

        Args:
            replies: Replies returned one per call.
        """
        super().__init__("scripted")
        self._replies = list(replies)

    def _generate(self, messages: Sequence[Message]) -> str:
        if self.call_count >= len(self._replies):
            raise RuntimeError("ScriptedProvider has no replies left")
        return self._replies[self.call_count]


class Conversation:
    """Ordered chat history with a defensive public view."""

    def __init__(self, system_prompt: str | None = None) -> None:
        """Create a history, optionally starting with a system prompt."""
        self._messages: list[Message] = []
        if system_prompt:
            self.add("system", system_prompt)

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[str, str]]) -> Self:
        """Alternative constructor from ``(role, content)`` tuples."""
        conversation = cls()
        for role, content in pairs:
            conversation.add(role, content)
        return conversation

    @staticmethod
    def is_valid_role(role: str) -> bool:
        """Return whether ``role`` is accepted (a static method needs no instance)."""
        return role in VALID_ROLES

    def add(self, role: str, content: str) -> None:
        """Append a message (raises ``ValueError`` for an invalid role)."""
        self._messages.append(Message(role, content))

    @property
    def messages(self) -> tuple[Message, ...]:
        """Snapshot of the history; callers cannot mutate the internal list."""
        return tuple(self._messages)

    @property
    def estimated_tokens(self) -> int:
        """Rough token estimate (about 4 characters per token)."""
        return sum(math.ceil(len(m.content) / 4) for m in self._messages)

    def __len__(self) -> int:
        """Return the number of messages, enabling ``len(conversation)``."""
        return len(self._messages)

    def __iter__(self) -> Iterator[Message]:
        """Iterate over messages, enabling ``for m in conversation``."""
        return iter(self._messages)


class SupportsComplete(Protocol):
    """Anything with a compatible ``complete`` method (no inheritance required)."""

    def complete(self, messages: Sequence[Message]) -> str:
        """Return a reply for ``messages``."""
        ...


class SimpleAgent:
    """Minimal chat agent built by *composition* (it has a provider, it is not one)."""

    def __init__(self, provider: SupportsComplete, system_prompt: str) -> None:
        """Create an agent.

        Args:
            provider: Any object satisfying :class:`SupportsComplete`.
            system_prompt: Instructions placed at the start of the history.
        """
        self._provider = provider
        self.conversation = Conversation(system_prompt)

    def ask(self, question: str) -> str:
        """Send ``question``, record the reply and return it."""
        self.conversation.add("user", question)
        reply = self._provider.complete(self.conversation.messages)
        self.conversation.add("assistant", reply)
        return reply


def main() -> None:
    """Run a short demo."""
    provider = EchoProvider()
    print(provider, provider.has_credentials)
    agent = SimpleAgent(provider, "You are a helpful assistant.")
    print(agent.ask("What is dependency injection?"))
    print(len(agent.conversation), "messages,", agent.conversation.estimated_tokens, "est. tokens")

    print([cls.__name__ for cls in ScriptedProvider.__mro__])  # method resolution order
    try:
        LLMProvider("x")  # type: ignore[abstract]
    except TypeError as exc:
        print("Caught:", exc)


if __name__ == "__main__":
    main()
