"""Shared test helpers (imported as ``rel_helpers``)."""

FAKE_KEY = "sk-" + "a1B2" * 6  # built at runtime: shaped like a key, but fake
FAKE_BEARER = "Bearer " + "tok" * 8
FAKE_JWT = ".".join(["eyJ" + "a" * 12, "b" * 12, "c" * 12])
