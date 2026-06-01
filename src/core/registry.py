"""Simple name-to-factory registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


class Registry:
    """Register pluggable components by name."""

    def __init__(self) -> None:
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str, factory: Callable[..., T] | None = None):
        """Register a factory directly or as a decorator."""
        def decorator(fn: Callable[..., T]) -> Callable[..., T]:
            if name in self._items:
                raise KeyError(f"Registry item already exists: {name}")
            self._items[name] = fn
            return fn

        if factory is None:
            return decorator
        return decorator(factory)

    def create(self, name: str, **kwargs: Any) -> Any:
        """Instantiate a registered factory."""
        if name not in self._items:
            known = ", ".join(sorted(self._items)) or "<empty>"
            raise KeyError(f"Unknown registry item {name!r}. Known: {known}")
        return self._items[name](**kwargs)

    def names(self) -> list[str]:
        """Return registered names."""
        return sorted(self._items)


ADAPTERS = Registry()

