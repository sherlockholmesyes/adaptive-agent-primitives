"""Tiny dependency-injection container.

The container stores explicit providers. It never imports arbitrary modules or
evaluates strings, which keeps behavior predictable for generated code tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


class ResolutionError(RuntimeError):
    """Raised when a dependency cannot be resolved."""


@dataclass
class _Provider:
    factory: Callable[["Container"], Any]
    singleton: bool = False
    value: Any = None
    built: bool = False

    def resolve(self, container: "Container") -> Any:
        if self.singleton and self.built:
            return self.value
        value = self.factory(container)
        if self.singleton:
            self.value = value
            self.built = True
        return value


class Container:
    """A small named-provider registry."""

    def __init__(self) -> None:
        self._providers: dict[str, _Provider] = {}
        self._stack: list[str] = []

    def register_value(self, name: str, value: Any) -> None:
        self._providers[name] = _Provider(lambda _container: value, singleton=True, value=value, built=True)

    def register_factory(self, name: str, factory: Callable[["Container"], Any]) -> None:
        self._providers[name] = _Provider(factory, singleton=False)

    def register_singleton(self, name: str, factory: Callable[["Container"], Any]) -> None:
        self._providers[name] = _Provider(factory, singleton=True)

    def resolve(self, name: str) -> Any:
        if name not in self._providers:
            raise ResolutionError(f"no provider registered for {name!r}")
        if name in self._stack:
            cycle = " -> ".join([*self._stack, name])
            raise ResolutionError(f"dependency cycle: {cycle}")
        self._stack.append(name)
        try:
            return self._providers[name].resolve(self)
        finally:
            self._stack.pop()

    def has(self, name: str) -> bool:
        return name in self._providers

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._providers))

