"""Panel registry utilities for modular Streamlit app."""

from __future__ import annotations
from typing import Callable, Dict

PanelFunc = Callable[[], None]

_registry: Dict[str, PanelFunc] = {}


def register_panel(name: str):
    """Decorator to register a panel rendering function.

    Usage:
        @register_panel("Data Explorer")
        def panel_data():
            ...
    """

    def inner(func: PanelFunc) -> PanelFunc:
        _registry[name] = func
        return func

    return inner


def get_panels() -> Dict[str, PanelFunc]:
    return dict(_registry)
