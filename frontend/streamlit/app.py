"""Main Streamlit application using modular panel registry."""

from __future__ import annotations
import streamlit as st
from pathlib import Path
import sys
import importlib
import pkgutil

# Ensure the panels package is on path
BASE_DIR = Path(__file__).parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from panels import get_panels  # type: ignore  # noqa: E402


def _import_all_panels() -> None:
    """Dynamically import all panel modules so their decorators execute."""
    package = importlib.import_module("panels")
    for _, mod_name, ispkg in pkgutil.iter_modules(package.__path__):  # type: ignore
        if mod_name.startswith("_"):
            continue
        importlib.import_module(f"panels.{mod_name}")


_import_all_panels()

st.set_page_config(page_title="Modular ML Platform", layout="wide")

# Removed main header to save space

# Get panels and create navigation
panels = get_panels()
if not panels:
    st.error("No panels registered. Add modules under panels/ with @register_panel.")
else:
    # Framework-first ordering
    preferred_order = [
        "Data Explorer",
        "Model Inference", 
        "Database Analytics",
    ]
    ordered = [p for p in preferred_order if p in panels] + [
        name for name in panels.keys() if name not in preferred_order
    ]

    # Simple sidebar navigation
    st.sidebar.header("Modular ML Platform")
    selected_panel = st.sidebar.radio("Select panel:", ordered)
    
    # Execute the selected panel
    panels[selected_panel]()

st.sidebar.caption(
    "Add panels by creating files in panels/ with @register_panel('Panel Name')"
)
