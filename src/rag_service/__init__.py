"""RAG evaluation service package: FastAPI, LangGraph HITL, MCP/function tools."""
from __future__ import annotations

import sys
from pathlib import Path

# Allow both `python -m rag_service...` (PYTHONPATH=src) and `--app-dir src` uvicorn.
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
# The project venv carries langgraph; the main minimind env carries torch/jieba.
_VENV_SP = Path(__file__).resolve().parents[2] / ".venv" / "Lib" / "site-packages"
if _VENV_SP.exists() and str(_VENV_SP) not in sys.path:
    sys.path.append(str(_VENV_SP))

# Python only processes .pth files for its own site-packages directory. When the
# main env reuses this venv on sys.path, mirror pywin32.pth so MCP's Windows
# stdio transport can import pywintypes and locate its DLLs.
_PYWIN32 = _VENV_SP / "win32"
if _PYWIN32.exists():
    for _pywin32_path in (_PYWIN32, _VENV_SP / "win32" / "lib", _VENV_SP / "Pythonwin"):
        if str(_pywin32_path) not in sys.path:
            sys.path.append(str(_pywin32_path))
    try:
        import pywin32_bootstrap  # noqa: F401
    except ImportError:
        pass

__all__ = []
