"""Console-encoding helpers shared by the CLI and the tooling scripts.

Windows consoles are frequently GBK/cp936: printing an emoji such as ``✅``
raises ``UnicodeEncodeError`` and can crash a green self-check run. The helpers
here keep the native encoding (so Chinese still renders correctly in cmd.exe)
but replace unencodable characters instead of crashing, and tell callers whether
the terminal can handle decorative unicode.
"""

from __future__ import annotations

import sys


def ensure_console() -> bool:
    """Make stdout/stderr unencodable-safe. Returns True when UTF-8 is usable."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - very old streams / captured pipes
            pass
    encoding = (getattr(sys.stdout, "encoding", "") or "").lower()
    return "utf" in encoding or "65001" in encoding


def unicode_ok() -> bool:
    encoding = (getattr(sys.stdout, "encoding", "") or "").lower()
    return "utf" in encoding or "65001" in encoding


def mark(utf8_text: str, ascii_text: str) -> str:
    """Pick the decorative or the ASCII fallback depending on terminal support."""
    return utf8_text if unicode_ok() else ascii_text
