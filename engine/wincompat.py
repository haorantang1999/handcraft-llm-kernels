"""Windows platform compatibility shim.

On some Windows machines the WMI service (``winmgmt``) can become wedged for
tens of seconds. CPython's :mod:`platform` module performs a WMI query inside
``platform.win32_ver()`` (called by ``platform.uname()`` / ``platform.machine()``),
and *``import torch`` itself calls ``platform.machine()``* while loading its DLL
libraries. A wedged WMI therefore makes every judge subprocess hang at
``import torch`` — manifesting as spurious ``TIMEOUT`` verdicts.

This shim replaces the WMI-backed platform probes with values derived from
``sys.getwindowsversion()`` / environment variables (no WMI, no registry), and
is installed as soon as the ``engine`` package is imported. It is a no-op on
non-Windows platforms and preserves the standard values on healthy machines.
"""

from __future__ import annotations

import os
import sys

_INSTALLED = False


def _windows_version() -> tuple[str, str, str, str]:
    try:
        win = sys.getwindowsversion()
        major, minor, build = int(win.major), int(win.minor), int(win.build)
        # Windows 11 keeps major=10 but reports build >= 22000.
        release = "11" if (major == 10 and build >= 22000) else str(major)
        version = f"{major}.{minor}.{build}"
        return release, version, "", "Multiprocessor Free"
    except Exception:  # noqa: BLE001 - never let the shim break the import
        return "10", "", "", ""


def install() -> None:
    """Install the shim (idempotent, Windows only)."""
    global _INSTALLED
    if _INSTALLED or sys.platform != "win32":
        return
    try:
        import platform

        if getattr(platform, "_hclk_platform_shim", False):
            _INSTALLED = True
            return

        machine = os.environ.get("PROCESSOR_ARCHITECTURE", "AMD64") or "AMD64"
        processor = os.environ.get("PROCESSOR_IDENTIFIER", "") or "Intel64 Family"
        release, version, _csd, _ptype = _windows_version()

        def win32_ver(_release: str = "", _version: str = "", _csd: str = "", _ptype: str = ""):
            local_release, local_version, local_csd, local_ptype = _windows_version()
            return (
                _release or local_release,
                _version or local_version,
                _csd or local_csd,
                _ptype or local_ptype,
            )

        def uname():
            try:
                node = platform.node()
            except Exception:  # noqa: BLE001
                node = "localhost"
            return platform.uname_result("Windows", node, release, version, machine)

        def machine_fn() -> str:
            return machine

        def processor_fn() -> str:
            return processor

        platform._hclk_platform_shim = True
        platform.win32_ver = win32_ver  # type: ignore[assignment]
        platform.win32_edition = lambda: ""  # type: ignore[assignment]
        platform.win32_is_iot = lambda: False  # type: ignore[assignment]
        platform.uname = uname  # type: ignore[assignment]
        platform.machine = machine_fn  # type: ignore[assignment]
        platform.processor = processor_fn  # type: ignore[assignment]
        _INSTALLED = True
    except Exception:  # noqa: BLE001 - the shim must never break the runtime
        _INSTALLED = True
