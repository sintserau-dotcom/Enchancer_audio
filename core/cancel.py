"""Cooperative cancellation for long-running audio work.

Stem separation with Demucs takes 5-15 minutes on CPU and there was no way to
stop it: the "Стоп" button only stopped playback, and closing the window during
separation left the thread running against a destroyed Tk. A user who picks the
wrong file had to wait or kill the process.

The tokens here are deliberately simple: they are checked at safe points (between
inference chunks, between stems, before saving) and never interrupt a DSP call
half-way, which would produce a truncated or corrupt output file.
"""

from __future__ import annotations

import threading

__all__ = ["Cancelled", "CancelToken"]


class Cancelled(RuntimeError):
    """Raised at a checkpoint after the user asked to stop."""


class CancelToken:
    """Thread-safe stop flag shared between the GUI and a worker thread."""

    def __init__(self):
        self._event = threading.Event()
        self._reason = ""

    def cancel(self, reason="Отменено пользователем"):
        self._reason = reason
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason or "Отменено пользователем"

    def reset(self):
        """Return to the non-cancelled state so a token can be reused."""
        self._reason = ""
        self._event.clear()

    def raise_if_cancelled(self):
        """Abort the current work if the user asked to stop."""
        if self._event.is_set():
            raise Cancelled(self.reason)

    def wait(self, timeout=None) -> bool:
        """Mirror ``threading.Event.wait``; returns True when cancelled.

        Useful to interrupt a sleep between retries without a busy loop.
        """
        return self._event.wait(timeout)
