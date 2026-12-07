"""Insert text into the focused app by pasting it, then put the old clipboard back."""

import logging
import subprocess
import time

from pynput.keyboard import Controller, Key

log = logging.getLogger(__name__)

SETTLE_S = 0.05   # let the pasteboard settle before pasting
PASTE_S = 0.15    # let the target app read the pasteboard before we restore it

_keyboard: Controller | None = None


def _get_keyboard() -> Controller:
    global _keyboard
    if _keyboard is None:
        _keyboard = Controller()
    return _keyboard


def insert(text: str) -> None:
    """Paste `text` with Cmd+V. Only text clipboards are restored: an image or file
    on the clipboard is replaced by whatever pbpaste returned (usually nothing)."""
    old = subprocess.run(["pbpaste"], capture_output=True).stdout
    subprocess.run(["pbcopy"], input=text.encode())
    time.sleep(SETTLE_S)
    kb = _get_keyboard()
    with kb.pressed(Key.cmd):
        kb.tap("v")
    time.sleep(PASTE_S)
    subprocess.run(["pbcopy"], input=old)
    log.debug("inserted %d characters", len(text))
