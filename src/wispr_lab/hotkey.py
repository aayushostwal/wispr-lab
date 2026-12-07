"""Push-to-talk hotkey on top of pynput. Default key: right Option."""

import logging
from collections.abc import Callable

from pynput import keyboard

log = logging.getLogger(__name__)

DEFAULT_KEY = "alt_r"

PERMISSIONS_MESSAGE = (
    "Keyboard events are not trusted. Grant your terminal Input Monitoring and "
    "Accessibility in System Settings > Privacy & Security, then restart the terminal."
)


def parse_key(name: str) -> keyboard.Key:
    """Turn a name such as 'alt_r' or 'f8' into a pynput Key."""
    try:
        return getattr(keyboard.Key, name)
    except AttributeError:
        raise ValueError(f"unknown key '{name}'; use a pynput Key name like alt_r or f8") from None


def check_permissions() -> bool:
    """Log a clear message when macOS has not granted keyboard access."""
    trusted = bool(keyboard.Listener.IS_TRUSTED)
    if trusted:
        log.info("keyboard access is trusted")
    else:
        log.error(PERMISSIONS_MESSAGE)
    return trusted


class PushToTalk:
    """Calls on_press once when the key goes down and on_release when it comes up."""

    def __init__(self, on_press: Callable[[], None], on_release: Callable[[], None],
                 key: keyboard.Key | None = None) -> None:
        self.key = key or parse_key(DEFAULT_KEY)
        self._on_press, self._on_release = on_press, on_release
        self._held = False
        self._listener: keyboard.Listener | None = None

    def _press(self, key) -> None:
        if key == self.key and not self._held:  # key repeat sends many presses
            self._held = True
            self._on_press()

    def _release(self, key) -> None:
        if key == self.key and self._held:
            self._held = False
            self._on_release()

    def start(self) -> None:
        """Start listening in a background thread."""
        check_permissions()
        self._listener = keyboard.Listener(on_press=self._press, on_release=self._release)
        self._listener.start()
        log.info("hold %s to dictate", self.key)

    def join(self) -> None:
        """Block until the listener stops."""
        if self._listener is not None:
            self._listener.join()

    def stop(self) -> None:
        """Stop listening."""
        if self._listener is not None:
            self._listener.stop()
