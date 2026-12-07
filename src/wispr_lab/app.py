"""Glue: hold the key, speak, release, and the cleaned text lands in the focused app."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor

from wispr_lab.asr import Transcriber
from wispr_lab.audio import Microphone
from wispr_lab.cleanup import SYSTEM, Cleaner, make_cleaner
from wispr_lab.context import build_system
from wispr_lab.hotkey import DEFAULT_KEY, PushToTalk, parse_key
from wispr_lab.insert import insert
from wispr_lab.log import configure_logging
from wispr_lab.pipeline import PushToTalkSession
from wispr_lab.vad import Segmenter

log = logging.getLogger(__name__)


class DictationApp:
    """Owns the stages and wires the hotkey to them."""

    def __init__(self, session: PushToTalkSession, cleaner: Cleaner, key_name: str) -> None:
        self._session, self._cleaner = session, cleaner
        self._recording = False
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="finish")
        self._mic = Microphone(self._on_block)
        self._hotkey = PushToTalk(self._pressed, self._released, parse_key(key_name))

    def _on_block(self, block) -> None:
        if self._recording:
            self._session.feed(block)

    def _pressed(self) -> None:
        self._session.start()
        self._recording = True

    def _released(self) -> None:
        self._recording = False
        # Do the slow work off the listener thread so key events keep flowing.
        self._pool.submit(self._finish)

    def _finish(self) -> None:
        try:
            result = self._session.stop()
            if not result.text:
                log.info("no speech detected")
                return
            cleaned = self._cleaner.clean(result.text)
            log.info("cleanup %s ms (fallback=%s)", cleaned.total_ms, cleaned.fell_back)
            insert(cleaned.text)
        except Exception:
            log.exception("dictation failed")

    def run(self) -> None:
        """Open the microphone, listen for the key, block until interrupted."""
        self._mic.start()
        self._hotkey.start()
        try:
            self._hotkey.join()
        except KeyboardInterrupt:
            log.info("stopping")
        finally:
            self._hotkey.stop()
            self._mic.stop()


def main() -> None:
    """Entry point. Settings come from WISPR_KEY, WISPR_MODEL, WISPR_BACKEND, WISPR_LOG_LEVEL."""
    configure_logging()
    asr = Transcriber(os.environ.get("WISPR_MODEL", "base"))
    asr.warm_up()
    session = PushToTalkSession(asr, Segmenter())
    cleaner = make_cleaner(system=build_system(SYSTEM))
    DictationApp(session, cleaner, os.environ.get("WISPR_KEY", DEFAULT_KEY)).run()
