from types import SimpleNamespace

from pynput.keyboard import Key

from wispr_lab import insert


class FakeKeyboard:
    def __init__(self, log):
        self.log = log

    def pressed(self, key):
        log = self.log

        class Ctx:
            def __enter__(self):
                log.append(("press", key))

            def __exit__(self, *a):
                log.append(("release", key))

        return Ctx()

    def tap(self, key):
        self.log.append(("tap", key))


def test_clipboard_saved_then_restored_around_paste(monkeypatch):
    log = []

    def run(cmd, **kw):
        if cmd == ["pbpaste"]:
            log.append("pbpaste")
            return SimpleNamespace(stdout=b"old clipboard")
        log.append(("pbcopy", kw["input"]))
        return SimpleNamespace(stdout=b"")

    monkeypatch.setattr(insert.subprocess, "run", run)
    monkeypatch.setattr(insert.time, "sleep", lambda s: log.append(("sleep", s)))
    monkeypatch.setattr(insert, "_get_keyboard", lambda: FakeKeyboard(log))

    insert.insert("hello")

    assert log == [
        "pbpaste",
        ("pbcopy", b"hello"),
        ("sleep", insert.SETTLE_S),
        ("press", Key.cmd), ("tap", "v"), ("release", Key.cmd),
        ("sleep", 0.15),
        ("pbcopy", b"old clipboard"),
    ]
