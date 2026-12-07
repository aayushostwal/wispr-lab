from wispr_lab.cleanup import SYSTEM
from wispr_lab.context import DICTIONARY, STYLE, build_system


def test_build_system_appends_dictionary_and_style():
    out = build_system("RULES")
    assert out.startswith("RULES")
    assert "Prefer these spellings: " + ", ".join(DICTIONARY) in out
    assert out.endswith("Style: " + STYLE)


def test_base_rules_are_kept_verbatim():
    assert build_system(SYSTEM).startswith(SYSTEM)
    assert "<transcript>" in SYSTEM
