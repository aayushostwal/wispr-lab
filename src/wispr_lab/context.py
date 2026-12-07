"""Personal context for the cleanup prompt: a word list and a writing style."""

DICTIONARY = ["Kubernetes", "PostgreSQL"]
STYLE = "Casual. No trailing period on one-line messages."


def build_system(base_rules: str) -> str:
    """Append the dictionary and style lines to the base cleanup rules."""
    return (base_rules
            + "\nPrefer these spellings: " + ", ".join(DICTIONARY)
            + "\nStyle: " + STYLE)
