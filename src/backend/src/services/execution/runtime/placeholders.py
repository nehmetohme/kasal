"""The ``{name}`` placeholders in a crew's text, which a run's inputs fill in.

One definition, so what a run fills in is what everything else asks for. The
same names as CrewAI's and the run dialog's: a letter or ``_`` first, then
letters, digits, ``_`` and ``-``. Stdlib only: it ships in an exported app.
"""

import re

PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_-]*)\}")


def placeholder_names(*texts: object) -> list[str]:
    """The names used in ``texts``, each once, in the order they appear.

    Anything that is not a string has none.
    """
    names = (
        name
        for text in texts
        if isinstance(text, str)
        for name in PLACEHOLDER.findall(text)
    )
    return list(dict.fromkeys(names))
