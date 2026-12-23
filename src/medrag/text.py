"""Small text helpers shared by BM25 and the test embedder."""

from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"[a-z0-9]+")

# Short English + French stop-word lists. Removing them keeps BM25 focused on content words.
STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have how i if in
    into is it its may might more most no not of on or should such than that the their them then
    there these they this those to was we were what when where which who whom why will with would
    you your
    au aux avec ce ces cet cette dans de des du elle en est et il ils je la le les leur leurs lui
    mais me même mes moi mon ne nos notre nous on ou où par pas pour qu que quel quelle quels qui
    sa sans se ses son sont sur ta te tes toi ton tu un une vos votre vous y à été être
    """.split()
)


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    text = strip_accents(text.lower())
    return [t for t in _TOKEN.findall(text) if t not in STOPWORDS and len(t) > 1]
