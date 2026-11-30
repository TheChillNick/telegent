"""Spoken commands and fixed Czech lines for the local voice backend."""

from __future__ import annotations

import re
import unicodedata

GREETING = "Ahoj, tady Claude. Co potřebuješ?"
WORKING = "Ještě na tom pracuji. Řekni stop, jestli mám přestat."
STOPPED = "Zastaveno."
NOTHING_TO_STOP = "Teď nic neběží."
APPROVED = "Dobře, pokračuji."
DENIED = "Dobře, nedělám to."
CONFIRM_UNCLEAR = "Nerozuměl jsem. Řekni ano, nebo ne."
NEW_SESSION = "Začínám nový rozhovor."
GOODBYE = "Dobře, měj se."
BRIDGE_DOWN = "Nemohu se spojit s Claudem na serveru. Zkus to prosím znovu."
ON_IT = "Jdu na to."

_YES = {"ano", "jo", "jasne", "jasny", "urcite", "potvrzuji", "povoluji", "yes", "yeah", "ok", "okej", "pokracuj", "muzes", "souhlasim", "proved"}
_NO = {"ne", "nee", "nikoli", "no", "nedelej", "zamitam", "zrus", "nechci", "stop", "nepokracuj"}
_STOP = {"stop", "stuj", "zastav", "prestan", "dost", "zrus to", "zastav to", "prestan s tim"}
_NEW = {"novy rozhovor", "nova konverzace", "zacni znovu", "nove vlakno", "new session", "new conversation"}
_BYE = {"zaves", "konec hovoru", "ukonci hovor", "nashledanou", "na shledanou", "nashle", "cau", "mej se", "hang up"}


def normalize(text: str) -> str:
    """Lowercase, strip diacritics and punctuation, collapse spaces."""
    plain = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", plain)).strip()


def _matches(text: str, phrases: set[str], *, max_words: int) -> bool:
    plain = normalize(text)
    words = plain.split()
    if not words or len(words) > max_words:
        return False
    return any(re.search(rf"(^| ){re.escape(p)}( |$)", plain) for p in phrases)


def parse_yes_no(text: str) -> bool | None:
    """True for yes, False for no, None when unclear. A no wins over a yes."""
    plain = normalize(text)
    words = set(plain.split())
    if len(plain.split()) > 8:
        return None
    if words & _NO or any(p in plain for p in _NO if " " in p):
        return False
    if words & _YES:
        return True
    return None


def is_stop(text: str) -> bool:
    return _matches(text, _STOP, max_words=4)


def is_new_session(text: str) -> bool:
    return _matches(text, _NEW, max_words=5)


def is_goodbye(text: str) -> bool:
    return _matches(text, _BYE, max_words=5)
