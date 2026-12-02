"""Utilitaires texte partagés."""
from __future__ import annotations

import unicodedata


def normaliser_texte(valeur: str) -> str:
    """Normalise un texte pour comparaison : sans accents, minuscules, espaces simples.

    Exemple : "  Marché  Central " -> "marche central".
    """
    decompose = unicodedata.normalize("NFKD", str(valeur))
    sans_accents = "".join(c for c in decompose if not unicodedata.combining(c))
    return " ".join(sans_accents.casefold().split())
