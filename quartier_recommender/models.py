"""Modèles de données du module de recommandation de quartiers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

# --- Statuts de vérification -------------------------------------------------
STATUT_VALIDE = "valide"          # donnée vérifiée, source + date présentes
STATUT_A_VERIFIER = "a_verifier"  # candidat (ex. issu d'un document cartographique)
STATUT_REJETE = "rejete"          # écarté après vérification
STATUTS = (STATUT_VALIDE, STATUT_A_VERIFIER, STATUT_REJETE)

# --- Colonnes attendues dans data/quartiers.csv ------------------------------
COLONNES_CSV = (
    "quartier_id", "campus_id", "quartier", "ville",
    "distance_km", "temps_trajet_min", "moyen_transport",
    "loyer_min_xaf", "loyer_max_xaf", "services",
    "statut_verification", "source", "date_verification", "notes",
)

NIVEAU_ERREUR = "erreur"
NIVEAU_AVERTISSEMENT = "avertissement"


@dataclass(frozen=True, slots=True)
class Issue:
    """Problème détecté sur une donnée (chargement ou validation)."""

    niveau: str  # NIVEAU_ERREUR ou NIVEAU_AVERTISSEMENT
    champ: str
    message: str
    ligne: int | None = None  # numéro de ligne du CSV (en-tête = 1)

    def __str__(self) -> str:
        prefixe = f"ligne {self.ligne} : " if self.ligne else ""
        return f"{prefixe}[{self.champ}] {self.message}"


@dataclass(frozen=True, slots=True)
class Quartier:
    """Un quartier associé à un campus. Les champs inconnus valent None / ()."""

    quartier_id: str
    campus_id: str
    quartier: str
    ville: str
    statut_verification: str
    source: str
    distance_km: float | None = None
    temps_trajet_min: float | None = None
    moyen_transport: tuple[str, ...] = ()
    loyer_min_xaf: int | None = None
    loyer_max_xaf: int | None = None
    services: tuple[str, ...] = ()
    date_verification: date | None = None
    notes: str = ""
    ligne: int | None = None  # ligne d'origine dans le CSV (diagnostic)
