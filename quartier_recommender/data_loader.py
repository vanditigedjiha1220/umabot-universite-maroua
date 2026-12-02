"""Chargement du fichier CSV des quartiers.

Principe : une ligne invalide est IGNORÉE et signalée (jamais "corrigée" par une
estimation). En mode strict, la première erreur lève une exception.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .models import COLONNES_CSV, NIVEAU_ERREUR, STATUTS, Issue, Quartier


class DataFileError(Exception):
    """Fichier de données absent, illisible ou mal structuré."""


_ENTIER_RE = re.compile(r"^\d+(\.0+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _texte(valeur: str | None) -> str:
    return (valeur or "").strip()


def parse_nombre(valeur: str | None, champ: str) -> float | None:
    """Nombre décimal (virgule ou point). Vide -> None. Invalide -> ValueError."""
    txt = _texte(valeur).replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    if not txt:
        return None
    try:
        nombre = float(txt.replace(",", "."))
    except ValueError:
        raise ValueError(f"{champ} : valeur numérique invalide ({valeur!r})") from None
    if not math.isfinite(nombre):
        raise ValueError(f"{champ} : valeur non finie ({valeur!r})")
    return nombre


def parse_entier_xaf(valeur: str | None, champ: str) -> int | None:
    """Montant entier en XAF (espaces de milliers tolérés).

    Les séparateurs ',' ou '.' sont refusés : "50,000" est ambigu et ne doit pas
    être interprété silencieusement.
    """
    txt = _texte(valeur).replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    if not txt:
        return None
    if not _ENTIER_RE.match(txt):
        raise ValueError(f"{champ} : montant entier attendu, reçu {valeur!r}")
    return int(float(txt))


def parse_date_iso(valeur: str | None, champ: str) -> date | None:
    """Date au format AAAA-MM-JJ. Vide -> None."""
    txt = _texte(valeur)
    if not txt:
        return None
    if not _DATE_RE.match(txt):
        raise ValueError(f"{champ} : format AAAA-MM-JJ attendu, reçu {valeur!r}")
    try:
        return date.fromisoformat(txt)
    except ValueError:
        raise ValueError(f"{champ} : date inexistante ({valeur!r})") from None


def parse_liste(valeur: str | None) -> tuple[str, ...]:
    """Liste séparée par des points-virgules -> tuple (éléments vides ignorés)."""
    return tuple(p.strip() for p in _texte(valeur).split(";") if p.strip())


def parse_ligne(row: dict[str, str | None], ligne: int) -> Quartier:
    """Convertit une ligne CSV en Quartier. Lève ValueError si invalide."""
    for champ in ("quartier_id", "campus_id", "quartier", "ville", "source"):
        if not _texte(row.get(champ)):
            raise ValueError(f"{champ} : champ obligatoire vide")
    statut = _texte(row.get("statut_verification")).lower()
    if statut not in STATUTS:
        raise ValueError(
            f"statut_verification : valeur {statut!r} inconnue (attendu : {', '.join(STATUTS)})"
        )
    return Quartier(
        quartier_id=_texte(row["quartier_id"]),
        campus_id=_texte(row["campus_id"]),
        quartier=_texte(row["quartier"]),
        ville=_texte(row["ville"]),
        statut_verification=statut,
        source=_texte(row["source"]),
        distance_km=parse_nombre(row.get("distance_km"), "distance_km"),
        temps_trajet_min=parse_nombre(row.get("temps_trajet_min"), "temps_trajet_min"),
        moyen_transport=parse_liste(row.get("moyen_transport")),
        loyer_min_xaf=parse_entier_xaf(row.get("loyer_min_xaf"), "loyer_min_xaf"),
        loyer_max_xaf=parse_entier_xaf(row.get("loyer_max_xaf"), "loyer_max_xaf"),
        services=parse_liste(row.get("services")),
        date_verification=parse_date_iso(row.get("date_verification"), "date_verification"),
        notes=_texte(row.get("notes")),
        ligne=ligne,
    )


@dataclass
class LoadResult:
    """Résultat du chargement : quartiers valides + problèmes rencontrés."""

    quartiers: list[Quartier] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)


def load_quartiers(
    chemin: str | Path, *, strict: bool = False, encoding: str = "utf-8-sig"
) -> LoadResult:
    """Charge data/quartiers.csv.

    Un fichier ne contenant que l'en-tête est valide (liste vide).
    Lève DataFileError si le fichier est absent, illisible ou sans les bonnes colonnes.
    """
    chemin = Path(chemin)
    if not chemin.is_file():
        raise DataFileError(f"Fichier de données introuvable : {chemin}")

    resultat = LoadResult()
    ids_vus: set[str] = set()
    try:
        with chemin.open(newline="", encoding=encoding) as f:
            lecteur = csv.DictReader(f)
            entetes = [h.strip() for h in (lecteur.fieldnames or [])]
            manquantes = [c for c in COLONNES_CSV if c not in entetes]
            if manquantes:
                raise DataFileError(
                    f"Colonnes manquantes dans {chemin.name} : {', '.join(manquantes)}"
                )
            lecteur.fieldnames = entetes
            for numero, brut in enumerate(lecteur, start=2):
                row = {k: v for k, v in brut.items() if k in COLONNES_CSV}
                try:
                    q = parse_ligne(row, numero)
                    if q.quartier_id in ids_vus:
                        raise ValueError(f"quartier_id : doublon ({q.quartier_id!r})")
                except ValueError as exc:
                    if strict:
                        raise DataFileError(f"Ligne {numero} invalide : {exc}") from exc
                    resultat.issues.append(
                        Issue(NIVEAU_ERREUR, "ligne", f"ligne ignorée — {exc}", numero)
                    )
                    continue
                ids_vus.add(q.quartier_id)
                resultat.quartiers.append(q)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise DataFileError(f"Lecture impossible de {chemin} : {exc}") from exc
    return resultat
