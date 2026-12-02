"""Règles de qualité des données.

Un quartier n'est recommandable que s'il est `valide` ET sans erreur ici.
"""
from __future__ import annotations

from datetime import date
from typing import Iterable

from .models import (
    NIVEAU_AVERTISSEMENT, NIVEAU_ERREUR, STATUT_VALIDE, Issue, Quartier,
)

AGE_MAX_JOURS_DEFAUT = 365


def validate_quartier(
    q: Quartier,
    *,
    today: date | None = None,
    max_age_days: int | None = AGE_MAX_JOURS_DEFAUT,
) -> list[Issue]:
    """Retourne la liste des problèmes d'un quartier (vide = rien à signaler).

    `max_age_days=None` désactive le contrôle de péremption.
    """
    today = today or date.today()
    issues: list[Issue] = []

    def err(champ: str, msg: str) -> None:
        issues.append(Issue(NIVEAU_ERREUR, champ, msg, q.ligne))

    def warn(champ: str, msg: str) -> None:
        issues.append(Issue(NIVEAU_AVERTISSEMENT, champ, msg, q.ligne))

    if not q.source.strip():
        err("source", "source obligatoire")

    # Valeurs numériques cohérentes
    if q.distance_km is not None and q.distance_km < 0:
        err("distance_km", "distance négative")
    if q.temps_trajet_min is not None and q.temps_trajet_min < 0:
        err("temps_trajet_min", "temps de trajet négatif")
    for champ, val in (("loyer_min_xaf", q.loyer_min_xaf), ("loyer_max_xaf", q.loyer_max_xaf)):
        if val is not None and val < 0:
            err(champ, "loyer négatif")
    if (
        q.loyer_min_xaf is not None and q.loyer_max_xaf is not None
        and q.loyer_min_xaf > q.loyer_max_xaf
    ):
        err("loyer_min_xaf", "loyer minimum supérieur au loyer maximum")
    if (q.loyer_min_xaf is None) != (q.loyer_max_xaf is None):
        warn("loyer_max_xaf", "fourchette de loyer incomplète : loyers ignorés")

    # Date de vérification
    if q.date_verification is not None and q.date_verification > today:
        err("date_verification", "date de vérification dans le futur")

    if q.statut_verification == STATUT_VALIDE:
        if q.date_verification is None:
            err("date_verification", "date de vérification obligatoire pour un quartier valide")
        elif (
            max_age_days is not None and q.date_verification <= today
            and (today - q.date_verification).days > max_age_days
        ):
            err(
                "date_verification",
                f"donnée périmée (vérifiée le {q.date_verification.isoformat()}, "
                f"plus de {max_age_days} jours) : à re-vérifier",
            )
        if not (
            q.distance_km is not None or q.temps_trajet_min is not None
            or q.moyen_transport or q.loyer_min_xaf is not None or q.services
        ):
            warn("donnees", "aucune donnée comparative renseignée : pas de score possible")
    return issues


def has_errors(issues: Iterable[Issue]) -> bool:
    return any(i.niveau == NIVEAU_ERREUR for i in issues)


def is_fiable(
    q: Quartier, *, today: date | None = None, max_age_days: int | None = AGE_MAX_JOURS_DEFAUT
) -> bool:
    """Vrai si le quartier peut être présenté comme recommandation fiable."""
    return q.statut_verification == STATUT_VALIDE and not has_errors(
        validate_quartier(q, today=today, max_age_days=max_age_days)
    )


def validate_dataset(quartiers: Iterable[Quartier]) -> list[Issue]:
    """Contrôles transverses : identifiants dupliqués."""
    vus: dict[str, Quartier] = {}
    issues: list[Issue] = []
    for q in quartiers:
        if q.quartier_id in vus:
            issues.append(
                Issue(NIVEAU_ERREUR, "quartier_id", f"identifiant dupliqué : {q.quartier_id!r}", q.ligne)
            )
        else:
            vus[q.quartier_id] = q
    return issues
