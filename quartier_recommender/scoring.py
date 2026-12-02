"""Score explicable d'un quartier.

Règles :
* Chaque critère produit un score partiel entre 0 et 1 À PARTIR D'UNE DONNÉE
  DOCUMENTÉE. Sans donnée, le critère est exclu (jamais estimé).
* Les poids des critères disponibles sont renormalisés pour sommer à 1.
* Le résultat indique la couverture (part du poids nominal réellement utilisée).
* Aucun critère de "sécurité" : aucune donnée vérifiée n'existe à ce jour.
Les seuils de référence (ex. 10 km) sont des paramètres de normalisation
configurables, pas des données sur les quartiers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Mapping

from .models import Quartier

CRITERES = ("proximite", "temps_trajet", "cout", "transport", "services")

DEFAULT_WEIGHTS: Mapping[str, float] = {
    "proximite": 0.30,
    "temps_trajet": 0.25,
    "cout": 0.25,
    "transport": 0.10,
    "services": 0.10,
}


@dataclass(frozen=True)
class ScoringConfig:
    """Poids et seuils de normalisation (modifiables sans toucher au code)."""

    poids: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    distance_max_km: float = 10.0  # au-delà : score de proximité = 0
    temps_max_min: float = 60.0    # au-delà : score de temps = 0
    transports_ref: int = 3        # nb de moyens documentés donnant le score max
    services_ref: int = 5          # nb de services documentés donnant le score max

    def __post_init__(self) -> None:
        inconnus = set(self.poids) - set(CRITERES)
        if inconnus:
            raise ValueError(f"critères inconnus : {', '.join(sorted(inconnus))}")
        for critere, w in self.poids.items():
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
                raise ValueError(f"poids invalide pour {critere!r} : {w!r}")
        if sum(self.poids.values()) <= 0:
            raise ValueError("la somme des poids doit être > 0")
        for nom in ("distance_max_km", "temps_max_min", "transports_ref", "services_ref"):
            if getattr(self, nom) <= 0:
                raise ValueError(f"{nom} doit être > 0")

    def avec_poids(self, surcharges: Mapping[str, float]) -> "ScoringConfig":
        """Nouvelle configuration avec certains poids remplacés (préférences de l'étudiant)."""
        return replace(self, poids={**self.poids, **surcharges})


@dataclass(frozen=True)
class CriterionDetail:
    critere: str
    poids_nominal: float
    poids_effectif: float   # après renormalisation (somme = 1)
    score_partiel: float    # 0..1
    contribution: float     # poids_effectif * score_partiel
    explication: str

    def to_dict(self) -> dict:
        return {
            "critere": self.critere,
            "poids_nominal": round(self.poids_nominal, 4),
            "poids_effectif": round(self.poids_effectif, 4),
            "score_partiel": round(self.score_partiel, 4),
            "contribution": round(self.contribution, 4),
            "explication": self.explication,
        }


@dataclass(frozen=True)
class ScoreResult:
    score: float | None                              # None si aucun critère calculable
    criteres: tuple[CriterionDetail, ...] = ()
    criteres_manquants: tuple[tuple[str, str], ...] = ()  # (critère, raison)
    couverture: float = 0.0                           # 0..1


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def _fmt_xaf(n: int) -> str:
    return f"{n:,}".replace(",", " ") + " XAF"


def _proximite(q: Quartier, cfg: ScoringConfig, budget):
    if q.distance_km is None:
        return None, "distance non documentée"
    s = _clip(1 - q.distance_km / cfg.distance_max_km)
    return s, f"{q.distance_km:g} km du campus (0 km = 1, {cfg.distance_max_km:g} km et plus = 0)"


def _temps(q: Quartier, cfg: ScoringConfig, budget):
    if q.temps_trajet_min is None:
        return None, "temps de trajet non documenté"
    s = _clip(1 - q.temps_trajet_min / cfg.temps_max_min)
    return s, f"{q.temps_trajet_min:g} min de trajet (0 min = 1, {cfg.temps_max_min:g} min et plus = 0)"


def _cout(q: Quartier, cfg: ScoringConfig, budget):
    if budget is None:
        return None, "budget non fourni"
    if q.loyer_min_xaf is None or q.loyer_max_xaf is None:
        return None, "loyer non documenté (ou fourchette incomplète)"
    lo, hi = q.loyer_min_xaf, q.loyer_max_xaf
    fourchette = f"{_fmt_xaf(lo)} à {_fmt_xaf(hi)}"
    if hi <= budget:
        return 1.0, f"loyers documentés ({fourchette}) entièrement dans le budget de {_fmt_xaf(int(budget))}"
    if lo <= budget:
        s = (budget - lo) / (hi - lo)
        return s, f"loyers documentés ({fourchette}) : {s:.0%} de la fourchette tient dans le budget"
    return 0.0, f"loyers documentés ({fourchette}) au-dessus du budget"


def _transport(q: Quartier, cfg: ScoringConfig, budget):
    if not q.moyen_transport:
        return None, "moyens de transport non documentés"
    n = len(q.moyen_transport)
    s = _clip(n / cfg.transports_ref)
    return s, f"{n} moyen(s) documenté(s) : {', '.join(q.moyen_transport)}"


def _services(q: Quartier, cfg: ScoringConfig, budget):
    if not q.services:
        return None, "services non documentés"
    n = len(q.services)
    s = _clip(n / cfg.services_ref)
    return s, f"{n} service(s) documenté(s) : {', '.join(q.services)}"


_FONCTIONS = {
    "proximite": _proximite,
    "temps_trajet": _temps,
    "cout": _cout,
    "transport": _transport,
    "services": _services,
}


def compute_score(
    q: Quartier, budget_max_xaf: float | None = None, config: ScoringConfig | None = None
) -> ScoreResult:
    """Calcule le score (0..1) d'un quartier à partir de ses seules données documentées."""
    cfg = config or ScoringConfig()
    actifs = {c: float(cfg.poids.get(c, 0.0)) for c in CRITERES if cfg.poids.get(c, 0.0) > 0}
    poids_total = sum(actifs.values())

    calcules: list[tuple[str, float, float, str]] = []  # critère, poids, score, texte
    manquants: list[tuple[str, str]] = []
    for critere, poids in actifs.items():
        score, texte = _FONCTIONS[critere](q, cfg, budget_max_xaf)
        if score is None:
            manquants.append((critere, texte))
        else:
            calcules.append((critere, poids, score, texte))

    if not calcules:
        return ScoreResult(None, (), tuple(manquants), 0.0)

    poids_dispo = sum(p for _, p, _, _ in calcules)
    details = tuple(
        CriterionDetail(c, p, p / poids_dispo, s, (p / poids_dispo) * s, t)
        for c, p, s, t in calcules
    )
    return ScoreResult(
        score=sum(d.contribution for d in details),
        criteres=details,
        criteres_manquants=tuple(manquants),
        couverture=poids_dispo / poids_total,
    )
