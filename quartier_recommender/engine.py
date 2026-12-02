"""Moteur de recommandation de quartiers.

Entrée : identifiant de campus (ou code d'établissement) + critères optionnels.
Sortie : `RecommendationResult` structuré (`.to_dict()` JSON-compatible) que
l'interface UMaBot existante affiche. Le moteur ne produit aucun texte
d'interface imposé et ne gère aucune UI.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping

from .campus_adapter import CampusInfo, CampusProvider
from .data_loader import load_quartiers
from .models import (
    NIVEAU_AVERTISSEMENT, NIVEAU_ERREUR, STATUT_A_VERIFIER, STATUT_VALIDE, Issue, Quartier,
)
from .scoring import ScoringConfig, compute_score
from .utils import normaliser_texte
from .validator import AGE_MAX_JOURS_DEFAUT, validate_dataset, validate_quartier

logger = logging.getLogger(__name__)

# Statuts du résultat
OK = "ok"
AUCUNE_DONNEE_VALIDEE = "aucune_donnee_validee"
AUCUN_RESULTAT_FILTRES = "aucun_resultat_apres_filtres"
CAMPUS_INCONNU = "campus_inconnu"
CAMPUS_NON_OPERATIONNEL = "campus_non_operationnel"
ETABLISSEMENT_INCONNU = "etablissement_inconnu"
PARAMETRES_INVALIDES = "parametres_invalides"
ERREUR_REFERENTIEL = "erreur_referentiel_campus"


@dataclass
class Recommandation:
    rang: int
    quartier_id: str
    quartier: str
    ville: str
    campus_id: str
    distance_km: float | None
    temps_trajet_min: float | None
    moyen_transport: list[str]
    loyer_min_xaf: int | None
    loyer_max_xaf: int | None
    services: list[str]
    score: float | None
    score_pct: int | None
    couverture_criteres: float
    explications: list[str]
    criteres: list[dict]
    donnees_manquantes: list[str]
    avertissements: list[str]
    source: str
    date_verification: str | None
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class RecommendationResult:
    statut: str
    message: str
    campus_id: str | None = None
    campus: dict | None = None
    parametres: dict = field(default_factory=dict)
    recommandations: list[Recommandation] = field(default_factory=list)
    candidats_a_verifier: list[dict] = field(default_factory=list)
    nb_candidats_a_verifier: int = 0
    exclus: list[dict] = field(default_factory=list)
    avertissements: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["recommandations"] = [r.to_dict() for r in self.recommandations]
        return d


def _liste_texte(valeur: str | Iterable[str] | None) -> list[str]:
    if valeur is None:
        return []
    if isinstance(valeur, str):
        valeur = [valeur]
    return [v.strip() for v in valeur if isinstance(v, str) and v.strip()]


def _fmt_xaf(n: float) -> str:
    return f"{int(n):,}".replace(",", " ") + " XAF"


class QuartierRecommender:
    """Moteur de recommandation. Instanciable une fois, réutilisable à chaque requête."""

    def __init__(
        self,
        quartiers: Iterable[Quartier],
        campus_provider: CampusProvider,
        *,
        config: ScoringConfig | None = None,
        max_age_days: int | None = AGE_MAX_JOURS_DEFAUT,
        today: date | None = None,
        issues_chargement: Iterable[Issue] = (),
    ) -> None:
        self._quartiers = list(quartiers)
        self._campus = campus_provider
        self._config = config or ScoringConfig()
        self._max_age_days = max_age_days
        self._today = today  # None = date du jour à chaque appel
        self.issues_chargement = list(issues_chargement)
        self.issues_donnees = validate_dataset(self._quartiers)

    @classmethod
    def from_csv(
        cls, chemin: str | Path, campus_provider: CampusProvider, *, strict: bool = False, **kwargs
    ) -> "QuartierRecommender":
        """Construit le moteur depuis data/quartiers.csv (lève DataFileError si illisible)."""
        res = load_quartiers(chemin, strict=strict)
        return cls(res.quartiers, campus_provider, issues_chargement=res.issues, **kwargs)

    # ------------------------------------------------------------------ API
    def recommander(
        self,
        campus_id: str,
        *,
        budget_max_xaf: float | None = None,
        services_requis: str | Iterable[str] | None = None,
        transport_souhaite: str | Iterable[str] | None = None,
        poids: Mapping[str, float] | None = None,
        inclure_candidats: bool = False,
        limite: int | None = None,
    ) -> RecommendationResult:
        """Recommande des quartiers validés pour un campus. Ne lève pas d'exception métier."""
        params = {
            "budget_max_xaf": budget_max_xaf,
            "services_requis": _liste_texte(services_requis),
            "transport_souhaite": _liste_texte(transport_souhaite),
            "poids": dict(poids) if poids else None,
            "limite": limite,
        }
        # 1. Paramètres
        try:
            campus_id = self._valider_campus_id(campus_id)
            budget = self._valider_budget(budget_max_xaf)
            config = self._config.avec_poids(poids) if poids else self._config
            if limite is not None and (isinstance(limite, bool) or not isinstance(limite, int) or limite < 1):
                raise ValueError("limite doit être un entier >= 1")
        except (ValueError, TypeError) as exc:
            return RecommendationResult(
                PARAMETRES_INVALIDES, f"Paramètres invalides : {exc}", campus_id=None, parametres=params
            )

        # 2. Campus (référentiel principal = source de vérité du statut opérationnel)
        try:
            campus = self._campus.get_campus(campus_id)
        except Exception as exc:  # le référentiel est externe : ne jamais faire planter le chatbot
            logger.exception("Erreur du référentiel des campus")
            return RecommendationResult(
                ERREUR_REFERENTIEL,
                f"Le référentiel des campus est indisponible ({type(exc).__name__}).",
                campus_id=campus_id, parametres=params,
            )
        if campus is None:
            return RecommendationResult(
                CAMPUS_INCONNU,
                f"Campus {campus_id!r} introuvable dans le référentiel des campus.",
                campus_id=campus_id, parametres=params,
            )
        campus_dict = {
            "campus_id": campus.campus_id, "nom": campus.nom, "ville": campus.ville,
            "operationnel": campus.operationnel, "statut": campus.statut,
        }
        if not campus.operationnel:
            return RecommendationResult(
                CAMPUS_NON_OPERATIONNEL,
                f"Le campus {campus.nom} n'est pas opérationnel actuellement : "
                "aucune recommandation de quartier n'est proposée pour ce site.",
                campus_id=campus.campus_id, campus=campus_dict, parametres=params,
            )

        # 3. Partition par statut / fiabilité
        today = self._today or date.today()
        du_campus = [q for q in self._quartiers if q.campus_id == campus.campus_id]
        fiables: list[tuple[Quartier, list[Issue]]] = []
        exclus: list[dict] = []
        candidats: list[Quartier] = []
        for q in du_campus:
            if q.statut_verification == STATUT_A_VERIFIER:
                candidats.append(q)
            elif q.statut_verification == STATUT_VALIDE:
                issues = validate_quartier(q, today=today, max_age_days=self._max_age_days)
                erreurs = [i.message for i in issues if i.niveau == NIVEAU_ERREUR]
                if erreurs:
                    exclus.append(self._exclu(q, "données non fiables : " + " ; ".join(erreurs)))
                else:
                    fiables.append((q, issues))

        resultat = RecommendationResult(
            OK, "", campus_id=campus.campus_id, campus=campus_dict, parametres=params,
            exclus=exclus, nb_candidats_a_verifier=len(candidats),
        )
        if inclure_candidats:
            resultat.candidats_a_verifier = [self._candidat(q) for q in candidats]
        if self.issues_chargement:
            resultat.avertissements.append(
                f"{len(self.issues_chargement)} ligne(s) du fichier de données ignorée(s) à cause d'erreurs."
            )

        if not fiables:
            resultat.statut = AUCUNE_DONNEE_VALIDEE
            resultat.message = (
                f"Aucun quartier validé n'est disponible pour le campus {campus.nom}. "
                "Nous ne proposons pas de liste non vérifiée."
            )
            if candidats:
                resultat.message += (
                    f" {len(candidats)} quartier(s) sont répertoriés comme pistes et "
                    "restent à vérifier avant toute recommandation."
                )
            return resultat

        # 4. Filtres
        services_req = {normaliser_texte(s): s for s in params["services_requis"]}
        transports_req = {normaliser_texte(s): s for s in params["transport_souhaite"]}
        retenus: list[tuple[Quartier, list[str]]] = []
        for q, issues in fiables:
            notes_q = [i.message for i in issues if i.niveau == NIVEAU_AVERTISSEMENT]
            raison = self._filtrer(q, budget, services_req, transports_req, notes_q)
            if raison:
                resultat.exclus.append(self._exclu(q, raison))
            else:
                retenus.append((q, notes_q))

        if not retenus:
            resultat.statut = AUCUN_RESULTAT_FILTRES
            resultat.message = (
                "Aucun quartier validé ne correspond à tes critères "
                "(budget, services ou transport). Tu peux les assouplir."
            )
            return resultat

        # 5. Score + classement explicable
        elements = []
        for q, notes_q in retenus:
            sr = compute_score(q, budget, config)
            elements.append((q, notes_q, sr))
        elements.sort(
            key=lambda e: (
                e[2].score is None, -(e[2].score or 0.0),
                e[0].distance_km if e[0].distance_km is not None else math.inf,
                normaliser_texte(e[0].quartier),
            )
        )
        if limite:
            elements = elements[:limite]
        for rang, (q, notes_q, sr) in enumerate(elements, start=1):
            resultat.recommandations.append(self._construire(rang, q, notes_q, sr))

        resultat.message = (
            f"{len(resultat.recommandations)} quartier(s) validé(s) pour le campus {campus.nom}. "
            "Classement indicatif calculé uniquement sur les données vérifiées disponibles ; "
            "un critère sans donnée n'entre pas dans le score."
        )
        return resultat

    def recommander_pour_etablissement(self, code_etablissement: str, **kwargs) -> list[RecommendationResult]:
        """Résout l'établissement (ex. 'ENSPM') vers ses campus et recommande par campus.

        Retourne un résultat par campus opérationnel. S'il n'y en a aucun, retourne les
        résultats « non opérationnel » (pour expliquer à l'étudiant), ou un résultat
        `etablissement_inconnu`.
        """
        code = str(code_etablissement or "").strip()
        try:
            campus_list = list(self._campus.campuses_of_etablissement(code)) if code else []
        except Exception as exc:
            logger.exception("Erreur du référentiel des campus")
            return [RecommendationResult(
                ERREUR_REFERENTIEL, f"Le référentiel des campus est indisponible ({type(exc).__name__}).")]
        if not campus_list:
            return [RecommendationResult(
                ETABLISSEMENT_INCONNU,
                f"Aucun campus trouvé pour l'établissement {code!r} dans le référentiel des campus.")]
        operationnels = [c for c in campus_list if c.operationnel]
        return [self.recommander(c.campus_id, **kwargs) for c in (operationnels or campus_list)]

    def diagnostic(self) -> dict[str, Any]:
        """Synthèse de l'état des données (pour les mainteneurs, pas pour l'étudiant)."""
        par_statut: dict[str, int] = {}
        for q in self._quartiers:
            par_statut[q.statut_verification] = par_statut.get(q.statut_verification, 0) + 1
        return {
            "nb_quartiers": len(self._quartiers),
            "par_statut": par_statut,
            "problemes_chargement": [str(i) for i in self.issues_chargement],
            "problemes_donnees": [str(i) for i in self.issues_donnees],
        }

    # ------------------------------------------------------------ internes
    @staticmethod
    def _valider_campus_id(campus_id: object) -> str:
        if not isinstance(campus_id, str) or not campus_id.strip():
            raise ValueError("campus_id doit être une chaîne non vide")
        return campus_id.strip()

    @staticmethod
    def _valider_budget(budget: object) -> float | None:
        if budget is None:
            return None
        if isinstance(budget, bool) or not isinstance(budget, (int, float)):
            raise TypeError("budget_max_xaf doit être un nombre")
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("budget_max_xaf doit être un nombre positif")
        return float(budget)

    @staticmethod
    def _exclu(q: Quartier, raison: str) -> dict:
        return {"quartier_id": q.quartier_id, "quartier": q.quartier, "raison": raison}

    @staticmethod
    def _candidat(q: Quartier) -> dict:
        return {
            "quartier_id": q.quartier_id, "quartier": q.quartier, "ville": q.ville,
            "statut": STATUT_A_VERIFIER, "source": q.source, "notes": q.notes,
            "avertissement": "Candidat non validé : à ne pas présenter comme une recommandation.",
        }

    @staticmethod
    def _filtrer(q, budget, services_req, transports_req, notes_q) -> str | None:
        """Retourne une raison d'exclusion, ou None. Une donnée absente ne fait pas exclure :
        elle est signalée (on ne peut pas affirmer qu'elle ne convient pas)."""
        if budget is not None:
            if q.loyer_min_xaf is not None and q.loyer_min_xaf > budget:
                return (f"loyer minimum documenté ({_fmt_xaf(q.loyer_min_xaf)}) "
                        f"supérieur au budget ({_fmt_xaf(budget)})")
            if q.loyer_min_xaf is None:
                notes_q.append("loyer non documenté : budget non vérifiable pour ce quartier")
        for requis, libelle, dispo in (
            (services_req, "service", q.services),
            (transports_req, "moyen de transport", q.moyen_transport),
        ):
            if not requis:
                continue
            if not dispo:
                notes_q.append(f"{libelle}s non documentés : critère demandé non vérifiable")
                continue
            presents = {normaliser_texte(s) for s in dispo}
            absents = [orig for norm, orig in requis.items() if norm not in presents]
            if absents:
                return f"{libelle} demandé non documenté pour ce quartier : {', '.join(absents)}"
        return None

    @staticmethod
    def _construire(rang: int, q: Quartier, notes_q: list[str], sr) -> Recommandation:
        explications = [f"{d.critere} (poids {d.poids_effectif:.0%}) : {d.explication}" for d in sr.criteres]
        if sr.score is None:
            explications.append("Aucun critère calculable : quartier non classable, présenté sans score.")
        elif sr.couverture < 1:
            explications.append(
                f"Score établi sur {sr.couverture:.0%} du poids total des critères (données manquantes exclues)."
            )
        return Recommandation(
            rang=rang, quartier_id=q.quartier_id, quartier=q.quartier, ville=q.ville,
            campus_id=q.campus_id, distance_km=q.distance_km, temps_trajet_min=q.temps_trajet_min,
            moyen_transport=list(q.moyen_transport), loyer_min_xaf=q.loyer_min_xaf,
            loyer_max_xaf=q.loyer_max_xaf, services=list(q.services),
            score=None if sr.score is None else round(sr.score, 4),
            score_pct=None if sr.score is None else round(sr.score * 100),
            couverture_criteres=round(sr.couverture, 4),
            explications=explications,
            criteres=[d.to_dict() for d in sr.criteres],
            donnees_manquantes=[f"{c} : {raison}" for c, raison in sr.criteres_manquants],
            avertissements=list(notes_q),
            source=q.source,
            date_verification=q.date_verification.isoformat() if q.date_verification else None,
            notes=q.notes,
        )
