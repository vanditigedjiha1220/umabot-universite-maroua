"""UMaBot — module de recommandation de quartiers selon le campus.

Usage minimal :
    from quartier_recommender import QuartierRecommender
    moteur = QuartierRecommender.from_csv("data/quartiers.csv", mon_provider_de_campus)
    resultat = moteur.recommander("<campus_id>", budget_max_xaf=30000).to_dict()
"""
from .campus_adapter import (
    CampusColumnMapping, CampusInfo, CampusProvider, CampusReferentialError,
    InMemoryCampusProvider, ReferentielCampusAdapter,
)
from .data_loader import DataFileError, load_quartiers
from .engine import QuartierRecommender, RecommendationResult, Recommandation
from .formatter import format_result_text
from .models import Issue, Quartier
from .scoring import ScoringConfig, compute_score
from .validator import is_fiable, validate_dataset, validate_quartier

__version__ = "1.0.0"
__all__ = [
    "CampusColumnMapping", "CampusInfo", "CampusProvider", "CampusReferentialError",
    "DataFileError", "InMemoryCampusProvider", "Issue", "Quartier", "QuartierRecommender",
    "Recommandation", "RecommendationResult", "ReferentielCampusAdapter", "ScoringConfig",
    "compute_score", "format_result_text", "is_fiable", "load_quartiers",
    "validate_dataset", "validate_quartier",
]
