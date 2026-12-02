"""Rendu texte optionnel (démo / secours). L'interface UMaBot peut l'ignorer et
afficher elle-même `RecommendationResult.to_dict()`."""
from __future__ import annotations

from typing import Any


def format_result_text(resultat: Any) -> str:
    d = resultat.to_dict() if hasattr(resultat, "to_dict") else resultat
    lignes = [d["message"]]
    for r in d.get("recommandations", []):
        lignes.append(f"\n{r['rang']}. {r['quartier']} ({r['ville']})"
                      + (f" — score {r['score_pct']}/100" if r["score_pct"] is not None else " — non classé"))
        if r["distance_km"] is not None:
            lignes.append(f"   Distance : {r['distance_km']:g} km")
        if r["temps_trajet_min"] is not None:
            lignes.append(f"   Trajet : {r['temps_trajet_min']:g} min")
        if r["moyen_transport"]:
            lignes.append("   Transport : " + ", ".join(r["moyen_transport"]))
        if r["loyer_min_xaf"] is not None and r["loyer_max_xaf"] is not None:
            lignes.append(f"   Loyer documenté : {r['loyer_min_xaf']:,} à {r['loyer_max_xaf']:,} XAF/mois".replace(",", " "))
        lignes.append(f"   Source : {r['source']} (vérifié le {r['date_verification']})")
        lignes += [f"   • {e}" for e in r["explications"]]
        lignes += [f"   ! {a}" for a in r["avertissements"]]
    for c in d.get("candidats_a_verifier", []):
        lignes.append(f"\n(à vérifier, non recommandé) {c['quartier']} — {c['source']}")
    return "\n".join(lignes)
