"""
UMaBot - Qualification, nettoyage et validation du corpus documentaire
Université de Maroua

Met à jour :
- data/processed/text_pdf/UMA-0098_*.txt (décodage glyphes PUA)
- data/processed/text_pdf/UMA-0124_*.txt (conservation de la partie française, pages 1-5)
- data/metadata/manifest.csv (catégories des PDF, validation_status, inclusion_reason)
- data/metadata/validation_summary.json

Exécution : venv\\Scripts\\python.exe validation_corpus.py
"""

from pathlib import Path
import json
import re

import pandas as pd


PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
METADATA = DATA / "metadata"
MANIFEST_PATH = METADATA / "manifest.csv"

PDF_CATEGORIES = {
    "UMA-0097": "actualites_communiques",
    "UMA-0098": "bulletins",
    "UMA-0099": "actualites_communiques",
    "UMA-0100": "actualites_communiques",
    "UMA-0101": "actualites_communiques",
    "UMA-0102": "actualites_communiques",
    "UMA-0103": "actualites_communiques",
    "UMA-0104": "actualites_communiques",
    "UMA-0105": "actualites_communiques",
    "UMA-0124": "actualites_communiques",
}

EXCLUSIONS = {
    "UMA-0093": "Page de navigation pure (plan du site) sans contenu informatif autonome",
    "UMA-0097": "Doublon OCR bruité de l'appel Doctorat 2026-2027, couvert proprement en HTML par UMA-0007",
    "UMA-0103": "Doublon OCR bruité de l'appel Master 2 2026-2027, couvert proprement en HTML par UMA-0005",
    "UMA-0099": "Liste nominative d'admis (minimisation RGPD + bruit OCR) ; communiqué résumé présent dans UMA-0006",
    "UMA-0100": "Liste nominative d'admis (minimisation RGPD + bruit OCR) ; communiqué résumé présent dans UMA-0012",
    "UMA-0101": "Liste nominative d'admis (minimisation RGPD + bruit OCR) ; communiqué résumé présent dans UMA-0014",
    "UMA-0102": "Liste nominative d'admis (minimisation RGPD + bruit OCR) ; communiqué résumé présent dans UMA-0015",
    "UMA-0104": "Liste nominative d'admis (minimisation RGPD + bruit OCR) ; communiqué résumé présent dans UMA-0011",
    "UMA-0105": "Liste nominative d'admis (minimisation RGPD + bruit OCR) ; communiqué résumé présent dans UMA-0013",
}


def decode_pua_cp1252(text):
    """Convertit les glyphes PUA (0xF020..0xF0FF) issus de polices PDF en texte CP1252."""
    out = []
    for ch in text:
        code = ord(ch)
        if 0xF020 <= code <= 0xF0FF:
            out.append(bytes([code - 0xF000]).decode("cp1252", errors="replace"))
        else:
            out.append(ch)
    return "".join(out)


def keep_french_pages_ens_pdf(text):
    """Conserve les pages 1 à 5 (version française officielle) de l'arrêté ENS UMA-0124."""
    match = re.search(r"\n\[PAGE 6\]", text)
    if match:
        return text[: match.start()].strip()
    match_en = re.search(r"\n\[PAGE 7\]", text)
    if match_en:
        return text[: match_en.start()].strip()
    return text.strip()


def resolve_text_path(row):
    tf = row.get("text_file")
    if pd.isna(tf) or not str(tf).strip():
        return None
    rel = str(tf).replace("\\", "/").lstrip("/")
    for candidate in (PROJECT / rel, DATA / rel):
        if candidate.exists():
            return candidate
    return None


def main():
    manifest = pd.read_csv(MANIFEST_PATH)

    for idx, row in manifest.iterrows():
        doc_id = str(row["doc_id"])

        if doc_id in PDF_CATEGORIES:
            manifest.at[idx, "category"] = PDF_CATEGORIES[doc_id]

        text_path = resolve_text_path(row)
        if text_path is not None:
            content = text_path.read_text(encoding="utf-8")
            updated = content
            if doc_id == "UMA-0098":
                updated = decode_pua_cp1252(content)
            elif doc_id == "UMA-0124":
                updated = keep_french_pages_ens_pdf(content)
            if updated != content:
                text_path.write_text(updated, encoding="utf-8")
                manifest.at[idx, "text_chars"] = len(updated)

        if doc_id in EXCLUSIONS:
            manifest.at[idx, "validation_status"] = "exclu"
            manifest.at[idx, "inclusion_reason"] = EXCLUSIONS[doc_id]
        else:
            manifest.at[idx, "validation_status"] = "valide"
            if str(row.get("source_page", "")) == "ens_sitemap_curated" or doc_id == "UMA-0124":
                manifest.at[idx, "inclusion_reason"] = (
                    "Source officielle ENS Maroua contrôlée et validée (thématiques vie étudiante / concours)"
                )
            elif doc_id == "UMA-0098":
                manifest.at[idx, "inclusion_reason"] = (
                    "Bulletin officiel 2023 validé après décodage PUA (source historique recherche/coopération)"
                )
            else:
                manifest.at[idx, "inclusion_reason"] = (
                    "Page officielle du portail UMa contrôlée et validée"
                )

    manifest.to_csv(MANIFEST_PATH, index=False, encoding="utf-8-sig")

    valid_df = manifest[manifest["validation_status"] == "valide"]
    excluded_df = manifest[manifest["validation_status"] == "exclu"]

    summary = {
        "total_documents": len(manifest),
        "valides": len(valid_df),
        "exclus": len(excluded_df),
        "valides_par_type": valid_df["type"].value_counts().to_dict(),
        "valides_par_categorie": valid_df["category"].value_counts().to_dict(),
        "exclus_ids": excluded_df["doc_id"].tolist(),
    }
    (METADATA / "validation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=== VALIDATION CORPUS ===")
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
