"""
UMaBot - Modules spécialisés déterministes (Orientation filières & Cités universitaires)
Université de Maroua

Toutes les recommandations reposent strictement sur les données vérifiées du corpus
collecté (UMA-0023 à UMA-0030, UMA-0095, UMA-0096, UMA-0106 à UMA-0108, UMA-0124).
Aucune information absente du corpus (cités privées, loyers, séries non publiées)
n'est inventée.
"""

import re
from pathlib import Path

from quartier_recommender import (
    CampusInfo,
    InMemoryCampusProvider,
    QuartierRecommender,
)


PROJECT = Path(__file__).resolve().parent
QUARTIERS_CSV = PROJECT / "data" / "quartiers.csv"

CAMPUS_QUARTIERS = InMemoryCampusProvider([
    CampusInfo("kongola_djoulgouf_kodek", "Campus principal Kongola–Djoulgouf–Kodek", "Maroua", True, "operationnel",
               ("FALSH", "FS", "FSEG", "FSJP", "ENS")),
    CampusInfo("campus_enspm_maroua", "ENSPM — site de Maroua", "Maroua", True, "operationnel", ("ENSPM",)),
    CampusInfo("campus_enspm_kousseri", "ENSPM — département MCHP", "Kousséri", True, "operationnel", ("ENSPM",)),
    CampusInfo("campus_ensmip_kaele", "ENSMIP — site de Kaélé", "Kaélé", True, "operationnel", ("ENSMIP",)),
])


def _get_quartier_recommender():
    if not QUARTIERS_CSV.exists():
        return None
    return QuartierRecommender.from_csv(str(QUARTIERS_CSV), CAMPUS_QUARTIERS)


UMA_IDENTITY_QUESTION = re.compile(
    r"^\s*(?:"
    r"(?:qu['’]est[- ]ce que|c['’]est quoi|que signifie|que veut dire|"
    r"que repr[ée]sente|quelle est la signification de|d[ée]finis(?:-moi)?|"
    r"pr[ée]sente(?:-moi)?|parle[- ]moi de)\s+"
    r"(?:l['’]\s*)?(?:uma|universit[ée]\s+de\s+maroua)"
    r"|(?:l['’]\s*)?(?:uma|universit[ée]\s+de\s+maroua)\s*,?\s+"
    r"(?:c['’]est quoi|que signifie)"
    r")\s*[?.!]*\s*$",
    flags=re.IGNORECASE,
)


def repondre_identite_uma(question):
    if not UMA_IDENTITY_QUESTION.match(str(question or "")):
        return None
    return {
        "answer": (
            "UMa signifie **Université de Maroua**. C’est une université publique "
            "camerounaise située dans la région de l’Extrême-Nord. Elle a été créée "
            "le 9 août 2008 par le décret présidentiel n° 2008/280 et compte sept "
            "établissements répartis entre Maroua, Kaélé et Kousséri. **[UMA-0095]**"
        ),
        "sources": ["UMA-0095"],
    }


ESTABLISHMENT_CAMPUS = {
    "FALSH": {
        "nom": "Faculté des Arts, Lettres et Sciences Humaines (FALSH)",
        "campus": "Campus principal de Kongola–Djoulgouf–Kodek, Maroua",
        "sources": ["UMA-0023", "UMA-0027"],
    },
    "FS": {
        "nom": "Faculté des Sciences (FS)",
        "campus": "Maroua (Kongola–Djoulgouf–Kodek)",
        "sources": ["UMA-0023", "UMA-0028"],
    },
    "FSEG": {
        "nom": "Faculté des Sciences Économiques et de Gestion (FSEG)",
        "campus": "Maroua",
        "sources": ["UMA-0023", "UMA-0029"],
    },
    "FSJP": {
        "nom": "Faculté des Sciences Juridiques et Politiques (FSJP)",
        "campus": "Maroua",
        "sources": ["UMA-0023", "UMA-0030"],
    },
    "ENS": {
        "nom": "École Normale Supérieure de Maroua (ENS)",
        "campus": "Campus de Kongola–Djoulgouf–Kodek, Maroua",
        "sources": ["UMA-0024", "UMA-0108"],
    },
    "ENSPM": {
        "nom": "École Nationale Supérieure Polytechnique de Maroua (ENSPM)",
        "campus": "Maroua / Sékandé (et Kousséri pour le département MCHP : météorologie, climatologie, hydrologie et pédologie)",
        "sources": ["UMA-0026", "UMA-0095"],
    },
    "ENSMIP": {
        "nom": "École Nationale Supérieure des Mines et des Industries Pétrolières (ENSMIP)",
        "campus": "Kaélé (site de 102 ha)",
        "sources": ["UMA-0025", "UMA-0095"],
    },
}


FILIERES_PAR_SERIE = {
    "C": {
        "label": "Baccalauréat C (Scientifique — Mathématiques/Physique)",
        "options": [
            ("FS — Licences scientifiques", "Informatique, Informatique de gestion, Mathématiques appliquées, Physique, Chimie générale, Énergies renouvelables, Biochimie, Biologie animale, Biologie végétale, Sciences de la Terre (Bac C, D, E ou TI requis).", ["UMA-0028"]),
            ("ENS (sur concours, 1er cycle)", "Sciences fondamentales : Mathématiques-Informatique, Physiques-Chimie-Technologie, Biologie-Chimie-Géologie et Environnement ; ou Sciences Humaines et Sociales (tout Bac). Âge limite précisé par l'arrêté annuel (28–29 ans max).", ["UMA-0024", "UMA-0124"]),
            ("FSEG", "Licence classique en Économie et gestion (tout Bac) ; DEUF et Licences professionnelles (Comptabilité-Finance, Marketing-Commerce-Vente, Management des projets, Banque-Finance — accepte explicitement le Bac C).", ["UMA-0029"]),
            ("FSJP", "Licence en Droit et Science politique (toutes séries).", ["UMA-0030"]),
            ("FALSH", "Licences classiques et professionnelles (Langues, Lettres, Géographie, Histoire, Cartographie/SIG, Communication, etc.).", ["UMA-0027"]),
            ("ENSPM / ENSMIP (sur concours)", "Cycles ingénieur (12 filières à l'ENSPM, 6 à l'ENSMIP) — les séries exactes acceptées par spécialité sont fixées chaque année dans l'avis de concours du MINESUP.", ["UMA-0025", "UMA-0026"]),
        ],
    },
    "D": {
        "label": "Baccalauréat D (Scientifique — Sciences de la vie et de la terre)",
        "options": [
            ("FS — Licences scientifiques", "Biochimie, Biologie animale, Biologie végétale, Sciences de la Terre, Chimie générale, Informatique, Mathématiques appliquées, Physique, Énergies renouvelables (Bac C, D, E ou TI requis).", ["UMA-0028"]),
            ("ENS (sur concours, 1er cycle)", "Sciences fondamentales (Biologie-Chimie-Géologie et Environnement, Physiques-Chimie-Technologie, Mathématiques-Informatique) ; ou Sciences Humaines et Sociales.", ["UMA-0024", "UMA-0124"]),
            ("FSEG", "Licence classique en Économie et gestion (tout Bac) ; DEUF et Licences professionnelles (accepte explicitement le Bac D).", ["UMA-0029"]),
            ("FSJP & FALSH", "Droit et Science politique (toutes séries) ; Lettres, Géographie, Psychologie, Sociologie, etc.", ["UMA-0027", "UMA-0030"]),
            ("ENSPM / ENSMIP (sur concours)", "Cycles ingénieur selon les séries fixées dans l'arrêté annuel du concours MINESUP.", ["UMA-0025", "UMA-0026"]),
        ],
    },
    "E": {
        "label": "Baccalauréat E (Mathématiques et Technique)",
        "options": [
            ("FS — Licences scientifiques", "Informatique, Informatique de gestion, Mathématiques appliquées, Physique, Énergies renouvelables, Chimie, etc. (Bac C, D, E ou TI requis).", ["UMA-0028"]),
            ("ENS (sur concours, 1er cycle)", "Sciences fondamentales (Mathématiques-Informatique, Physiques-Chimie-Technologie, etc.) ; ou Sciences Humaines et Sociales.", ["UMA-0024", "UMA-0124"]),
            ("FSEG", "DEUF / Licences professionnelles (accepte explicitement le Bac E) et Licence classique Économie et gestion.", ["UMA-0029"]),
            ("FSJP & FALSH", "Droit et Science politique (toutes séries) et filières FALSH.", ["UMA-0027", "UMA-0030"]),
            ("ENSPM / ENSMIP (sur concours)", "Cycles ingénieur selon les modalités annuelles du MINESUP.", ["UMA-0025", "UMA-0026"]),
        ],
    },
    "TI": {
        "label": "Baccalauréat TI (Technologies de l'Information)",
        "options": [
            ("FS — Licences scientifiques", "Licence en Informatique, Informatique de gestion et autres licences de la FS (le Bac TI est explicitement accepté par la FS).", ["UMA-0028"]),
            ("FSEG", "Licence classique en Économie et gestion (tout Bac).", ["UMA-0029"]),
            ("FSJP", "Licence en Droit et Science politique (toutes séries).", ["UMA-0030"]),
            ("FALSH & ENS SHS", "Filières classiques FALSH ; filière Histoire-Géographie-EC-TIC de l'ENS (ouverte à tout Bac).", ["UMA-0027", "UMA-0124"]),
        ],
    },
    "A": {
        "label": "Baccalauréat A / A4 (Littéraire)",
        "options": [
            ("FALSH — Lettres, Langues et Sciences Humaines", "Licences classiques (Lettres modernes françaises, Lettres bilingues, English Language/Literature, Langues étrangères : Allemand, Arabe, Chinois, Espagnol, Italien ; Histoire, Géographie, Philosophie, Psychologie, Sociologie, Anthropologie, Communication, etc.) et Licences pro (Journalisme et communication, Trilingue/Traduction, Psychopédagogie, etc.).", ["UMA-0027"]),
            ("FSJP", "Licence en Droit et Science politique (Bac toutes séries).", ["UMA-0030"]),
            ("FSEG", "Licence classique Économie et gestion (tout Bac) ; avec un Bac A4, accès également aux DEUF et Licences professionnelles (Comptabilité-Finance, Marketing-Commerce-Vente, Management des projets, Banque-Finance).", ["UMA-0029"]),
            ("ENS (sur concours, 1er cycle)", "Arts, Langues et Littérature (Français, Anglais, Langues étrangères, Philosophie) et Sciences Humaines et Sociales (Histoire-Géographie-EC-TIC).", ["UMA-0024", "UMA-0124"]),
        ],
    },
    "TERTIAIRE": {
        "label": "Baccalauréat Technique Tertiaire (ACA, ACC, CG)",
        "options": [
            ("FSEG — Économie, Gestion et Finance", "DEUF et Licences professionnelles (Comptabilité et finance, Marketing-commerce-vente, Management des projets, Banque et finance — ACA, ACC et CG sont explicitement acceptés) ainsi que la Licence classique en Économie et gestion (tout Bac).", ["UMA-0029"]),
            ("FSJP", "Licence en Droit et Science politique (toutes séries).", ["UMA-0030"]),
            ("ENS (SHS) & FALSH", "Filières ouvertes à tout Bac (ex. Sciences Humaines et Sociales à l'ENS sur concours, filières FALSH).", ["UMA-0027", "UMA-0124"]),
        ],
    },
    "TECHNIQUE_IND": {
        "label": "Baccalauréat Technique Industriel (F1, F2, ...)",
        "options": [
            ("FSEG", "DEUF et Licences professionnelles (les séries F1 et F2 sont explicitement acceptées) ainsi que la Licence classique Économie et gestion.", ["UMA-0029"]),
            ("FSJP & FALSH", "Licence Droit et Science politique (toutes séries) et formations FALSH.", ["UMA-0027", "UMA-0030"]),
            ("ENSPM / ENSMIP (sur concours)", "Cycles ingénieur — vérifier chaque année dans l'avis de concours du MINESUP les séries techniques acceptées par spécialité.", ["UMA-0025", "UMA-0026"]),
        ],
    },
    "BEPC_CAP": {
        "label": "BEPC / CAP (sans Baccalauréat)",
        "options": [
            ("FSJP — Capacité en droit et sciences économiques", "Accessible aux titulaires d'un BEPC, CAP ou diplôme équivalent, âgés d'au moins 20 ans.", ["UMA-0030"]),
        ],
    },
}


def detect_serie_bac(text):
    upper = text.upper()
    if re.search(r"\b(ACA|ACC|CG)\b", upper):
        return "TERTIAIRE"
    if re.search(r"\b(F1|F2|F3|F4)\b", upper):
        return "TECHNIQUE_IND"
    if re.search(r"\bTI\b|TECHNOLOGIES DE L['’]INFORMATION", upper):
        return "TI"
    if re.search(r"\b(BEPC|CAP)\b", upper) and "BAC" not in upper:
        return "BEPC_CAP"
    match = re.search(r"\b(?:BAC(?:CALAUR[ÉE]AT)?\s*(?:S[ÉE]RIE)?\s*)(A4|A|C|D|E)\b", upper)
    if match:
        serie = match.group(1)
        return "A" if serie in ("A", "A4") else serie
    if re.search(r"\bA4\b", upper):
        return "A"
    if "LITTÉRAIRE" in upper or "LITTERAIRE" in upper:
        return "A"
    if "SCIENTIFIQUE" in upper:
        return "C"
    return None


def recommander_filieres(question):
    serie_key = detect_serie_bac(question)
    if not serie_key:
        return {
            "answer": (
                "Pour vous recommander des filières adaptées à l'Université de Maroua, "
                "précisez votre série de Baccalauréat (ex. A4, C, D, E, TI, ACA, ACC, CG, F1, F2) "
                "ou votre diplôme (GCE A-Level, BEPC/CAP pour la Capacité en droit).\n\n"
                "À titre indicatif d'après les pages officielles :\n"
                "- **FS** : Bac C, D, E ou TI [UMA-0028]\n"
                "- **FSEG (DEUF / Licences pro)** : Bac A4, ACA, ACC, C, CG, D, E, F1, F2 [UMA-0029]\n"
                "- **FSEG (Licence classique) & FSJP** : tout Baccalauréat [UMA-0029, UMA-0030]\n"
                "- **ENS (1er cycle, sur concours)** : Bac A, C, D, E ou GCE/AL selon le domaine [UMA-0024, UMA-0124]"
            ),
            "sources": ["UMA-0024", "UMA-0028", "UMA-0029", "UMA-0030", "UMA-0124"],
            "needs_escalation": False,
        }

    entry = FILIERES_PAR_SERIE[serie_key]
    lines = [f"Pour un profil **{entry['label']}**, voici les orientations officielles recensées à l'Université de Maroua :\n"]
    used_sources = []
    for title, desc, srcs in entry["options"]:
        src_str = ", ".join(srcs)
        lines.append(f"- **{title}** : {desc} [{src_str}]")
        for s in srcs:
            if s not in used_sources:
                used_sources.append(s)

    lines.append(
        "\nNote : pour les grandes écoles sur concours (**ENSPM**, **ENSMIP**, **ENS**), "
        "les spécialités ouvertes et places sont précisées chaque année par arrêté du MINESUP. "
        "La préinscription universitaire s'effectue sur https://preinscription.univ-maroua.cm [UMA-0094]."
    )
    return {
        "answer": "\n".join(lines),
        "sources": used_sources,
        "needs_escalation": False,
    }


def detect_establishment(question):
    upper = question.upper()
    for code in ("ENSMIP", "ENSPM", "FALSH", "FSEG", "FSJP", "ENS", "FS"):
        if re.search(rf"\b{code}\b", upper):
            return code
    lower = question.lower()
    if "polytechnique" in lower:
        return "ENSPM"
    if "mines" in lower or "kaélé" in lower or "kaele" in lower:
        return "ENSMIP"
    if "normale" in lower:
        return "ENS"
    if "lettres" in lower or "sciences humaines" in lower:
        return "FALSH"
    if "économique" in lower or "economique" in lower or "gestion" in lower:
        return "FSEG"
    if "juridique" in lower or "droit" in lower:
        return "FSJP"
    if "faculté des sciences" in lower or "faculte des sciences" in lower:
        return "FS"
    return None


def recommander_cite(question):
    est_code = detect_establishment(question)
    lower = question.lower()
    sources = ["UMA-0095", "UMA-0096", "UMA-0106", "UMA-0107", "UMA-0108"]

    budget_match = re.search(
        r"\b(?:budget|loyer)\s*(?:maximum|max|jusqu['’]?[a-z]*|<=?|:)?\s*"
        r"(\d[\d\s]*)\s*(?:xaf|fcfa|frs)?",
        question,
        flags=re.IGNORECASE,
    )
    budget = None
    if budget_match:
        try:
            budget = int(re.sub(r"\s+", "", budget_match.group(1)))
        except ValueError:
            budget = None

    quartier_lines = []
    moteur_quartiers = _get_quartier_recommender()
    if moteur_quartiers is not None:
        if est_code:
            resultats = moteur_quartiers.recommander_pour_etablissement(
                est_code,
                budget_max_xaf=budget,
                inclure_candidats=True,
                limite=5,
            )
        else:
            campus_id = "kongola_djoulgouf_kodek"
            if "kaélé" in lower or "kaele" in lower:
                campus_id = "campus_ensmip_kaele"
            elif "kousséri" in lower or "kousseri" in lower:
                campus_id = "campus_enspm_kousseri"
            resultats = [
                moteur_quartiers.recommander(
                    campus_id,
                    budget_max_xaf=budget,
                    inclure_candidats=True,
                    limite=5,
                )
            ]

        if resultats:
            quartier_lines.append("\n**Résultat du module de quartiers**")
            for resultat in resultats:
                quartier_lines.append(f"- {resultat.message}")
                if resultat.recommandations:
                    quartier_lines.append("  **Quartiers validés :**")
                    for reco in resultat.recommandations:
                        quartier_lines.append(
                            f"  - **{reco.quartier}** ({reco.ville})"
                        )
                if resultat.candidats_a_verifier:
                    quartier_lines.append(
                        "  **Noms à vérifier, non recommandés** "
                        f"({resultat.nb_candidats_a_verifier}) : "
                        + ", ".join(
                            candidat["quartier"]
                            for candidat in resultat.candidats_a_verifier
                        )
                        + "."
                    )
                    quartier_lines.append(
                        "  Ces noms proviennent de sources documentaires, mais leur proximité "
                        "avec le campus, les loyers, les trajets, les transports et les services "
                        "ne sont pas établis. Ils ne constituent pas des recommandations."
                    )
                    references = {}
                    for candidat in resultat.candidats_a_verifier:
                        for item in candidat["source"].split(";"):
                            match = re.search(
                                r"(.+?)\s+-\s+(https://\S+)",
                                item.strip(),
                            )
                            if match:
                                label = match.group(1).strip()
                                url = match.group(2).rstrip(".,)")
                                references.setdefault(url, label)
                    if references:
                        quartier_lines.append(
                            "  **Sources des noms** (elles ne confirment pas leur proximité) : "
                            + " · ".join(
                                f"[{label}]({url})"
                                for url, label in references.items()
                            )
                            + "."
                        )

    lines = []
    if est_code:
        info = ESTABLISHMENT_CAMPUS[est_code]
        lines.append(f"**Établissement identifié** : {info['nom']} — implanté à **{info['campus']}** [{', '.join(info['sources'])}].")
        for s in info["sources"]:
            if s not in sources:
                sources.append(s)
    elif "kaélé" in lower or "kaele" in lower:
        lines.append("**Site identifié** : Kaélé (implantation de l'ENSMIP, 102 ha) [UMA-0025, UMA-0095].")
    elif "kousséri" in lower or "kousseri" in lower:
        lines.append("**Site identifié** : Kousséri (département MCHP de l'ENSPM, 15 ha) [UMA-0026, UMA-0095].")

    lines.append(
        "\n**Cité universitaire officielle (Campus de Kongola–Djoulgouf–Kodek, Maroua)** :\n"
        "- **Accès** : l'admission en résidence universitaire se fait par sélection sur étude de dossiers avant la rentrée académique, sur demande auprès de la **Direction des Œuvres Universitaires (DCOU)** [UMA-0106].\n"
        "- **Durée** : le bail est valable **un (01) an** à compter de la décision de sélection signée par le Recteur [UMA-0106].\n"
        "- **Services sur ce campus** : Resto U géré par la DCOU (ticket à 100 FCFA, lun–ven 11h30–16h00) [UMA-0107], Centre Médico-Social et infirmerie de l'ENS (cité universitaire bloc C, bureaux C005–C006, premiers soins gratuits) [UMA-0096, UMA-0108].\n"
        "- **Autres sites avec restaurant universitaire mentionné** : ETA-CRA, Kaélé et Kousséri [UMA-0096]."
    )

    lines.append(
        "\n**Limite importante** : les documents officiels ne donnent pas de liste validée de quartiers avec "
        "distances, trajets ou loyers. Les noms éventuels affichés par le module restent des pistes à vérifier. "
        "Aucune cité privée ni aucun tarif de loyer n'est confirmé par le corpus. Pour un accompagnement logement, "
        "veuillez contacter la **DCOU**, le service des œuvres sociales "
        "ou la scolarité de votre établissement (ou le rectorat : rectorat@univ-maroua.cm) [UMA-0096, UMA-0106]."
    )
    if quartier_lines:
        lines.extend(quartier_lines)

    return {
        "answer": "\n".join(lines),
        "sources": sources,
        "needs_escalation": True,
    }
