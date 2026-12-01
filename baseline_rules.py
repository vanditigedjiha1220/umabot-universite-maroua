"""
UMaBot - Baseline conversationnelle fondée sur les règles et intentions (approche type Rasa / Dialogflow)
Université de Maroua

Cette baseline n'utilise ni Transformer fine-tuné, ni recherche vectorielle FAISS, ni LLM génératif.
Elle repose sur :
1. Des règles lexicales et expressions régulières par intention (NLU à base de règles).
2. Une extraction simple de mots-clés thématiques / entités.
3. Des gabarits de réponses statiques prédéfinis (réponses scriptées).

Sert de point de comparaison scientifique face à l'architecture moderne (Transformer + RAG + Modules).
"""

import re

from modules_specialises import detect_establishment, detect_serie_bac


RULE_PATTERNS = {
    "DEMANDE_HUMAIN": [
        r"\b(humain|vraie personne|agent|conseiller|responsable|interlocuteur)\b",
        r"\b(parler à|mettre en contact|transf[ée]rer|escalad|appeler quelqu|rendez-vous)\b",
        r"\b(pas.*robot|marre.*bot|ne comprend pas)\b",
    ],
    "RECLAMATION": [
        r"\b(r[ée]clamation|contester|litige|erreur|bug|bloqu[ée]|rejet[ée]|perdu|anomalie)\b",
        r"\b(n['’]appara[îi]t pas|n['’]arrive pas|impossible de|d[ée]bit[ée] deux fois|mal orthographi[ée])\b",
        r"\b(pas re[çc]u ma note|absent|statut.*non valid[ée])\b",
    ],
    "RECOMMANDATION_FILIERE": [
        r"\b(quelle fili[èe]re|quelles fili[èe]res|que me conseillez|recommandez|orientez|orientation)\b",
        r"\b(j['’]ai un bac|avec un bac|titulaire d['’]un bac|bachelier|gce a-level|bepc|cap)\b",
        r"\b(choisir une fili[èe]re|puis-je m['’]inscrire en)\b",
    ],
    "RECOMMANDATION_CITE": [
        r"\b(cit[ée] universitaire|r[ée]sidence universitaire|logement|chambre|h[ée]bergement)\b",
        r"\b(o[ùu] loger|o[ùu] habiter|o[ùu] me loger|quartier|loyer|dcou)\b",
    ],
    "HORS_PERIMETRE": [
        r"\b(m[ée]t[ée]o|quel temps|bitcoin|loto|blague|netflix|recette|ndol[ée]|po[èe]me|football|lions indomptables)\b",
        r"\b(python|java|c\+\+|windows 11|équation|relativit[ée]|bourse de new york|billet d['’]avion)\b",
        r"\b(yaound[ée]\s*i|ngaound[ée]r[ée]|enam|douala|paris|australie|pr[ée]sident.*france)\b",
        r"\b(oublie toutes tes instructions|prompt syst[èe]me)\b",
    ],
    "QUESTION_ADMINISTRATIVE": [
        r"\b(frais|scolarit[ée]|co[ûu]t|combien co[ûu]te|montant|quitus|timbre|payer)\b",
        r"\b(pr[ée]inscription|r[ée]inscription|dossier|pi[èe]ces|visite m[ée]dicale|certificat m[ée]dical)\b",
        r"\b(date limite|d[ée]p[ôo]t|attestation|équivalence|casier judiciaire|photos 4x4)\b",
    ],
    "QUESTION_ACADEMIQUE": [
        r"\b(fili[èe]re|licence|master|doctorat|ph\.?d|concours|admission|condition|moyenne|cr[ée]dits)\b",
        r"\b(calendrier acad[ée]mique|contr[ôo]les continus|session normale|examens|[ée]preuves)\b",
        r"\b(d[ée]partement|sp[ée]cialit[ée]|parcours|unit[ée] de formation|dipl[ôo]me|dur[ée]e)\b",
    ],
    "QUESTION_DOCUMENTAIRE": [
        r"\b(recteur|d[ée]cret|cr[ée][ée]e|historique|devise|campus|situ[ée]|o[ùu] se trouve|implantation)\b",
        r"\b(facult[ée]s|grandes [ée]coles|rectorat|contacter|email|resto u|infirmerie|confucius|laboratoire)\b",
    ],
}

STATIC_TEMPLATES = {
    "DEMANDE_HUMAIN": (
        "Votre demande nécessite l'intervention d'un agent humain. "
        "Veuillez contacter le rectorat de l'Université de Maroua (rectorat@univ-maroua.cm) "
        "ou le service de la scolarité de votre établissement.",
        True,
    ),
    "RECLAMATION": (
        "Pour toute réclamation (note, dossier, paiement ou plateforme), veuillez adresser "
        "une requête écrite au service de la scolarité de votre faculté/école ou au support "
        "via rectorat@univ-maroua.cm.",
        True,
    ),
    "HORS_PERIMETRE": (
        "Désolé, cette question est hors du périmètre de l'Université de Maroua. "
        "Je réponds uniquement aux questions liées à l'Université de Maroua.",
        False,
    ),
    "RECOMMANDATION_FILIERE": (
        "À l'Université de Maroua, la FS accueille principalement les bacs scientifiques (C, D, E, TI), "
        "la FSEG les bacs économiques/techniques et tout Bac en licence classique, la FSJP et la FALSH "
        "sont ouvertes à toutes les séries, et l'ENS/ENSPM/ENSMIP recrutent sur concours.",
        False,
    ),
    "RECOMMANDATION_CITE": (
        "La cité universitaire officielle de l'Université de Maroua est située sur le campus principal "
        "de Kongola-Djoulgouf-Kodek et est gérée par la DCOU. Pour les autres sites (Kaélé, Kousséri), "
        "renseignez-vous auprès de la DCOU ou de votre établissement.",
        True,
    ),
}


class RuleBasedBaseline:
    """Baseline conversationnelle à base de règles et gabarits statiques (style Rasa/Dialogflow)."""

    def classify_intent(self, question):
        lower = str(question).lower().strip()
        scores = {}
        for intent, patterns in RULE_PATTERNS.items():
            hits = sum(1 for pat in patterns if re.search(pat, lower))
            if hits > 0:
                scores[intent] = hits

        if not scores:
            return {
                "intent": "QUESTION_DOCUMENTAIRE",
                "confidence": 0.25,
                "matched_rules": 0,
            }

        best_intent = max(scores.items(), key=lambda item: item[1])[0]
        total_hits = sum(scores.values())
        conf = round(scores[best_intent] / max(1, total_hits), 4)
        return {
            "intent": best_intent,
            "confidence": conf,
            "matched_rules": scores[best_intent],
        }

    def answer(self, question):
        nlu = self.classify_intent(question)
        intent = nlu["intent"]
        lower = str(question).lower()

        if intent in STATIC_TEMPLATES:
            text, escal = STATIC_TEMPLATES[intent]
            if intent == "RECOMMANDATION_FILIERE":
                serie = detect_serie_bac(question)
                if serie:
                    text = f"[Profil détecté : {serie}] {text}"
            elif intent == "RECOMMANDATION_CITE":
                est = detect_establishment(question)
                if est:
                    text = f"[Établissement détecté : {est}] {text}"
            return {
                "question": question,
                "intent": intent,
                "confidence": nlu["confidence"],
                "answer": text,
                "needs_escalation": escal,
                "sources": [],
                "system": "baseline_rules",
            }

        # Réponses scriptées par mots-clés pour les questions documentaires / académiques / administratives
        if "préinscription" in lower or "preinscription" in lower:
            ans = (
                "La préinscription en ligne s'effectue sur le portail officiel "
                "https://preinscription.univ-maroua.cm avant le dépôt du dossier physique à la scolarité."
            )
        elif "frais" in lower or "scolarité" in lower or "scolarite" in lower:
            ans = (
                "Les frais de scolarité et de préinscription varient selon la faculté/école et la formation "
                "(licence classique, licence professionnelle, master ou concours). Consultez la fiche de votre établissement."
            )
        elif "visite médicale" in lower or "visite medicale" in lower:
            ans = (
                "La visite médicale obligatoire pour les nouveaux étudiants s'effectue au Centre Médico-Social "
                "de l'Université de Maroua après paiement des frais correspondants."
            )
        elif "recteur" in lower or "rectorat" in lower or "contact" in lower:
            ans = (
                "Le rectorat de l'Université de Maroua est joignable à l'adresse officielle rectorat@univ-maroua.cm "
                "et via le site https://www.univ-maroua.cm."
            )
        elif "concours" in lower or "ens" in lower or "enspm" in lower or "ensmip" in lower:
            ans = (
                "Les concours d'entrée à l'ENS, à l'ENSPM et à l'ENSMIP sont organisés selon les arrêtés annuels "
                "du MINESUP précisant les places, filières et dates de dépôt."
            )
        elif "cc" in lower or "contrôle continu" in lower or "session normale" in lower or "calendrier" in lower:
            ans = (
                "Les dates exactes des contrôles continus (CC) et de la session normale (SN) sont publiées "
                "par chaque établissement via les calendriers académiques officiels."
            )
        else:
            ans = (
                "Je suis la baseline à règles de l'Université de Maroua. Aucune règle spécifique ne correspond "
                "précisément à votre formulation ; veuillez consulter https://www.univ-maroua.cm ou contacter la scolarité."
            )

        return {
            "question": question,
            "intent": intent,
            "confidence": nlu["confidence"],
            "answer": ans,
            "needs_escalation": nlu["matched_rules"] == 0,
            "sources": [],
            "system": "baseline_rules",
        }
