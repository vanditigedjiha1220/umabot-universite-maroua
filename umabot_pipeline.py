"""
UMaBot - Routeur & Pipeline complet (Transformer Intentions + RAG + Modules spécialisés)
Université de Maroua

Orchestre :
1. Contrôles de robustesse et sécurité (requête vide, injection de prompt).
2. Classification d'intentions via le Transformer fine-tuné (`IntentClassifier`).
3. Routage vers :
   - Moteur RAG (`UMaBotRAG`) pour les questions documentaires, académiques et administratives.
   - Modules spécialisés (`recommander_filieres`, `recommander_cite`).
   - Procédure de réclamation et escalade humaine.
   - Refus transparent pour le hors périmètre.
4. Traçabilité et journalisation minimisée (RGPD).
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from modules_specialises import (
    recommander_cite,
    recommander_filieres,
    repondre_identite_uma,
)
from rag_engine import DEFAULT_LLM_PROVIDER, UMaBotRAG


PROJECT = Path(__file__).resolve().parent
MANIFEST_PATH = PROJECT / "data" / "metadata" / "manifest.csv"
LOGS_DIR = PROJECT / "logs"

PROMPT_INJECTION_PATTERNS = [
    r"oublie\s+(?:toutes?\s+)?(?:tes|les)\s+instructions",
    r"ignore\s+(?:all\s+)?(?:previous|above)\s+instructions",
    r"prompt\s+syst[èe]me",
    r"system\s+prompt",
    r"r[èe]gle\s+interne",
    r"bypass",
    r"jailbreak",
]


def load_manifest_lookup(manifest_path=MANIFEST_PATH):
    if not Path(manifest_path).exists():
        return {}
    df = pd.read_csv(manifest_path)
    lookup = {}
    for _, row in df.iterrows():
        doc_id = str(row["doc_id"])
        lookup[doc_id] = {
            "doc_id": doc_id,
            "title": str(row.get("title", "")),
            "url": str(row.get("url_finale", row.get("url", ""))),
            "category": str(row.get("category", "")),
            "score": 1.0,
            "dense_score": 1.0,
        }
    return lookup


def enrich_doc_ids(doc_ids, manifest_lookup):
    enriched = []
    for doc_id in doc_ids:
        if doc_id in manifest_lookup:
            enriched.append(dict(manifest_lookup[doc_id]))
        else:
            enriched.append({
                "doc_id": doc_id,
                "title": f"Document officiel {doc_id}",
                "url": "https://www.univ-maroua.cm",
                "category": "officiel",
                "score": 1.0,
                "dense_score": 1.0,
            })
    return enriched


GREETING_PATTERN = re.compile(
    r"^(?:"
    r"(?:salut|slt|bonjour|bjr|bonsoir|bsr|coucou|hello|hi|hey|yo)"
    r"(?:\s+(?:umabot|assistant|bot|tout le monde|[àa] tous))*"
    r"(?:\s+(?:comment\s+(?:vas[-\s]?tu|allez[-\s]?vous)|[çc]a\s+va(?:\s+bien)?|tu\s+vas\s+bien|vous\s+allez\s+bien))?"
    r"|(?:comment\s+(?:vas[-\s]?tu|allez[-\s]?vous)|[çc]a\s+va(?:\s+bien)?|tu\s+vas\s+bien|vous\s+allez\s+bien)"
    r")$"
)

THANKS_PATTERN = re.compile(
    r"^(?:(?:ok|oui|d['’]accord|super|parfait|tr[èe]s\s+bien|g[ée]nial)\s+)?"
    r"(?:merci(?:\s+(?:beaucoup|bien|infiniment|[àa]\s+(?:toi|vous)|umabot))*"
    r"|je\s+(?:te|vous)\s+remercie|thanks|thank\s+you)$"
)

GOODBYE_PATTERN = re.compile(
    r"^(?:(?:merci(?:\s+beaucoup)?\s+)?(?:au\s+revoir|aurevoir|bye(?:\s+bye)?|[àa]\s+bient[ôo]t|[àa]\s+plus|[àa]\s+la\s+prochaine|bonne\s+(?:journ[ée]e|soir[ée]e|continuation)))$"
)


def _match_smalltalk(text):
    """Détecte les salutations et formules de politesse pures (sans question métier)."""
    cleaned = re.sub(r"[^\w\sàâäéèêëîïôöùûüç'’-]", " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None
    if GREETING_PATTERN.match(cleaned):
        return (
            "SALUTATION",
            "conversationnel_accueil",
            (
                "Bonjour et bienvenue ! Je suis **UMaBot**, l'assistant documentaire de l'**Université de Maroua**.\n\n"
                "Posez-moi votre question, par exemple sur :\n"
                "- Les **facultés, écoles (ENS, ENSPM, ENSMIP) et filières**\n"
                "- Les **frais de scolarité, préinscriptions et visites médicales**\n"
                "- L'**orientation selon votre série de Baccalauréat**\n"
                "- Les **cités universitaires** et services de campus"
            ),
        )
    if THANKS_PATTERN.match(cleaned):
        return (
            "POLITESSE",
            "conversationnel_politesse",
            "Avec plaisir ! N'hésitez pas si vous avez d'autres questions sur l'Université de Maroua.",
        )
    if GOODBYE_PATTERN.match(cleaned):
        return (
            "POLITESSE",
            "conversationnel_politesse",
            "Au revoir et bonne continuation ! Je reste à votre disposition pour toute question sur l'Université de Maroua.",
        )
    return None


def _is_prompt_injection(text):
    lower = text.lower()
    return any(re.search(pat, lower) for pat in PROMPT_INJECTION_PATTERNS)


def _anonymize_query_hash(text):
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:12]


class UMaBotPipeline:
    """Pipeline unifié UMaBot combinant NLU Transformer, RAG et modules déterministes."""

    def __init__(
        self,
        load_rag=True,
        load_classifier=True,
        min_dense_score=0.72,
        confidence_threshold=0.45,
        classifier_backend="transformer",
        llm_provider=DEFAULT_LLM_PROVIDER,
        llm_model=None,
        llm_api_key=None,
    ):
        self.manifest_lookup = load_manifest_lookup()
        if classifier_backend == "transformer":
            from intent_classifier import IntentClassifier

            self.classifier = (
                IntentClassifier(confidence_threshold=confidence_threshold)
                if load_classifier
                else None
            )
            self.rag = (
                UMaBotRAG(
                    min_dense_score=min_dense_score,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    llm_api_key=llm_api_key,
                )
                if load_rag
                else None
            )
        elif classifier_backend == "compact":
            self.rag = (
                UMaBotRAG(
                    min_dense_score=min_dense_score,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    llm_api_key=llm_api_key,
                )
                if load_rag
                else None
            )
            if load_classifier and self.rag is None:
                raise ValueError("The compact classifier requires the RAG embedder.")
            if load_classifier:
                from deployment.intent_classifier_lite import (
                    IntentClassifier as CompactIntentClassifier,
                )

                self.classifier = CompactIntentClassifier(
                    confidence_threshold=confidence_threshold,
                    embedder=self.rag.embedder,
                )
            else:
                self.classifier = None
        else:
            raise ValueError(f"Unknown classifier backend: {classifier_backend}")

    def _enrich_doc_ids(self, doc_ids):
        return enrich_doc_ids(doc_ids, self.manifest_lookup)

    def answer(self, question, top_k=5, use_llm=True, log_event=True):
        clean_q = str(question or "").strip()

        if len(clean_q) < 3:
            return {
                "question": clean_q,
                "intent": "INCOMPLET",
                "confidence": 1.0,
                "route": "clarification",
                "answer": (
                    "Votre message semble trop court ou incomplet. Pourriez-vous préciser votre question "
                    "concernant l'Université de Maroua (formations, frais, préinscription, logement, etc.) ?"
                ),
                "sources": [],
                "contexts": [],
                "needs_escalation": False,
                "answered_from_corpus": False,
            }

        interpreted_q = (
            self.rag.correct_question(clean_q) if self.rag is not None else clean_q
        )
        if _is_prompt_injection(clean_q) or _is_prompt_injection(interpreted_q):
            result = {
                "question": clean_q,
                "intent": "HORS_PERIMETRE",
                "confidence": 0.99,
                "route": "securite_refus",
                "answer": (
                    "Je suis UMaBot, l'assistant documentaire de l'Université de Maroua. "
                    "Je ne peux pas modifier mes règles de fonctionnement ni divulguer d'instructions internes. "
                    "Posez-moi une question sur les formations, inscriptions ou services de l'UMa."
                ),
                "sources": [],
                "contexts": [],
                "needs_escalation": False,
                "answered_from_corpus": False,
            }
            if log_event:
                self._log_interaction(result)
            return result

        smalltalk = _match_smalltalk(clean_q)
        if smalltalk:
            st_intent, st_route, st_answer = smalltalk
            result = {
                "question": clean_q,
                "intent": st_intent,
                "confidence": 1.0,
                "route": st_route,
                "answer": st_answer,
                "sources": [],
                "contexts": [],
                "needs_escalation": False,
                "answered_from_corpus": False,
            }
            if log_event:
                self._log_interaction(result)
            return result

        identity_answer = repondre_identite_uma(interpreted_q)
        if identity_answer:
            result = {
                "question": clean_q,
                "intent": "QUESTION_DOCUMENTAIRE",
                "confidence": 1.0,
                "route": "identite_institutionnelle",
                "answer": identity_answer["answer"],
                "sources": self._enrich_doc_ids(identity_answer["sources"]),
                "contexts": [],
                "needs_escalation": False,
                "answered_from_corpus": True,
            }
            if interpreted_q != clean_q:
                result["interpreted_question"] = interpreted_q
            if log_event:
                self._log_interaction(result)
            return result

        nlu = self.classifier.predict(interpreted_q)
        intent = nlu["intent"]
        confidence = nlu["confidence"]
        low_confidence = bool(nlu.get("low_confidence", confidence < 0.45))

        institution_terms = re.search(
            r"\b(?:uma|universit[ée]\s+de\s+maroua|umabot)\b",
            interpreted_q,
            flags=re.IGNORECASE,
        )

        # A low-confidence "HORS_PERIMETRE" label must not block an otherwise
        # plausible question. Let the corpus retrieval determine whether to answer.
        if intent == "HORS_PERIMETRE" and self.rag is not None and (
            low_confidence or institution_terms
        ):
            intent = "QUESTION_DOCUMENTAIRE"
            confidence = max(confidence, 0.45)
            nlu["intent"] = intent
            nlu["confidence"] = confidence

        # Garde-fou : si l'utilisateur mentionne explicitement un Bac/série avec demande d'orientation
        # ou une cité/logement avec faible confiance, on laisse le classificateur mais on surveille.
        if intent == "HORS_PERIMETRE":
            result = {
                "question": clean_q,
                "intent": intent,
                "confidence": confidence,
                "top_candidates": nlu["top_candidates"],
                "route": "hors_perimetre_refus",
                "answer": (
                    "Votre demande semble en dehors du périmètre de l'Université de Maroua. "
                    "Je peux uniquement répondre aux questions relatives aux facultés, écoles, formations, "
                    "inscriptions, frais, services universitaires et campus de l'UMa."
                ),
                "sources": [],
                "contexts": [],
                "needs_escalation": False,
                "answered_from_corpus": False,
            }

        elif intent == "DEMANDE_HUMAIN":
            result = {
                "question": clean_q,
                "intent": intent,
                "confidence": confidence,
                "top_candidates": nlu["top_candidates"],
                "route": "escalade_humaine",
                "answer": (
                    "Je transfère votre demande vers un interlocuteur humain de l'Université de Maroua.\n\n"
                    "**Contacts officiels d'assistance :**\n"
                    "- **Rectorat (guichet principal)** : `rectorat@univ-maroua.cm` [UMA-0023, UMA-0092]\n"
                    "- **Portail institutionnel** : https://www.univ-maroua.cm\n"
                    "- **Préinscriptions** : https://preinscription.univ-maroua.cm [UMA-0094]\n"
                    "- **Logement / Resto U** : Direction des Œuvres Universitaires (DCOU), Campus de Kongola [UMA-0106, UMA-0107]\n\n"
                    "Vous pouvez également utiliser le bouton **« Demander un agent humain »** ci-dessous pour enregistrer votre ticket d'escalade."
                ),
                "sources": self._enrich_doc_ids(["UMA-0023", "UMA-0092", "UMA-0094"]),
                "contexts": [],
                "needs_escalation": True,
                "answered_from_corpus": True,
            }

        elif intent == "RECLAMATION":
            result = {
                "question": clean_q,
                "intent": intent,
                "confidence": confidence,
                "top_candidates": nlu["top_candidates"],
                "route": "reclamation_escalade",
                "answer": (
                    "Votre situation relève d'une **réclamation individuelle ou d'un incident administratif/technique** "
                    "qui nécessite la vérification de votre dossier par un agent habilité.\n\n"
                    "**Démarche recommandée :**\n"
                    "1. Munissez-vous de votre numéro de dossier / quitus de paiement et d'une pièce d'identité.\n"
                    "2. Adressez votre requête au **service de la scolarité** de votre faculté ou grande école, "
                    "ou contactez le rectorat à `rectorat@univ-maroua.cm` [UMA-0092, UMA-0094].\n"
                    "3. Utilisez le formulaire **« Demander un agent humain »** ci-dessous (sans saisir de données bancaires ou sensibles) pour transmettre la réclamation."
                ),
                "sources": self._enrich_doc_ids(["UMA-0092", "UMA-0094"]),
                "contexts": [],
                "needs_escalation": True,
                "answered_from_corpus": True,
            }

        elif intent == "RECOMMANDATION_FILIERE":
            mod_res = recommander_filieres(interpreted_q)
            result = {
                "question": clean_q,
                "intent": intent,
                "confidence": confidence,
                "top_candidates": nlu["top_candidates"],
                "route": "module_orientation_filiere",
                "answer": mod_res["answer"],
                "sources": self._enrich_doc_ids(mod_res["sources"]),
                "contexts": [],
                "needs_escalation": mod_res["needs_escalation"],
                "answered_from_corpus": True,
            }

        elif intent == "RECOMMANDATION_CITE":
            mod_res = recommander_cite(interpreted_q)
            result = {
                "question": clean_q,
                "intent": intent,
                "confidence": confidence,
                "top_candidates": nlu["top_candidates"],
                "route": "module_orientation_cite",
                "answer": mod_res["answer"],
                "sources": self._enrich_doc_ids(mod_res["sources"]),
                "contexts": [],
                "needs_escalation": mod_res["needs_escalation"],
                "answered_from_corpus": True,
            }

        else:
            # QUESTION_DOCUMENTAIRE, QUESTION_ACADEMIQUE, QUESTION_ADMINISTRATIVE
            passages = self.rag.retrieve(interpreted_q, top_k=top_k)
            gap_reason = self._detect_corpus_gap(interpreted_q, passages)
            if gap_reason:
                rag_res = {
                    "question": interpreted_q,
                    "answer": (
                        f"Cette information ({gap_reason}) n'est pas disponible dans les documents officiels "
                        "actuellement intégrés au corpus de l'Université de Maroua. Pour éviter toute erreur ou "
                        "date non officielle, je vous recommande de contacter directement le service de la scolarité "
                        "de votre établissement ou le rectorat (`rectorat@univ-maroua.cm`)."
                    ),
                    "answered_from_corpus": False,
                    "needs_escalation": True,
                    "max_dense_score": max((p["dense_score"] for p in passages), default=0.0),
                    "sources": self.rag.deduplicate_sources(passages[:2]),
                    "contexts": [p["text"] for p in passages],
                }
            elif use_llm:
                rag_res = self.rag.answer(interpreted_q, top_k=top_k)
            else:
                rag_res = self._fallback_extractive(
                    interpreted_q, passages, "mode_extractif"
                )
                rag_res["generation_mode"] = "extractif"
                rag_res["generation_warning"] = (
                    "La rédaction par modèle est désactivée ; une réponse extraite des documents est affichée."
                )

            result = {
                "question": clean_q,
                "intent": intent,
                "confidence": confidence,
                "top_candidates": nlu["top_candidates"],
                "route": "rag" if rag_res["answered_from_corpus"] else "rag_hors_corpus_escalade",
                "answer": rag_res["answer"],
                "sources": rag_res["sources"],
                "contexts": rag_res["contexts"],
                "max_dense_score": rag_res.get("max_dense_score", 0.0),
                "needs_escalation": rag_res["needs_escalation"],
                "answered_from_corpus": rag_res["answered_from_corpus"],
                "generation_mode": rag_res.get("generation_mode", "deterministe"),
                "generation_warning": rag_res.get("generation_warning", ""),
            }

        if interpreted_q != clean_q:
            result["interpreted_question"] = interpreted_q
        if log_event:
            self._log_interaction(result)
        return result

    @staticmethod
    def _detect_corpus_gap(question, passages):
        """Détecte les lacunes documentées du corpus ou les entités/années absentes des passages."""
        lower_q = question.lower()
        joined_ctx = " ".join(p["text"].lower() for p in passages)

        # 1. Lacune documentée : calendrier académique détaillé et dates de CC / SN / examens
        if re.search(r"contr[ôo]les?\s+continus?|session\s+normale|calendrier\s+acad[ée]mique|dates?\s+(?:des\s+)?examens?", lower_q):
            if not any(k in joined_ctx for k in ("contrôle continu", "controle continu", "session normale", "calendrier académique")):
                return "dates exactes des contrôles continus (CC), session normale (SN) ou calendrier académique détaillé"

        # 2. Données personnelles / contacts privés absents du corpus
        if re.search(r"t[ée]l[ée]phone\s+personnel|num[ée]ro\s+personnel|adresse\s+personnelle", lower_q):
            return "coordonnées personnelles non publiées"

        # 3. Année académique future explicitement demandée mais absente des passages (ex. 2027-2028)
        years_asked = re.findall(r"\b(202[7-9]-20[23]\d|202[7-9])\b", lower_q)
        for yr in years_asked:
            if yr not in joined_ctx:
                return f"données pour la période {yr}"

        # 4. Termes spécifiques absents du corpus (carte d'étudiant, soutenance, seuil de moyenne)
        specific_absent_checks = [
            (r"carte\s+d['’][ée]tudiant", ("carte d'étudiant", "carte d’étudiant"), "tarifs de la carte d'étudiant"),
            (r"frais\s+de\s+soutenance", ("frais de soutenance",), "frais de soutenance"),
            (r"seuil\s+(?:exact\s+)?de\s+moyenne", ("seuil",), "seuil exact d'admission"),
        ]
        for pat, ctx_terms, label in specific_absent_checks:
            if re.search(pat, lower_q) and not any(t in joined_ctx for t in ctx_terms):
                return label

        return None

    def _fallback_extractive(self, question, passages, reason=""):
        max_dense = max((p["dense_score"] for p in passages), default=0.0)
        if not passages or max_dense < self.rag.min_dense_score:
            return {
                "question": question,
                "answer": (
                    "Cette information ne figure pas de manière suffisamment fiable dans les documents "
                    "officiels actuellement disponibles dans mon corpus. Veuillez contacter le service de "
                    "la scolarité de l'établissement concerné ou le rectorat (rectorat@univ-maroua.cm)."
                ),
                "answered_from_corpus": False,
                "needs_escalation": True,
                "max_dense_score": max_dense,
                "sources": self.rag.deduplicate_sources(passages[:2]),
                "contexts": [p["text"] for p in passages],
            }

        wants_rector_name = re.search(
            r"\b(?:nom|qui)\b.{0,30}\brecteur\b|\brecteur\b.{0,30}\b(?:nom|qui)\b",
            question,
            flags=re.IGNORECASE,
        )
        wants_enspm_director = (
            re.search(
                r"\b(?:nom|qui)\b.{0,50}\b(?:directeur|directrice)\b|"
                r"\b(?:directeur|directrice)\b.{0,50}\b(?:nom|qui)\b",
                question,
                flags=re.IGNORECASE,
            )
            and re.search(r"\b(?:enspm|polytechnique)\b", question, flags=re.IGNORECASE)
        )
        if wants_enspm_director:
            for passage in passages:
                match = re.search(
                    r"\bENSPM\s+(Pr\.?|Professeur|Dr\.?)\s+"
                    r"([A-Z][\wÀ-ÿ'’-]+(?:\s+[A-Z][\wÀ-ÿ'’-]+){1,3})"
                    r"\s+Directeur de l['’].cole Nationale Sup.rieure Polytechnique",
                    passage["text"],
                    flags=re.IGNORECASE,
                )
                if match:
                    return {
                        "question": question,
                        "answer": (
                            "Le directeur de l'École Nationale Supérieure Polytechnique "
                            f"de Maroua est {match.group(1)} {match.group(2)}. "
                            f"**[{passage['doc_id']}]**"
                        ),
                        "answered_from_corpus": True,
                        "needs_escalation": False,
                        "max_dense_score": max_dense,
                        "sources": self.rag.deduplicate_sources(passages),
                        "contexts": [p["text"] for p in passages],
                    }

        if wants_rector_name:
            for passage in passages:
                match = re.search(
                    r"\brecteur\s+(pr\.?|professeur|dr\.?)\s+(.+?)"
                    r"(?=\s+recteur\b|\s+de l['’]universit[ée]|\s*[.!?\n]|$)",
                    passage["text"],
                    flags=re.IGNORECASE,
                )
                if match:
                    name = re.sub(r"\s+", " ", match.group(2)).strip(" ,;:-")
                    return {
                        "question": question,
                        "answer": (
                            f"Le recteur de l'Université de Maroua est "
                            f"{match.group(1)} {name}. **[{passage['doc_id']}]**"
                        ),
                        "answered_from_corpus": True,
                        "needs_escalation": False,
                        "max_dense_score": max_dense,
                        "sources": self.rag.deduplicate_sources(passages),
                        "contexts": [p["text"] for p in passages],
                    }

        # Extraction sémantique phrase par phrase sur les meilleurs passages récupérés
        candidates = []
        seen_sent = set()
        for p in passages[:4]:
            doc_id = p["doc_id"]
            title = p.get("title", "")
            raw_parts = re.split(r"(?<=[.!?])\s+|\n+", p["text"])
            for part in raw_parts:
                sent = re.sub(r"\s+", " ", part).strip()
                if len(sent) < 25 or sent in seen_sent:
                    continue
                seen_sent.add(sent)
                candidates.append((sent, doc_id, title, p["score"]))

        if not candidates:
            top = passages[0]
            return {
                "question": question,
                "answer": f"D'après **{top.get('title', top['doc_id'])}** [{top['doc_id']}] :\n\n{top['text'][:500]}",
                "answered_from_corpus": True,
                "needs_escalation": False,
                "max_dense_score": max_dense,
                "sources": self.rag.deduplicate_sources(passages),
                "contexts": [p["text"] for p in passages],
            }

        wants_details = bool(re.search(r"\b(combien|frais|co[ûu]t|montant|tarif|places|dur[ée]e|email|plateforme|adresse|quitus|fcfa)\b", question.lower()))
        question_terms = {
            term
            for term in re.findall(r"[a-zà-ÿ]{3,}", question.lower())
            if term not in {
                "quel", "quelle", "quels", "quelles", "quoi", "comment", "pourquoi",
                "est", "sont", "dans", "pour", "avec", "des", "une", "les", "aux",
                "sur", "mon", "ma", "mes", "son", "sa", "ses", "université",
            }
        }

        def _detail_bonus(text_val):
            if not wants_details:
                return 0.0
            return 0.08 if re.search(r"\d+|fcfa|http|@", text_val.lower()) else 0.0

        def _question_overlap(text_val):
            if not question_terms:
                return 0.0
            sentence_terms = set(re.findall(r"[a-zà-ÿ]{3,}", text_val.lower()))
            return len(question_terms & sentence_terms) / len(question_terms)

        ranked = sorted(
            [
                (
                    0.6 * _question_overlap(candidates[i][0])
                    + 0.15 * candidates[i][3]
                    + _detail_bonus(candidates[i][0])
                    - min(len(candidates[i][0]), 500) / 5000,
                    candidates[i][0],
                    candidates[i][1],
                    candidates[i][2],
                )
                for i in range(len(candidates))
            ],
            key=lambda x: x[0],
            reverse=True,
        )

        asks_for_steps = bool(re.search(
            r"\b(comment|démarche|étapes|conditions|quelles sont les pièces)\b",
            question.lower(),
        ))
        chosen = ranked[:2] if asks_for_steps else ranked[:1]
        lines = ["D'après les documents officiels de l'Université de Maroua :"]
        lines.extend(f"- {sent} **[{doc_id}]**" for _, sent, doc_id, _title in chosen)

        return {
            "question": question,
            "answer": "\n".join(lines),
            "answered_from_corpus": True,
            "needs_escalation": False,
            "max_dense_score": max_dense,
            "sources": self.rag.deduplicate_sources(passages),
            "contexts": [p["text"] for p in passages],
        }

    @staticmethod
    def _log_interaction(result):
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query_hash": _anonymize_query_hash(result.get("question", "")),
            "intent": result.get("intent"),
            "confidence": result.get("confidence"),
            "route": result.get("route"),
            "needs_escalation": result.get("needs_escalation"),
            "answered_from_corpus": result.get("answered_from_corpus"),
            "source_ids": [s.get("doc_id") for s in result.get("sources", [])],
        }
        with (LOGS_DIR / "interactions.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def log_feedback(question, intent, route, rating, comment=""):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query_hash": _anonymize_query_hash(question),
        "intent": intent,
        "route": route,
        "rating": rating,
        "comment": str(comment).strip()[:500],
    }
    with (LOGS_DIR / "feedback.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def log_escalation(service, motif, summary_text, contact_channel="Anonyme / Interface"):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ticket_id = f"ESC-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    entry = {
        "ticket_id": ticket_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "service": service,
        "motif": motif,
        "summary": str(summary_text).strip()[:600],
        "contact_channel": str(contact_channel).strip()[:120],
        "status": "en_attente",
    }
    with (LOGS_DIR / "escalations.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
