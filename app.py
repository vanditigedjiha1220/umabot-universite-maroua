"""
UMaBot - Interface Web Streamlit
Chatbot d'assistance documentaire de l'Université de Maroua (Cameroun)

Lancement :
    venv\\Scripts\\streamlit.exe run app.py
"""

import json
import os
from pathlib import Path
import time

import pandas as pd
import streamlit as st

from baseline_rules import RuleBasedBaseline
from modules_specialises import (
    ESTABLISHMENT_CAMPUS,
    recommander_cite,
    recommander_filieres,
)
from rag_engine import DEFAULT_LLM_MODEL
from umabot_pipeline import (
    UMaBotPipeline,
    enrich_doc_ids,
    log_escalation,
    log_feedback,
    load_manifest_lookup,
)


PROJECT = Path(__file__).resolve().parent
DATA_DIR = PROJECT / "data"
METADATA_DIR = DATA_DIR / "metadata"
MODEL_DIR = PROJECT / "models" / "intent_classifier_lite"
LOGS_DIR = PROJECT / "logs"


st.set_page_config(
    page_title="Assistant universitaire — Université de Maroua",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
.uma-banner {
    background: #0b3d2e;
    color: #ffffff;
    padding: 1rem 1.35rem;
    border-radius: 8px;
    margin-bottom: 1rem;
    border-bottom: 3px solid #d6a72c;
}
.uma-banner h1 {
    margin: 0;
    font-size: 1.55rem;
    color: #ffffff;
    font-weight: 600;
}
.uma-banner p {
    margin: 0.25rem 0 0 0;
    font-size: 0.9rem;
    color: #edf5f1;
}
.badge-row {
    display: none;
}
.badge {
    display: none;
}
.badge-warn {
    display: none;
}
.source-card {
    padding: 0.5rem 0.75rem;
    border-radius: 6px;
    border: 1px solid #dde5e1;
    background-color: #fafbfa;
    margin-bottom: 0.4rem;
}
div[data-testid="stSidebar"] {
    border-right: 1px solid #dde5e1;
}
div[data-testid="stChatMessage"] {
    border-bottom: 1px solid #edf1ef;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement du service d'information...")
def get_pipeline(api_key="", llm_model=DEFAULT_LLM_MODEL):
    return UMaBotPipeline(
        load_rag=True,
        load_classifier=True,
        classifier_backend="compact",
        llm_provider="auto",
        llm_model=llm_model,
        llm_api_key=api_key,
    )


@st.cache_resource
def get_baseline():
    return RuleBasedBaseline()


@st.cache_data
def get_manifest():
    return load_manifest_lookup()


def get_llm_config():
    api_key = os.environ.get("GEMINI_API_KEY", "")
    model = os.environ.get("GEMINI_MODEL", DEFAULT_LLM_MODEL)
    try:
        api_key = api_key or str(st.secrets.get("GEMINI_API_KEY", ""))
        model = str(st.secrets.get("GEMINI_MODEL", model))
    except FileNotFoundError:
        pass
    model = os.environ.get("GEMINI_MODEL", model)
    return {"api_key": api_key, "model": model}


def load_json_safe(path):
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources officielles citées ({len(sources)})", expanded=False):
        for src in sources:
            doc_id = src.get("doc_id", "N/A")
            title = src.get("title", "Document officiel")
            cat = src.get("category", "")
            url = src.get("url", "")
            score = src.get("score", None)
            score_txt = f" • Pertinence : `{score:.3f}`" if isinstance(score, (int, float)) else ""
            link_md = f"[Consulter la source]({url})" if url else ""
            st.markdown(
                f"**[{doc_id}]** {title}  \n"
                f"<small>Catégorie : `{cat}`{score_txt} {('• ' + link_md) if link_md else ''}</small>",
                unsafe_allow_html=True,
            )


def render_contexts(contexts):
    if not contexts:
        return
    with st.expander(f" Extraits documentaires utilisés ({len(contexts)} passages)", expanded=False):
        for idx, ctx in enumerate(contexts, start=1):
            st.markdown(f"**Passage {idx}**")
            st.text(ctx[:900] + ("..." if len(ctx) > 900 else ""))


WELCOME_MESSAGE = {
    "role": "assistant",
    "content": (
        "Bonjour. Bienvenue sur le service d’information de l’**Université de Maroua**.\n\n"
        "Je peux vous aider sur :\n"
        "- Les **établissements, formations, conditions d’admission et concours**\n"
        "- Les **préinscriptions, frais de scolarité et visites médicales**\n"
        "- L’**orientation de filière** selon votre série de Baccalauréat\n"
        "- Les **cités universitaires** et services de campus\n\n"
        "Les réponses sont fondées sur les documents officiels disponibles."
    ),
    "meta": None,
}

ESCALATION_SERVICES = [
    "Rectorat — Guichet central (rectorat@univ-maroua.cm)",
    "Scolarité — Faculté des Sciences (FS)",
    "Scolarité — FALSH",
    "Scolarité — FSEG",
    "Scolarité — FSJP",
    "Scolarité — ENS Maroua",
    "Scolarité — ENSPM (Sékandé / Kousséri)",
    "Scolarité — ENSMIP (Kaélé)",
    "Direction des Œuvres Universitaires (DCOU — Cités & Resto U)",
    "Centre Médico-Social (CMS — Visite médicale)",
]

ESCALATION_MOTIFS = [
    "Information absente du corpus documentaire",
    "Réclamation / Problème de préinscription ou quitus",
    "Orientation académique personnalisée",
    "Demande de logement en cité universitaire",
    "Autre demande nécessitant un agent humain",
]


def load_jsonl_safe(path, limit=20):
    p = Path(path)
    if not p.exists():
        return []
    lines = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[-limit:][::-1]


def init_session():
    if "messages" not in st.session_state or not st.session_state.messages:
        st.session_state.messages = [dict(WELCOME_MESSAGE)]
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "compare_mode" not in st.session_state:
        st.session_state.compare_mode = False


def handle_user_query(question, pipeline, baseline, use_llm, top_k, compare_baseline):
    st.session_state.messages.append({"role": "user", "content": question, "meta": None})
    with st.spinner("Correction de la question et recherche dans les documents officiels..."):
        t0 = time.perf_counter()
        res = pipeline.answer(question, top_k=top_k, use_llm=use_llm, log_event=True)
        res["latency_s"] = round(time.perf_counter() - t0, 2)
        base_res = baseline.answer(question) if compare_baseline else None

    st.session_state.messages.append({
        "role": "assistant",
        "content": res["answer"],
        "meta": res,
        "baseline": base_res,
    })


def main():
    init_session()

    st.markdown(
        """
        <div class="uma-banner">
            <h1>Université de Maroua — Assistance aux usagers</h1>
            <p>Information sur les formations, inscriptions, services et établissements</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    llm_config = get_llm_config()

    with st.sidebar:
        st.header("Options")
        use_llm = st.toggle(
            "Réponse reformulée",
            value=True,
            help=(
                "Le modèle disponible reformule les informations des sources. "
                "S'il est indisponible, une réponse directe fondée sur les passages pertinents est utilisée."
            ),
        )
        if not use_llm:
            st.info("Réponses directes fondées sur les documents")

        top_k = st.slider("Nombre de sources consultées", min_value=3, max_value=8, value=5)
        compare_baseline = st.checkbox(
            "Afficher une comparaison technique",
            value=False,
            help="Réservé à l’évaluation technique du projet.",
        )

        if st.button("Nouvelle conversation", width="stretch"):
            st.session_state.messages = [dict(WELCOME_MESSAGE)]
            st.rerun()

        st.divider()
        st.subheader("Exemples")
        quick_examples = [
            "Quel décret a créé l'Université de Maroua ?",
            "Quels sont les frais de scolarité à la FALSH ?",
            "J'ai un Bac D, quelles filières choisir ?",
            "Où me loger si je suis admis à l'ENSMIP à Kaélé ?",
            "Quelles sont les dates des contrôles continus (CC) ?",
            "Mon paiement n'est pas validé sur la plateforme.",
            "Je veux parler à un agent humain.",
            "Quels événements culturels se déroulent à l'université ?",
        ]
        for ex_idx, ex in enumerate(quick_examples):
            if st.button(ex, key=f"ex_{ex_idx}", width="stretch"):
                st.session_state.pending_question = ex

        st.divider()
        st.caption(
            "**Confidentialité** : ne saisissez ni mot de passe ni donnée bancaire."
        )

    tab_chat, tab_orient, tab_eval, tab_human = st.tabs([
        "Assistant",
        "Orientation",
        "Informations du projet",
        "Contact humain",
    ])

    # =========================================================================
    # ONGLET 1 : CHAT PRINCIPAL
    # =========================================================================
    with tab_chat:
        for idx, msg in enumerate(st.session_state.messages):
            avatar = "🏛️" if msg["role"] == "assistant" else "🙂"
            with st.chat_message(msg["role"], avatar=avatar):
                meta = msg.get("meta")
                st.markdown(msg["content"])

                if meta:
                    interpreted_question = meta.get("interpreted_question")
                    if interpreted_question:
                        st.caption(f"Question comprise comme : {interpreted_question}")
                    if meta.get("generation_warning"):
                        st.warning(meta["generation_warning"])
                    render_sources(meta.get("sources", []))
                    render_contexts(meta.get("contexts", []))

                    if msg.get("baseline"):
                        b = msg["baseline"]
                        with st.expander("Comparaison technique", expanded=False):
                            st.caption("Réponse obtenue avec la méthode classique du projet.")
                            st.write(b["answer"])

                    col_fb1, col_fb2, col_fb3 = st.columns([1.1, 1.8, 2.2])
                    with col_fb1:
                        if st.button("👍 Utile", key=f"up_{idx}"):
                            log_feedback(meta.get("question", ""), meta.get("intent", ""), meta.get("route", ""), "positif")
                            st.toast("Merci pour votre retour positif !")
                    with col_fb2:
                        with st.popover("🚩 Signaler une réponse insuffisante"):
                            fb_comment = st.text_input(
                                "Précisez le problème (optionnel)",
                                key=f"fb_txt_{idx}",
                                placeholder="Ex. information manquante, imprécision...",
                            )
                            if st.button("Envoyer le signalement", key=f"fb_send_{idx}"):
                                log_feedback(
                                    meta.get("question", ""),
                                    meta.get("intent", ""),
                                    meta.get("route", ""),
                                    "insuffisant",
                                    comment=fb_comment,
                                )
                                st.success("Signalement enregistré dans logs/feedback.jsonl.")
                    with col_fb3:
                        if meta.get("needs_escalation"):
                            with st.popover("🧑 Demander un agent humain"):
                                esc_service = st.selectbox(
                                    "Service destinataire",
                                    ESCALATION_SERVICES,
                                    key=f"inline_esc_srv_{idx}",
                                )
                                esc_motif = st.selectbox(
                                    "Motif",
                                    ESCALATION_MOTIFS,
                                    key=f"inline_esc_motif_{idx}",
                                )
                                esc_summary = st.text_area(
                                    "Résumé de votre besoin",
                                    value=meta.get("question", ""),
                                    height=80,
                                    key=f"inline_esc_sum_{idx}",
                                )
                                esc_contact = st.text_input(
                                    "Contact souhaité (optionnel)",
                                    key=f"inline_esc_contact_{idx}",
                                    placeholder="etudiant@exemple.cm",
                                )
                                if st.button("📩 Envoyer la demande", key=f"inline_esc_send_{idx}"):
                                    if len(esc_summary.strip()) < 10:
                                        st.error("Veuillez décrire votre demande en au moins 10 caractères.")
                                    else:
                                        ticket = log_escalation(
                                            service=esc_service,
                                            motif=esc_motif,
                                            summary_text=esc_summary,
                                            contact_channel=esc_contact or "Chat UMaBot (inline)",
                                        )
                                        st.success(f"Ticket **{ticket['ticket_id']}** enregistré !")

                    if meta.get("needs_escalation"):
                        st.info(
                            "Cette requête nécessite ou peut bénéficier d'un suivi humain. "
                            "Utilisez **🧑 Demander un agent humain** ci-dessus, l'onglet **🧑‍💼 Escalade humaine**, "
                            "ou contactez `rectorat@univ-maroua.cm`."
                        )

        user_input = st.chat_input("Posez votre question sur l'Université de Maroua...")
        query_to_run = user_input or st.session_state.pending_question
        if query_to_run:
            st.session_state.pending_question = None
            pipeline = get_pipeline(
                llm_config["api_key"], llm_config["model"]
            )
            baseline = get_baseline() if compare_baseline else None
            handle_user_query(query_to_run, pipeline, baseline, use_llm, top_k, compare_baseline)
            st.rerun()

    # =========================================================================
    # ONGLET 2 : ORIENTATION & CITES UNIVERSITAIRES
    # =========================================================================
    with tab_orient:
        st.subheader("Orientation des étudiants")
        col_f, col_c = st.columns(2)

        with col_f:
            st.markdown("### 1. Recommandation de filières par série de Baccalauréat")
            serie_choice = st.selectbox(
                "Sélectionnez votre série ou diplôme :",
                [
                    "Baccalauréat C",
                    "Baccalauréat D",
                    "Baccalauréat E",
                    "Baccalauréat TI",
                    "Baccalauréat A / A4",
                    "Baccalauréat Technique Tertiaire (ACA, ACC, CG)",
                    "Baccalauréat Technique Industriel (F1, F2)",
                    "BEPC / CAP (sans Baccalauréat)",
                ],
            )
            prompt_map = {
                "Baccalauréat C": "J'ai un Bac C",
                "Baccalauréat D": "J'ai un Bac D",
                "Baccalauréat E": "J'ai un Bac E",
                "Baccalauréat TI": "J'ai un Bac TI",
                "Baccalauréat A / A4": "J'ai un Bac A4",
                "Baccalauréat Technique Tertiaire (ACA, ACC, CG)": "J'ai un Bac ACA",
                "Baccalauréat Technique Industriel (F1, F2)": "J'ai un Bac F1",
                "BEPC / CAP (sans Baccalauréat)": "J'ai un BEPC",
            }
            res_fil = recommander_filieres(prompt_map[serie_choice])
            st.markdown(res_fil["answer"])
            render_sources(enrich_doc_ids(res_fil["sources"], get_manifest()))

        with col_c:
            st.markdown("### 2. Orientation logement & cité universitaire selon l'établissement")
            est_choice = st.selectbox(
                "Sélectionnez votre établissement d'affectation :",
                list(ESTABLISHMENT_CAMPUS.keys()),
                format_func=lambda code: f"{code} — {ESTABLISHMENT_CAMPUS[code]['nom']}",
            )
            res_cite = recommander_cite(f"Où me loger pour étudier à {est_choice} ?")
            st.markdown(res_cite["answer"])
            render_sources(enrich_doc_ids(res_cite["sources"], get_manifest()))

    # =========================================================================
    # ONGLET 3 : EVALUATION & COMPARAISON SCIENTIFIQUE
    # =========================================================================
    with tab_eval:
        st.subheader("Informations techniques et évaluation")

        clf_metrics = load_json_safe(MODEL_DIR / "eval_metrics.json")
        cmp_summary = load_json_safe(METADATA_DIR / "comparison_30_summary.json")
        e50_summary = load_json_safe(METADATA_DIR / "eval_50_summary.json")
        rob_summary = load_json_safe(METADATA_DIR / "robustness_summary.json")
        val_summary = load_json_safe(METADATA_DIR / "validation_summary.json")
        chk_summary = load_json_safe(METADATA_DIR / "chunking_summary.json")

        c1, c2, c3, c4 = st.columns(4)
        if val_summary:
            c1.metric("Documents validés", f"{val_summary['valides']} / {val_summary['total_documents']}", f"{val_summary['exclus']} exclus")
        if chk_summary:
            c2.metric("Chunks FAISS indexés", chk_summary["chunks_crees"], "intfloat/multilingual-e5-small")
        if clf_metrics:
            c3.metric("Classificateur Intentions", f"{clf_metrics['accuracy']:.1%}", f"Macro-F1 : {clf_metrics['macro_f1']:.1%}")
        if rob_summary:
            c4.metric("Tests de robustesse", f"{rob_summary['pass_rate']:.1%}", f"{rob_summary['passed_tests']}/{rob_summary['total_tests']} réussis")

        st.divider()

        if cmp_summary:
            st.markdown("### Comparaison : Architecture Moderne (Transformer + RAG) vs Baseline Règles (30 questions)")
            mod = cmp_summary["modern_architecture"]
            bas = cmp_summary["baseline_rules"]
            comp_table = pd.DataFrame([
                {
                    "Critère": "Précision reconnaissance d'intentions",
                    "UMaBot Moderne (Transformer + RAG)": f"{mod['intent_accuracy']:.1%}",
                    "Baseline Règles (type Rasa)": f"{bas['intent_accuracy']:.1%}",
                },
                {
                    "Critère": "Couverture des informations clés attendues",
                    "UMaBot Moderne (Transformer + RAG)": f"{mod['avg_key_terms_coverage']:.1%}",
                    "Baseline Règles (type Rasa)": f"{bas['avg_key_terms_coverage']:.1%}",
                },
                {
                    "Critère": "Précision décision d'escalade",
                    "UMaBot Moderne (Transformer + RAG)": f"{mod['escalation_accuracy']:.1%}",
                    "Baseline Règles (type Rasa)": f"{bas['escalation_accuracy']:.1%}",
                },
                {
                    "Critère": "Taux de réponses avec sources citées",
                    "UMaBot Moderne (Transformer + RAG)": f"{mod['citation_rate']:.1%}",
                    "Baseline Règles (type Rasa)": f"{bas['citation_rate']:.1%}",
                },
                {
                    "Critère": "Latence moyenne par requête",
                    "UMaBot Moderne (Transformer + RAG)": f"{mod['avg_latency_s']:.2f} s",
                    "Baseline Règles (type Rasa)": f"{bas['avg_latency_s']:.4f} s",
                },
            ])
            st.dataframe(comp_table, hide_index=True, width="stretch")

            chart_df = pd.DataFrame({
                "UMaBot Moderne (%)": [
                    round(mod["intent_accuracy"] * 100, 1),
                    round(mod["avg_key_terms_coverage"] * 100, 1),
                    round(mod["escalation_accuracy"] * 100, 1),
                    round(mod["citation_rate"] * 100, 1),
                ],
                "Baseline Règles (%)": [
                    round(bas["intent_accuracy"] * 100, 1),
                    round(bas["avg_key_terms_coverage"] * 100, 1),
                    round(bas["escalation_accuracy"] * 100, 1),
                    round(bas["citation_rate"] * 100, 1),
                ],
            }, index=[
                "Intentions",
                "Couverture infos clés",
                "Décision escalade",
                "Sources citées",
            ])
            st.bar_chart(chart_df)

            cmp_csv = METADATA_DIR / "comparison_30_results.csv"
            if cmp_csv.exists():
                with st.expander("Voir le détail des 30 questions comparatives"):
                    st.dataframe(pd.read_csv(cmp_csv), hide_index=True, width="stretch")

        if e50_summary:
            st.markdown("### 🧪 Métriques RAGAS & Escalade sur 50 questions de référence")
            ragas = e50_summary["ragas_metrics"]
            esc = e50_summary["escalation_metrics"]
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Faithfulness", f"{ragas['faithfulness']:.3f}")
            r2.metric("Answer Relevancy", f"{ragas['answer_relevancy']:.3f}")
            r3.metric("Context Precision", f"{ragas['context_precision']:.3f}")
            r4.metric("Context Recall", f"{ragas['context_recall']:.3f}")

            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Taux d'escalade correct", f"{esc['escalation_accuracy']:.1%}")
            e2.metric("Escalades injustifiées", esc["unjustified_escalations_count"])
            e3.metric("Demandes humaines manquées", esc["missed_human_requests_count"])
            e4.metric("Questions sans réponse signalées", f"{esc['unanswered_correctly_signaled_rate']:.1%}")

            e50_csv = METADATA_DIR / "eval_50_results.csv"
            if e50_csv.exists():
                with st.expander("Voir le détail des 50 questions de référence"):
                    st.dataframe(pd.read_csv(e50_csv), hide_index=True, width="stretch")

        if rob_summary:
            st.markdown("###  Tests de robustesse (16 scénarios, 8 catégories)")
            rob_df = pd.DataFrame([
                {"Catégorie de robustesse": k, "Taux de réussite": f"{v:.0%}"}
                for k, v in rob_summary["by_category"].items()
            ])
            st.dataframe(rob_df, hide_index=True, width="stretch")

            rob_csv = METADATA_DIR / "robustness_results.csv"
            if rob_csv.exists():
                with st.expander("Voir le détail des 16 tests de robustesse"):
                    st.dataframe(pd.read_csv(rob_csv), hide_index=True, width="stretch")

        interactions = load_jsonl_safe(LOGS_DIR / "interactions.jsonl", limit=20)
        feedbacks = load_jsonl_safe(LOGS_DIR / "feedback.jsonl", limit=20)
        if interactions or feedbacks:
            with st.expander(" Activité récente & retours utilisateurs (logs anonymisés RGPD)"):
                if interactions:
                    st.markdown("**Dernières interactions anonymisées (`logs/interactions.jsonl`)**")
                    st.dataframe(pd.DataFrame(interactions), hide_index=True, width="stretch")
                if feedbacks:
                    st.markdown("**Derniers retours utilisateurs (`logs/feedback.jsonl`)**")
                    st.dataframe(pd.DataFrame(feedbacks), hide_index=True, width="stretch")

        st.markdown("### ⚖️ Éthique, RGPD et limites documentées du corpus")
        st.info(
            "- **Minimisation des données (RGPD)** : 6 PDF nominatifs de résultats d'admis ont été exclus lors de la validation (`UMA-0099` à `UMA-0105`). Les logs anonymisent les requêtes par hachage SHA-256.\n"
            "- **Prévention des hallucinations** : un seuil de similarité dense (`min_dense_score = 0.72`) bloque la génération lorsque l'information est absente du corpus.\n"
            "- **Lacunes connues du corpus officiel** : dates exactes de Contrôles Continus (CC) et Session Normale (SN), listes de cités privées / loyers, et barèmes de scolarité non publiés sur les pages officielles."
        )

    # =========================================================================
    # ONGLET 4 : ESCALADE HUMAINE
    # =========================================================================
    with tab_human:
        st.subheader("Demander l’intervention d’un interlocuteur")
        st.write(
            "Si UMaBot n'a pas pu répondre de manière satisfaisante ou si votre situation concerne "
            "un dossier individuel (réclamation, paiement, note manquante, logement), créez un ticket d'escalade ci-dessous."
        )

        with st.form("escalation_form", clear_on_submit=True):
            service = st.selectbox("Service destinataire :", ESCALATION_SERVICES)
            motif = st.selectbox("Nature de la demande :", ESCALATION_MOTIFS)
            summary_text = st.text_area(
                "Résumé de votre besoin (évitez de saisir des mots de passe ou données bancaires) :",
                height=110,
                placeholder="Décrivez brièvement votre question ou blocage...",
            )
            contact_channel = st.text_input(
                "Moyen de contact souhaité (optionnel, ex. email universitaire) :",
                placeholder="etudiant@exemple.cm (facultatif)",
            )
            submitted = st.form_submit_button("📩 Transmettre la demande d'escalade")

        if submitted:
            if len(summary_text.strip()) < 10:
                st.error("Veuillez décrire votre demande en au moins 10 caractères.")
            else:
                ticket = log_escalation(
                    service=service,
                    motif=motif,
                    summary_text=summary_text,
                    contact_channel=contact_channel or "Interface Streamlit",
                )
                st.success(f"Ticket d'escalade **{ticket['ticket_id']}** enregistré dans `logs/escalations.jsonl` !")

        recent_escalations = load_jsonl_safe(LOGS_DIR / "escalations.jsonl", limit=10)
        if recent_escalations:
            st.markdown("#### Historique récent des tickets d'escalade")
            st.dataframe(pd.DataFrame(recent_escalations), hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
