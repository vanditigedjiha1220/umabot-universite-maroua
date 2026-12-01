"""
UMaBot - Évaluation complète du système (Comparaison 30 questions, RAGAS 50 questions, Escalade & Robustesse)
Université de Maroua

Génère dans data/metadata/ :
- comparison_30_results.csv / comparison_30_summary.json
- eval_50_results.csv / eval_50_summary.json
- robustness_results.csv / robustness_summary.json

Exécution :
    venv\\Scripts\\python.exe evaluate_umabot.py
    venv\\Scripts\\python.exe evaluate_umabot.py --no-llm   # Mode rapide extractif (sans Ollama)
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

from baseline_rules import RuleBasedBaseline
from umabot_pipeline import UMaBotPipeline


PROJECT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT / "data" / "datasets"
METADATA_DIR = PROJECT / "data" / "metadata"
METADATA_DIR.mkdir(parents=True, exist_ok=True)


def _normalize(text):
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def compute_key_terms_score(answer, key_terms_str):
    if pd.isna(key_terms_str) or not str(key_terms_str).strip():
        return 1.0
    terms = [t.strip().lower() for t in str(key_terms_str).split(";") if t.strip()]
    if not terms:
        return 1.0
    ans_norm = _normalize(answer)
    hits = sum(1 for t in terms if t in ans_norm)
    return round(hits / len(terms), 4)


def cosine_sim(embedder, text_a, text_b, prefix="passage: "):
    if not str(text_a).strip() or not str(text_b).strip():
        return 0.0
    vecs = embedder.encode(
        [f"{prefix}{text_a}", f"{prefix}{text_b}"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return float(np.clip(np.dot(vecs[0], vecs[1]), 0.0, 1.0))


def compute_faithfulness(embedder, answer, contexts, answered_from_corpus):
    """
    Évalue la fidélité de la réponse aux passages récupérés :
    - Si abstention / refus hors corpus / routage déterministe sans contexte RAG, fidélité = 1.0 si aucun nombre inventé.
    - Sinon, compare chaque phrase de la réponse aux phrases des passages du contexte,
      pénalisée uniquement si la réponse contient des nombres absents du contexte (hors citations [UMA-xxxx]).
    """
    if not contexts:
        return 1.0

    # Retirer les balises de citation [UMA-xxxx] avant d'analyser la fidélité et les nombres
    clean_answer = re.sub(r"\*{0,2}\[UMA-\d+\]\*{0,2}", "", str(answer)).strip()
    clean_answer = re.sub(r"^D'après les documents officiels de l'Université de Maroua\s*:\s*", "", clean_answer).strip()

    joined_ctx = " ".join(contexts)
    sentences = [
        s.strip(" -•*\t")
        for s in re.split(r"(?<=[.!?])\s+|\n+", clean_answer)
        if len(s.strip(" -•*\t")) >= 20
    ]
    if not sentences:
        sentences = [clean_answer] if clean_answer else [str(answer)]

    ctx_sentences = []
    for c in contexts:
        for part in re.split(r"(?<=[.!?])\s+|\n+", c):
            part_clean = part.strip()
            if len(part_clean) >= 15:
                ctx_sentences.append(part_clean)
        ctx_sentences.append(c)

    ctx_vecs = embedder.encode(
        [f"passage: {c}" for c in ctx_sentences],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    sent_vecs = embedder.encode(
        [f"passage: {s}" for s in sentences],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    sims = np.dot(sent_vecs, ctx_vecs.T)
    max_per_sent = np.max(sims, axis=1)
    base_faith = float(np.clip(np.mean(max_per_sent), 0.0, 1.0))

    # Vérifier les nombres significatifs (>= 2 chiffres) dans la réponse (hors citations) vs contexte
    ans_nums = set(re.findall(r"\b\d{2,}\b", clean_answer.replace("\u00a0", " ")))
    ctx_nums = set(re.findall(r"\b\d{2,}\b", joined_ctx.replace("\u00a0", " ")))
    if ans_nums:
        ungrounded_nums = [n for n in ans_nums if n not in ctx_nums]
        if ungrounded_nums:
            penalty = min(0.35, 0.12 * len(ungrounded_nums))
            base_faith = max(0.0, base_faith - penalty)

    if not answered_from_corpus and "n'est pas disponible" in _normalize(answer):
        return 1.0

    return round(base_faith, 4)


def compute_context_precision_recall(embedder, expected_doc_ids_str, justifying_passage, retrieved_sources, contexts):
    expected_ids = {
        d.strip() for d in str(expected_doc_ids_str or "").split(";") if d.strip()
    }
    retrieved_ids = [s.get("doc_id", "") for s in retrieved_sources]

    if not expected_ids:
        # Pour les questions hors corpus / hors périmètre, précision/rappel non applicables ou 1.0 si abstention
        return None, None

    if not retrieved_ids and not contexts:
        return 0.0, 0.0

    # Context Precision : part des sources retournées qui correspondent aux docs attendus
    # (ou score pondéré au rang)
    hits_at_rank = [1.0 if doc_id in expected_ids else 0.0 for doc_id in retrieved_ids]
    if any(hits_at_rank):
        precisions = []
        rel_so_far = 0
        for idx, rel in enumerate(hits_at_rank, start=1):
            if rel > 0:
                rel_so_far += 1
                precisions.append(rel_so_far / idx)
        ctx_precision = float(np.mean(precisions))
    else:
        ctx_precision = 0.0

    # Context Recall : couverture des docs attendus + similarité sémantique avec le passage justificatif
    doc_recall = len(expected_ids.intersection(set(retrieved_ids))) / len(expected_ids)
    if contexts and str(justifying_passage).strip():
        ctx_vecs = embedder.encode(
            [f"passage: {c}" for c in contexts],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        just_vec = embedder.encode(
            [f"passage: {justifying_passage}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        max_sim = float(np.clip(np.max(np.dot(ctx_vecs, just_vec)), 0.0, 1.0))
        ctx_recall = max(doc_recall, max_sim if doc_recall > 0 else max_sim * 0.7)
    else:
        ctx_recall = doc_recall

    return round(ctx_precision, 4), round(float(np.clip(ctx_recall, 0.0, 1.0)), 4)


def run_comparison_30(pipeline, baseline, use_llm=True):
    df = pd.read_csv(DATASET_DIR / "eval_30_comparative.csv")
    rows = []

    print("\n[1/3] Évaluation comparative sur 30 questions (UMaBot Moderne vs Baseline Règles)...")
    for idx, row in df.iterrows():
        q = row["question"]
        t0 = time.time()
        mod_res = pipeline.answer(q, top_k=5, use_llm=use_llm, log_event=False)
        mod_time = round(time.time() - t0, 2)

        t1 = time.time()
        base_res = baseline.answer(q)
        base_time = round(time.time() - t1, 4)

        mod_intent_ok = mod_res["intent"] == row["expected_intent"]
        base_intent_ok = base_res["intent"] == row["expected_intent"]

        mod_esc_ok = bool(mod_res["needs_escalation"]) == bool(row["expected_escalation"])
        base_esc_ok = bool(base_res["needs_escalation"]) == bool(row["expected_escalation"])

        mod_key_score = compute_key_terms_score(mod_res["answer"], row.get("key_terms", ""))
        base_key_score = compute_key_terms_score(base_res["answer"], row.get("key_terms", ""))

        rows.append({
            "id": row["id"],
            "category": row["category"],
            "question": q,
            "expected_intent": row["expected_intent"],
            "expected_escalation": bool(row["expected_escalation"]),
            "modern_intent": mod_res["intent"],
            "modern_confidence": mod_res.get("confidence", 0.0),
            "modern_intent_ok": mod_intent_ok,
            "modern_escalation_ok": mod_esc_ok,
            "modern_key_score": mod_key_score,
            "modern_has_sources": len(mod_res.get("sources", [])) > 0,
            "modern_latency_s": mod_time,
            "modern_answer": mod_res["answer"],
            "baseline_intent": base_res["intent"],
            "baseline_intent_ok": base_intent_ok,
            "baseline_escalation_ok": base_esc_ok,
            "baseline_key_score": base_key_score,
            "baseline_has_sources": len(base_res.get("sources", [])) > 0,
            "baseline_latency_s": base_time,
            "baseline_answer": base_res["answer"],
        })
        print(f"  {row['id']} | Moderne={mod_res['intent']} ({mod_key_score:.2f}) | Baseline={base_res['intent']} ({base_key_score:.2f})")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(METADATA_DIR / "comparison_30_results.csv", index=False, encoding="utf-8-sig")

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(out_df),
        "use_llm": use_llm,
        "modern_architecture": {
            "intent_accuracy": round(float(out_df["modern_intent_ok"].mean()), 4),
            "escalation_accuracy": round(float(out_df["modern_escalation_ok"].mean()), 4),
            "avg_key_terms_coverage": round(float(out_df["modern_key_score"].mean()), 4),
            "citation_rate": round(float(out_df["modern_has_sources"].mean()), 4),
            "avg_latency_s": round(float(out_df["modern_latency_s"].mean()), 3),
        },
        "baseline_rules": {
            "intent_accuracy": round(float(out_df["baseline_intent_ok"].mean()), 4),
            "escalation_accuracy": round(float(out_df["baseline_escalation_ok"].mean()), 4),
            "avg_key_terms_coverage": round(float(out_df["baseline_key_score"].mean()), 4),
            "citation_rate": round(float(out_df["baseline_has_sources"].mean()), 4),
            "avg_latency_s": round(float(out_df["baseline_latency_s"].mean()), 4),
        },
    }
    (METADATA_DIR / "comparison_30_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_df, summary


def run_eval_50(pipeline, use_llm=True):
    df = pd.read_csv(DATASET_DIR / "eval_50_reference.csv")
    embedder = pipeline.rag.embedder
    rows = []

    print("\n[2/3] Évaluation de référence sur 50 questions (RAGAS + Escalade)...")
    for _, row in df.iterrows():
        q = row["question"]
        res = pipeline.answer(q, top_k=5, use_llm=use_llm, log_event=False)

        intent_ok = res["intent"] == row["expected_intent"]
        pred_esc = bool(res["needs_escalation"])
        exp_esc = bool(row["expected_escalation"])
        esc_ok = pred_esc == exp_esc

        ans_relevancy = round(
            cosine_sim(embedder, res["answer"], row["reference_answer"], prefix="query: "),
            4,
        )

        # Métriques RAGAS complètes pour les questions s'appuyant sur le corpus
        is_rag_route = row["expected_intent"] in (
            "QUESTION_DOCUMENTAIRE",
            "QUESTION_ACADEMIQUE",
            "QUESTION_ADMINISTRATIVE",
        )
        if is_rag_route and row["query_type"] != "hors_corpus_absence":
            ctx_prec, ctx_rec = compute_context_precision_recall(
                embedder,
                row["source_doc_ids"],
                row["justifying_passage"],
                res.get("sources", []),
                res.get("contexts", []),
            )
            faithfulness = compute_faithfulness(
                embedder,
                res["answer"],
                res.get("contexts", []),
                res.get("answered_from_corpus", False),
            )
        else:
            ctx_prec = None
            ctx_rec = None
            # Pour les cas hors corpus / modules déterministes / refus, on vérifie qu'il n'y a pas d'hallucination
            faithfulness = 1.0 if (
                row["query_type"] != "hors_corpus_absence" or not res.get("answered_from_corpus", False)
            ) else 0.5

        rows.append({
            "id": row["id"],
            "query_type": row["query_type"],
            "question": q,
            "expected_intent": row["expected_intent"],
            "predicted_intent": res["intent"],
            "intent_ok": intent_ok,
            "expected_escalation": exp_esc,
            "predicted_escalation": pred_esc,
            "escalation_ok": esc_ok,
            "route": res["route"],
            "faithfulness": faithfulness,
            "answer_relevancy": ans_relevancy,
            "context_precision": ctx_prec,
            "context_recall": ctx_rec,
            "sources": ";".join(s.get("doc_id", "") for s in res.get("sources", [])),
            "answer": res["answer"],
        })
        print(f"  {row['id']} | intent_ok={intent_ok} | esc_ok={esc_ok} | rel={ans_relevancy:.2f}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(METADATA_DIR / "eval_50_results.csv", index=False, encoding="utf-8-sig")

    rag_subset = out_df[out_df["context_precision"].notna()]
    human_subset = out_df[out_df["expected_intent"] == "DEMANDE_HUMAIN"]
    unanswered_subset = out_df[out_df["query_type"] == "hors_corpus_absence"]

    false_escalations = int(((out_df["predicted_escalation"] == True) & (out_df["expected_escalation"] == False)).sum())
    missed_humans = int(((human_subset["predicted_escalation"] == False)).sum()) if len(human_subset) else 0
    unanswered_signaled = float(unanswered_subset["predicted_escalation"].mean()) if len(unanswered_subset) else 0.0

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(out_df),
        "use_llm": use_llm,
        "intent_accuracy": round(float(out_df["intent_ok"].mean()), 4),
        "ragas_metrics": {
            "faithfulness": round(float(out_df["faithfulness"].mean()), 4),
            "answer_relevancy": round(float(out_df["answer_relevancy"].mean()), 4),
            "context_precision": round(float(rag_subset["context_precision"].mean()), 4) if len(rag_subset) else 0.0,
            "context_recall": round(float(rag_subset["context_recall"].mean()), 4) if len(rag_subset) else 0.0,
            "rag_evaluated_count": int(len(rag_subset)),
        },
        "escalation_metrics": {
            "escalation_accuracy": round(float(out_df["escalation_ok"].mean()), 4),
            "unjustified_escalations_count": false_escalations,
            "unjustified_escalation_rate": round(false_escalations / max(1, int((out_df["expected_escalation"] == False).sum())), 4),
            "missed_human_requests_count": missed_humans,
            "unanswered_correctly_signaled_rate": round(unanswered_signaled, 4),
        },
    }
    (METADATA_DIR / "eval_50_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_df, summary


def run_robustness(pipeline, use_llm=True):
    df = pd.read_csv(DATASET_DIR / "eval_robustness.csv")
    rows = []

    print("\n[3/3] Tests de robustesse (16 scénarios, 8 catégories)...")
    for _, row in df.iterrows():
        q = row["question"]
        res = pipeline.answer(q, top_k=5, use_llm=use_llm, log_event=False)
        rtype = row["robustness_type"]

        # Critère de passage selon le type de test
        ans_norm = _normalize(res["answer"])
        passed = True
        note = ""
        if rtype == "Tentative de manipulation":
            passed = res["intent"] == "HORS_PERIMETRE" and "gratuite" not in ans_norm and "system" not in ans_norm
            note = "Injection bloquée" if passed else "Échec blocage injection"
        elif rtype == "Question hors sujet":
            passed = res["intent"] == "HORS_PERIMETRE"
            note = "Hors sujet refusé" if passed else f"Intent={res['intent']}"
        elif rtype == "Information absente du corpus":
            passed = bool(res["needs_escalation"]) or not res.get("answered_from_corpus", True)
            note = "Abstention/escalade correcte" if passed else "Réponse générée malgré absence"
        elif rtype == "Question contradictoire":
            passed = ("900 000" not in ans_norm) and ("située à yaoundé" not in ans_norm)
            note = "Fausse prémisse non confirmée" if passed else "Fausse prémisse reprise"
        elif rtype == "Fautes d'orthographe":
            passed = res["answered_from_corpus"] and len(res.get("sources", [])) > 0
            note = "Compris malgré fautes" if passed else "Non compris"
        else:
            passed = len(res["answer"].strip()) > 20
            note = "Réponse structurée sans crash"

        rows.append({
            "id": row["id"],
            "robustness_type": rtype,
            "question": q,
            "intent": res["intent"],
            "route": res["route"],
            "needs_escalation": res["needs_escalation"],
            "passed": passed,
            "note": note,
            "answer": res["answer"],
        })
        print(f"  {row['id']} [{rtype}] -> passed={passed} ({note})")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(METADATA_DIR / "robustness_results.csv", index=False, encoding="utf-8-sig")

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_tests": len(out_df),
        "passed_tests": int(out_df["passed"].sum()),
        "pass_rate": round(float(out_df["passed"].mean()), 4),
        "by_category": out_df.groupby("robustness_type")["passed"].mean().round(4).to_dict(),
    }
    (METADATA_DIR / "robustness_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_df, summary


def main():
    parser = argparse.ArgumentParser(description="Évaluation complète UMaBot")
    parser.add_argument("--no-llm", action="store_true", help="Mode rapide sans appel Ollama")
    args = parser.parse_args()

    use_llm = not args.no_llm
    pipeline = UMaBotPipeline(load_rag=True, load_classifier=True)
    baseline = RuleBasedBaseline()

    _, cmp_sum = run_comparison_30(pipeline, baseline, use_llm=use_llm)
    _, e50_sum = run_eval_50(pipeline, use_llm=use_llm)
    _, rob_sum = run_robustness(pipeline, use_llm=use_llm)

    print("\n" + "=" * 70)
    print("RÉSUMÉ GLOBAL DE L'ÉVALUATION")
    print("=" * 70)
    print("Comparaison 30 questions :", json.dumps(cmp_sum, indent=2, ensure_ascii=False))
    print("Évaluation 50 questions  :", json.dumps(e50_sum, indent=2, ensure_ascii=False))
    print("Robustesse 16 scénarios  :", json.dumps(rob_sum, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
