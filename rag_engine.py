"""
UMaBot - Moteur RAG (Récupération hybride FAISS + TF-IDF et génération Ollama)
Université de Maroua

Exécution test :
    venv\\Scripts\\python.exe rag_engine.py --question "Quels sont les frais de scolarité à la FALSH ?"
"""

import argparse
import json
import os
import re
import difflib
from pathlib import Path

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT = Path(__file__).resolve().parent
INDEX_DIR = PROJECT / "data" / "index"

DEFAULT_OLLAMA_URL = os.environ.get("UMABOT_OLLAMA_URL", "http://localhost:11434/api/chat")
DEFAULT_OLLAMA_MODEL = os.environ.get("UMABOT_LLM_MODEL", "qwen2.5-coder:3b")

SYSTEM_PROMPT = """Tu es UMaBot, l'assistant documentaire officiel de l'Université de Maroua (Cameroun).

Règles strictes :
1. Réponds UNIQUEMENT en français et EXCLUSIVEMENT à partir des extraits documentaires fournis dans le contexte.
2. N'invente JAMAIS de montants, de dates, de procédures, de filières ou de contacts qui ne figurent pas explicitement dans les extraits.
3. Si les extraits ne contiennent pas la réponse ou sont insuffisants, dis-le clairement (« Cette information n'est pas disponible dans les documents officiels du corpus actuel ») et oriente l'utilisateur vers la scolarité de l'établissement concerné ou le rectorat (rectorat@univ-maroua.cm).
4. Cite systématiquement les identifiants des sources utilisées entre crochets, par exemple [UMA-0027].
5. Sois clair, structuré et concis."""


class UMaBotRAG:
    """Pipeline RAG combinant recherche dense (FAISS), score lexical (TF-IDF) et génération locale Ollama."""

    def __init__(
        self,
        index_dir=INDEX_DIR,
        ollama_url=DEFAULT_OLLAMA_URL,
        llm_model=DEFAULT_OLLAMA_MODEL,
        min_dense_score=0.72,
    ):
        self.index_dir = Path(index_dir)
        self.ollama_url = ollama_url
        self.llm_model = llm_model
        self.min_dense_score = min_dense_score

        config_path = self.index_dir / "index_config.json"
        if not config_path.exists():
            raise FileNotFoundError(
                f"Index introuvable dans {self.index_dir}. Exécutez d'abord rag_index.py."
            )

        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(self.index_dir / "umabot.faiss"))
        self.chunks = self._load_meta(self.index_dir / "chunks_meta.jsonl")
        self.embedder = SentenceTransformer(self.config["embedding_model"])

        corpus_texts = [
            f"{c.get('title', '')} {c.get('text', '')}" for c in self.chunks
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus_texts)

    @staticmethod
    def _load_meta(path):
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def retrieve(self, question, top_k=5, candidate_pool=20):
        """Retourne les top_k chunks classés par score hybride (0.80 dense + 0.20 lexical)."""
        query_prefix = self.config.get("query_prefix", "")
        query_vec = self.embedder.encode(
            [f"{query_prefix}{question}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        pool_k = min(max(top_k, candidate_pool), len(self.chunks))
        dense_scores, dense_indices = self.index.search(query_vec, pool_k)

        q_tfidf = self.vectorizer.transform([question])
        lex_all = cosine_similarity(q_tfidf, self.tfidf_matrix).ravel()

        results = []
        for rank_idx, chunk_idx in enumerate(dense_indices[0]):
            if chunk_idx < 0:
                continue
            dense_score = float(dense_scores[0][rank_idx])
            lex_score = float(lex_all[chunk_idx])
            hybrid_score = 0.80 * dense_score + 0.20 * lex_score
            chunk = dict(self.chunks[chunk_idx])
            chunk["dense_score"] = round(dense_score, 4)
            chunk["lexical_score"] = round(lex_score, 4)
            chunk["score"] = round(hybrid_score, 4)
            results.append(chunk)

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]

    @staticmethod
    def build_context(passages):
        blocks = []
        for i, chunk in enumerate(passages, start=1):
            blocks.append(
                f"[Source {i} | {chunk['doc_id']} | {chunk.get('title', '')} | "
                f"Catégorie: {chunk.get('category', '')} | URL: {chunk.get('url', '')}]\n"
                f"{chunk['text']}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def deduplicate_sources(passages):
        seen = set()
        sources = []
        for chunk in passages:
            doc_id = chunk["doc_id"]
            if doc_id in seen:
                continue
            seen.add(doc_id)
            sources.append({
                "doc_id": doc_id,
                "title": chunk.get("title", ""),
                "url": chunk.get("url", ""),
                "category": chunk.get("category", ""),
                "score": chunk.get("score", 0.0),
                "dense_score": chunk.get("dense_score", 0.0),
            })
        return sources

    def generate(self, question, passages, temperature=0.1):
        context_passages = [
            {**p, "text": p["text"][:800]} for p in passages[:3]
        ]
        context = self.build_context(context_passages)
        user_message = (
            f"Contexte documentaire officiel :\n\n{context}\n\n"
            f"Question de l'utilisateur : {question}\n\n"
            "Réponds en français avec une synthèse claire en 2 à 5 phrases courtes. "
            "Ne copie pas un paragraphe ou un passage entier. Reformule les informations utiles, "
            "cite les identifiants [UMA-xxxx] des sources utilisées et ne dépasse pas 220 mots."
        )
        payload = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 220,
                "num_ctx": 2048,
            },
        }
        response = requests.post(self.ollama_url, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"].strip()

    def _extractive_fallback(self, question, passages):
        """Produit une réponse directe sans recopier un long passage brut."""
        wants_details = bool(re.search(
            r"\b(combien|frais|co[ûu]t|montant|tarif|place|dur[ée]e|email|plateforme|adresse|quitus|fcfa)\b",
            question.lower(),
        ))
        asks_steps = bool(re.search(
            r"\b(comment|démarche|étapes|conditions|quelles sont les pièces)\b",
            question.lower(),
        ))
        question_terms = set(re.findall(r"[a-zà-ÿ]{3,}", question.lower()))
        seen = set()
        candidates = []

        for passage in passages:
            raw_parts = re.split(r"(?<=[.!?])\s+|\n+", passage["text"])
            for part in raw_parts:
                sentence = re.sub(r"\s+", " ", part).strip()
                if len(sentence) < 25 or sentence in seen:
                    continue
                seen.add(sentence)
                sentence_terms = set(re.findall(r"[a-zà-ÿ]{3,}", sentence.lower()))
                overlap = len(question_terms & sentence_terms) / max(len(question_terms), 1)
                detail_bonus = 0.12 if wants_details and re.search(r"\d+|fcfa|http|@", sentence, re.I) else 0.0
                score = 0.75 * overlap + detail_bonus - min(len(sentence), 500) / 5000
                candidates.append((score, sentence, passage["doc_id"]))

        if not candidates:
            top = passages[0]
            snippet = re.sub(r"\s+", " ", top["text"]).strip()[:350]
            return f"D'après **{top.get('title', top['doc_id'])}** [{top['doc_id']}] : {snippet}"

        ranked = sorted(candidates, key=lambda item: item[0], reverse=True)
        chosen = ranked[:2] if asks_steps else ranked[:1]
        lines = ["D'après les documents officiels de l'Université de Maroua :"]
        lines.extend(f"- {sentence} **[{doc_id}]**" for _, sentence, doc_id in chosen)
        return "\n".join(lines)

    @staticmethod
    def _generated_answer_is_usable(generated, question, passages):
        answer = re.sub(r"\s+", " ", str(generated or "").strip())
        if not answer:
            return False
        if len(answer.split()) > 260:
            return False
        citations = set(re.findall(r"\[UMA-\d{4}\]", answer))
        if not citations:
            return False
        source_ids = {f"[{passage['doc_id']}]" for passage in passages[:3]}
        if not citations.issubset(source_ids):
            return False
        if re.search(r"Contexte documentaire officiel|Question de l'utilisateur|Voici les extraits", answer, re.I):
            return False

        normalized_answer = re.sub(r"[^a-zà-ÿ0-9]+", " ", answer.lower())
        normalized_answer = re.sub(r"\s+", " ", normalized_answer).strip()
        for passage in passages[:3]:
            passage_text = re.sub(r"\s+", " ", passage["text"][:800])
            normalized_passage = re.sub(r"[^a-zà-ÿ0-9]+", " ", passage_text.lower())
            normalized_passage = re.sub(r"\s+", " ", normalized_passage).strip()
            if not normalized_passage:
                continue
            similarity = difflib.SequenceMatcher(
                None,
                normalized_answer,
                normalized_passage,
            ).ratio()
            if similarity >= 0.78:
                return False
            if len(normalized_answer) >= 80:
                longest_match = difflib.SequenceMatcher(
                    None,
                    normalized_answer,
                    normalized_passage,
                ).find_longest_match().size
                if longest_match >= 100:
                    return False
        return True

    def answer(self, question, top_k=5):
        passages = self.retrieve(question, top_k=top_k)
        max_dense = max((p["dense_score"] for p in passages), default=0.0)

        if not passages or max_dense < self.min_dense_score:
            return {
                "question": question,
                "answer": (
                    "Cette information ne figure pas de manière suffisamment fiable dans les documents "
                    "officiels actuellement disponibles dans mon corpus. Je vous recommande de contacter "
                    "le service de la scolarité de l'établissement concerné ou le rectorat "
                    "(rectorat@univ-maroua.cm) pour obtenir une confirmation officielle."
                ),
                "answered_from_corpus": False,
                "needs_escalation": True,
                "max_dense_score": max_dense,
                "sources": self.deduplicate_sources(passages[:2]),
                "contexts": [p["text"] for p in passages],
            }

        try:
            generated = self.generate(question, passages)
        except (requests.RequestException, KeyError, TypeError, ValueError):
            generated = ""

        if not self._generated_answer_is_usable(generated, question, passages):
            generated = self._extractive_fallback(question, passages)
        return {
            "question": question,
            "answer": generated,
            "answered_from_corpus": True,
            "needs_escalation": False,
            "max_dense_score": max_dense,
            "sources": self.deduplicate_sources(passages),
            "contexts": [p["text"] for p in passages],
        }


def main():
    parser = argparse.ArgumentParser(description="Tester le moteur RAG UMaBot")
    parser.add_argument("--question", required=True, help="Question à poser à UMaBot")
    parser.add_argument("--top-k", type=int, default=5, help="Nombre de passages récupérés")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Modèle Ollama")
    args = parser.parse_args()

    rag = UMaBotRAG(llm_model=args.model)
    result = rag.answer(args.question, top_k=args.top_k)

    print("=" * 70)
    print(f"Question : {result['question']}")
    print(f"Modèle   : {args.model} | max_dense={result['max_dense_score']:.4f} | "
          f"dans_corpus={result['answered_from_corpus']}")
    print("-" * 70)
    print(result["answer"])
    print("-" * 70)
    print("Sources citées :")
    for src in result["sources"]:
        print(f"  - [{src['doc_id']}] {src['title']} (score={src['score']}) -> {src['url']}")


if __name__ == "__main__":
    main()
