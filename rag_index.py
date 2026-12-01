"""
UMaBot - Construction de l'index vectoriel FAISS
Université de Maroua

Lit les chunks validés (data/metadata/chunks.jsonl), calcule les embeddings
multilingues normalisés et sauvegarde l'index FAISS dans data/index/.

Exécution : venv\\Scripts\\python.exe rag_index.py
"""

from datetime import datetime, timezone
from pathlib import Path
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT = Path(__file__).resolve().parent
CHUNKS_JSONL = PROJECT / "data" / "metadata" / "chunks.jsonl"
INDEX_DIR = PROJECT / "data" / "index"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
BATCH_SIZE = 32


def load_chunks(path=CHUNKS_JSONL):
    chunks = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def format_passage(record):
    """Enrichit le texte indexé avec titre et catégorie tout en conservant le texte brut intact."""
    title = str(record.get("title", "")).strip()
    category = str(record.get("category", "")).strip()
    text = str(record.get("text", "")).strip()
    header = " | ".join(part for part in (title, category) if part)
    body = f"{header}\n{text}" if header else text
    return f"{PASSAGE_PREFIX}{body}"


def build_index(
    chunks_path=CHUNKS_JSONL,
    output_dir=INDEX_DIR,
    model_name=EMBEDDING_MODEL,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(chunks_path)
    if not chunks:
        raise ValueError(f"Aucun chunk trouvé dans {chunks_path}")

    print(f"Chargement du modèle d'embeddings : {model_name}")
    model = SentenceTransformer(model_name)

    passages = [format_passage(record) for record in chunks]
    print(f"Encodage de {len(passages)} chunks...")
    embeddings = model.encode(
        passages,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss_path = output_dir / "umabot.faiss"
    meta_path = output_dir / "chunks_meta.jsonl"
    config_path = output_dir / "index_config.json"

    faiss.write_index(index, str(faiss_path))
    with meta_path.open("w", encoding="utf-8") as handle:
        for record in chunks:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    config = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": model_name,
        "query_prefix": QUERY_PREFIX,
        "passage_prefix": PASSAGE_PREFIX,
        "dimension": int(dim),
        "num_chunks": len(chunks),
        "similarity_metric": "cosine_inner_product",
        "source_file": str(chunks_path.relative_to(PROJECT)).replace("\\", "/"),
    }
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nIndex FAISS construit :")
    print(f"  Chunks indexés : {len(chunks)}")
    print(f"  Dimension      : {dim}")
    print(f"  FAISS          : {faiss_path}")
    print(f"  Métadonnées    : {meta_path}")
    print(f"  Configuration  : {config_path}")
    return config


if __name__ == "__main__":
    build_index()
