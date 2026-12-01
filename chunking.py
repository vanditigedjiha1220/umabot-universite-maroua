"""
UMaBot - Nettoyage textuel et découpage en chunks
Université de Maroua
"""

from pathlib import Path
from hashlib import sha256
import json
import re
import unicodedata

import pandas as pd


PROJECT = Path(__file__).resolve().parent
MANIFEST = PROJECT / "data" / "metadata" / "manifest.csv"
OUTPUT_DIR = PROJECT / "data" / "processed" / "chunks"
METADATA_DIR = PROJECT / "data" / "metadata"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
ONLY_VALIDATED = True


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", " ")
    text = re.sub(r"[\u0001-\u0008\u000b\u000c\u000e-\u001f]", " ", text)
    # Supprimer le bloc de recommandations bas de page des actualités UMa
    text = re.sub(r"\n?Toutes les actualités\s*\nPartager\s*\nCes publications pourraient vous intéresser[\s\S]*$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<![.:!?])\n(?=[^\n])", " ", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    return text.strip()


def sha(text):
    return sha256(text.encode("utf-8")).hexdigest()


def split_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = clean_text(text)
    if len(text) < chunk_size:
        return [text] if len(text) >= 50 else []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            window = text[start:end]
            sentence_break = max(
                window.rfind(". "),
                window.rfind(".\n"),
                window.rfind("! "),
                window.rfind("? "),
                window.rfind("\n\n"),
                window.rfind("\n"),
            )
            if sentence_break >= chunk_size * 0.60:
                end = start + sentence_break + 1

        chunk = clean_text(text[start:end])
        if len(chunk) >= 50:
            chunks.append(chunk)

        if end >= len(text):
            break

        next_start = end - overlap
        if next_start <= start:
            next_start = start + chunk_size - overlap
        start = max(0, next_start)

    return chunks


def source_text_path(row):
    if pd.isna(row.get("text_file")):
        return None
    relative = str(row["text_file"]).replace("\\", "/").lstrip("/")
    candidates = [
        PROJECT / relative,
        PROJECT / "data" / relative,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def main():
    manifest = pd.read_csv(MANIFEST)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    document_summary = []
    seen_document_hashes = set()
    duplicate_documents = []
    excluded_count = 0

    for _, row in manifest.iterrows():
        if ONLY_VALIDATED and str(row.get("validation_status", "")).strip() != "valide":
            excluded_count += 1
            continue

        text_path = source_text_path(row)
        if text_path is None:
            document_summary.append({
                "doc_id": row["doc_id"],
                "status": "aucun_texte",
                "source_chars": 0,
                "chunk_count": 0,
                "duplicate_of": "",
            })
            continue

        raw_text = text_path.read_text(encoding="utf-8")
        text = clean_text(raw_text)
        document_hash = sha(text)

        duplicate_of = ""
        if document_hash in seen_document_hashes:
            duplicate_of = next(
                item["doc_id"]
                for item in document_summary
                if item.get("text_hash") == document_hash
            )
            duplicate_documents.append({
                "doc_id": row["doc_id"],
                "duplicate_of": duplicate_of,
            })

        seen_document_hashes.add(document_hash)
        chunks = split_chunks(text)

        for index, chunk in enumerate(chunks, start=1):
            chunk_id = f"{row['doc_id']}-C{index:04d}"
            records.append({
                "chunk_id": chunk_id,
                "doc_id": row["doc_id"],
                "title": row.get("title", ""),
                "source_type": row["type"],
                "url": row.get("url_finale", row.get("url", "")),
                "source_page": row.get("source_page", ""),
                "category": row.get("category", ""),
                "lang": row.get("lang", "fr"),
                "collected_at": row.get("collected_at", ""),
                "lastmod_sitemap": row.get("lastmod_sitemap", ""),
                "validation_status": row.get("validation_status", "a_valider"),
                "chunk_index": index,
                "chunk_count": len(chunks),
                "chunk_chars": len(chunk),
                "chunk_sha256": sha(chunk),
                "text": chunk,
            })

        document_summary.append({
            "doc_id": row["doc_id"],
            "status": "traite",
            "source_chars": len(text),
            "chunk_count": len(chunks),
            "duplicate_of": duplicate_of,
            "text_hash": document_hash,
        })

    chunks_csv = METADATA_DIR / "chunks.csv"
    chunks_jsonl = METADATA_DIR / "chunks.jsonl"
    summary_json = METADATA_DIR / "chunking_summary.json"
    duplicates_csv = METADATA_DIR / "duplicate_documents.csv"

    chunks_df = pd.DataFrame(records)
    chunks_df.to_csv(chunks_csv, index=False, encoding="utf-8-sig")
    with chunks_jsonl.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    pd.DataFrame(duplicate_documents).to_csv(
        duplicates_csv,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "only_validated": ONLY_VALIDATED,
        "documents_in_manifest": len(manifest),
        "documents_exclus": excluded_count,
        "documents_traitees": sum(
            item["status"] == "traite" for item in document_summary
        ),
        "documents_sans_texte": sum(
            item["status"] == "aucun_texte" for item in document_summary
        ),
        "documents_dupliques": len(duplicate_documents),
        "chunks_crees": len(records),
        "chunk_chars_total": sum(record["chunk_chars"] for record in records),
        "source_chars_total": sum(
            item["source_chars"] for item in document_summary
        ),
    }
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Chunks :")
    for key, value in summary.items():
        print(f"{key} : {value}")
    print(f"\nCSV : {chunks_csv}")
    print(f"JSONL : {chunks_jsonl}")
    print(f"Rapport : {summary_json}")


if __name__ == "__main__":
    main()
