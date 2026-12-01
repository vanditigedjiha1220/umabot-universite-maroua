"""
UMaBot - Collecte complémentaire ciblée sur le site de l'ENS de Maroua
(www.ens.univ-maroua.cm)

Exécution : venv\\Scripts\\python.exe collecte_ens.py
"""

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser
import json
import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

import pretraitement


PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
RAW_HTML = DATA / "raw" / "html"
RAW_DOCS = DATA / "raw" / "documents"
RAW_MISC = DATA / "raw" / "misc"
TEXT_DIR = DATA / "processed" / "text"
METADATA = DATA / "metadata"
MANIFEST_PATH = METADATA / "manifest.csv"

for directory in (RAW_HTML, RAW_DOCS, RAW_MISC, TEXT_DIR, METADATA):
    directory.mkdir(parents=True, exist_ok=True)

ENS_BASE = "https://www.ens.univ-maroua.cm"
ALLOWED_HOSTS = {"www.ens.univ-maroua.cm"}
UA = "UMaBotAcademicResearch/1.0"
TIMEOUT = 25
DELAY = 1.0
MAX_FILE_SIZE = 30 * 1024 * 1024

CURATED_ENS_PAGES = [
    ("https://www.ens.univ-maroua.cm/index.php/logement/", "vie_etudiante"),
    ("https://www.ens.univ-maroua.cm/index.php/restauration/", "vie_etudiante"),
    ("https://www.ens.univ-maroua.cm/index.php/sante/", "vie_etudiante"),
    ("https://www.ens.univ-maroua.cm/index.php/social/", "vie_etudiante"),
    ("https://www.ens.univ-maroua.cm/index.php/sport/", "vie_etudiante"),
    ("https://www.ens.univ-maroua.cm/index.php/associations-et-clubs/", "vie_etudiante"),
    ("https://www.ens.univ-maroua.cm/index.php/sur-concours/", "academique_formations"),
    ("https://www.ens.univ-maroua.cm/index.php/sur-titre/", "academique_formations"),
    ("https://www.ens.univ-maroua.cm/index.php/sur-etude-de-dossier/", "academique_formations"),
    ("https://www.ens.univ-maroua.cm/index.php/departements/", "institutionnel_etablissements"),
    ("https://www.ens.univ-maroua.cm/index.php/diplomes-de-lens/", "academique_formations"),
    ("https://www.ens.univ-maroua.cm/index.php/masters/", "academique_formations"),
    ("https://www.ens.univ-maroua.cm/index.php/formation-continue/", "academique_formations"),
    ("https://www.ens.univ-maroua.cm/index.php/formation-a-distance/", "academique_formations"),
    ("https://www.ens.univ-maroua.cm/index.php/presentation-de-lecole/", "institutionnel_etablissements"),
    ("https://www.ens.univ-maroua.cm/index.php/division-des-etudes-de-la-scolarite-et-des-stages/", "institutionnel_etablissements"),
    ("https://www.ens.univ-maroua.cm/index.php/division-des-affaires-academiques-de-la-recherche-et-de-la-cooperation/", "institutionnel_etablissements"),
    ("https://www.ens.univ-maroua.cm/index.php/secretariat-general/", "institutionnel_etablissements"),
    ("https://www.ens.univ-maroua.cm/index.php/2026/01/14/concours-ens-maroua-2025-2026/", "actualites_communiques"),
]

PLACEHOLDER_MARKERS = (
    "lorem ipsum",
    "click edit button to change this text",
    "i am text block",
)


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def normalize_url(url):
    if not url:
        return None
    clean, _ = urldefrag(url.strip())
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https"):
        return None
    return clean.rstrip("/")


def sha256_bytes(data):
    return sha256(data).hexdigest()


def safe_name(name):
    cleaned = re.sub(r'[<>:"/\\|?*\s]+', "_", name)
    return cleaned[:100] or "document"


def next_doc_id(existing_ids):
    max_num = 0
    for doc_id in existing_ids:
        match = re.match(r"UMA-(\d+)", str(doc_id))
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"UMA-{max_num + 1:04d}"


def load_robots(session):
    parser = RobotFileParser()
    r = session.get(ENS_BASE + "/robots.txt", timeout=TIMEOUT)
    if r.status_code == 200:
        (RAW_MISC / "ens_robots.txt").write_text(r.text, encoding="utf-8")
        parser.parse(r.text.splitlines())
    elif 400 <= r.status_code < 500:
        parser.parse(["User-agent: *", "Allow: /"])
    else:
        parser.parse(["User-agent: *", "Disallow: /"])
    return parser


def extract_clean_ens_text(soup):
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "header", "nav", "footer", "aside", "form"]):
        tag.decompose()
    main = soup.find("main")
    node = main or soup.find("article") or soup.body or soup
    text = node.get_text("\n", strip=True)
    text = re.sub(r"^Top\s*\n+", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), main is not None


def is_placeholder(text):
    lowered = text.lower()
    return len(text) < 150 or any(marker in lowered for marker in PLACEHOLDER_MARKERS)


def http_get_bytes(session, url):
    time.sleep(DELAY)
    response = session.get(url, timeout=TIMEOUT, allow_redirects=True, stream=True)
    try:
        response.raise_for_status()
        total, chunks = 0, []
        for chunk in response.iter_content(65536):
            total += len(chunk)
            if total > MAX_FILE_SIZE:
                raise ValueError("Limite de taille dépassée")
            chunks.append(chunk)
        return response, b"".join(chunks)
    finally:
        response.close()


def main():
    manifest_df = pd.read_csv(MANIFEST_PATH)
    existing_urls = set(manifest_df["url_demandee"].dropna().map(normalize_url)) | set(
        manifest_df["url_finale"].dropna().map(normalize_url)
    )
    existing_hashes = set(manifest_df["sha256"].dropna().astype(str))
    existing_ids = list(manifest_df["doc_id"].dropna())

    session = requests.Session()
    session.headers.update({"User-Agent": UA, "Accept": "text/html,application/pdf,*/*"})
    robots = load_robots(session)

    new_rows = []
    pdf_candidates = []

    for url, category in CURATED_ENS_PAGES:
        norm_url = normalize_url(url)
        if norm_url in existing_urls:
            print(f"[SKIP] Déjà présent : {norm_url}")
            continue
        if not robots.can_fetch(UA, url):
            print(f"[BLOQUÉ robots.txt] {url}")
            continue

        try:
            resp, content = http_get_bytes(session, url)
            final_url = normalize_url(resp.url)
            if (urlparse(final_url).hostname or "").lower() not in ALLOWED_HOSTS:
                print(f"[HORS PÉRIMÈTRE] {final_url}")
                continue

            soup = BeautifulSoup(content, "html.parser")
            title = soup.title.get_text(" ", strip=True) if soup.title else ""

            for a_tag in soup.find_all("a", href=True):
                href = normalize_url(urljoin(final_url, a_tag["href"]))
                if href and href.lower().endswith(".pdf") and (urlparse(href).hostname or "").lower() in ALLOWED_HOSTS:
                    pdf_candidates.append((href, final_url, category))

            text, main_found = extract_clean_ens_text(soup)
            if is_placeholder(text):
                print(f"[EXCLUS PLACEHOLDER/VIDE] {url} ({len(text)} car.)")
                continue

            digest = sha256_bytes(content)
            if digest in existing_hashes:
                print(f"[DOUBLON HASH] {url}")
                continue

            doc_id = next_doc_id(existing_ids)
            existing_ids.append(doc_id)
            existing_urls.add(norm_url)
            existing_urls.add(final_url)
            existing_hashes.add(digest)

            (RAW_HTML / f"{doc_id}.html").write_bytes(content)
            (TEXT_DIR / f"{doc_id}.txt").write_text(text, encoding="utf-8")

            new_rows.append({
                "doc_id": doc_id,
                "type": "html",
                "title": title,
                "url_demandee": norm_url,
                "url_finale": final_url,
                "http_status": resp.status_code,
                "lang": "fr",
                "category": category,
                "lastmod_sitemap": "",
                "last_modified_http": resp.headers.get("Last-Modified", ""),
                "collected_at": now_iso(),
                "sha256": digest,
                "size_bytes": len(content),
                "raw_file": f"raw/html/{doc_id}.html",
                "text_file": f"processed/text/{doc_id}.txt",
                "text_chars": len(text),
                "main_found": main_found,
                "duplicate_of": "",
                "has_text_layer": "",
                "source_page": "ens_sitemap_curated",
                "validation_status": "a_valider",
                "inclusion_reason": "Page officielle vérifiée du sous-domaine ENS de Maroua",
            })
            print(f"[ENS PAGE] {doc_id} ({len(text)} car.) {title[:60]}")
        except Exception as err:
            print(f"[ERREUR PAGE] {url}: {err}")

    seen_pdfs = set()
    for pdf_url, src_page, category in pdf_candidates:
        https_pdf = re.sub(r"^http://", "https://", pdf_url)
        if https_pdf in seen_pdfs or https_pdf in existing_urls or pdf_url in existing_urls:
            continue
        seen_pdfs.add(https_pdf)
        if not robots.can_fetch(UA, https_pdf):
            continue

        try:
            resp, content = http_get_bytes(session, https_pdf)
            if not content.startswith(b"%PDF-"):
                print(f"[PDF INVALIDE] {https_pdf}")
                continue
            digest = sha256_bytes(content)
            if digest in existing_hashes:
                print(f"[PDF DOUBLON] {https_pdf}")
                continue

            doc_id = next_doc_id(existing_ids)
            existing_ids.append(doc_id)
            existing_hashes.add(digest)
            existing_urls.add(https_pdf)

            filename = f"{doc_id}_{safe_name(Path(unquote(urlparse(https_pdf).path)).name)}"
            raw_pdf_path = RAW_DOCS / filename
            raw_pdf_path.write_bytes(content)

            method, text_chars, text_path = pretraitement.process_pdf(raw_pdf_path)
            rel_text_path = str(text_path.relative_to(PROJECT)).replace("\\", "/")

            new_rows.append({
                "doc_id": doc_id,
                "type": "pdf",
                "title": Path(unquote(urlparse(https_pdf).path)).name,
                "url_demandee": https_pdf,
                "url_finale": normalize_url(resp.url),
                "http_status": resp.status_code,
                "lang": "fr",
                "category": category,
                "lastmod_sitemap": "",
                "last_modified_http": resp.headers.get("Last-Modified", ""),
                "collected_at": now_iso(),
                "sha256": digest,
                "size_bytes": len(content),
                "raw_file": f"raw/documents/{filename}",
                "text_file": rel_text_path,
                "text_chars": text_chars,
                "main_found": "",
                "duplicate_of": "",
                "has_text_layer": method == "native",
                "source_page": src_page,
                "validation_status": "a_valider",
                "inclusion_reason": "Document officiel lié depuis le site de l'ENS de Maroua",
            })
            print(f"[ENS PDF] {doc_id} ({method}, {text_chars} car.) {filename}")
        except Exception as err:
            print(f"[ERREUR PDF] {https_pdf}: {err}")

    if new_rows:
        updated_df = pd.concat([manifest_df, pd.DataFrame(new_rows)], ignore_index=True)
        updated_df.to_csv(MANIFEST_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "date": now_iso(),
        "pages_added": sum(1 for r in new_rows if r["type"] == "html"),
        "pdfs_added": sum(1 for r in new_rows if r["type"] == "pdf"),
        "manifest_total": len(manifest_df) + len(new_rows),
    }
    (METADATA / "ens_collection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\nBilan collecte ENS :", summary)


if __name__ == "__main__":
    main()
