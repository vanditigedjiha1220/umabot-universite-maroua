"""
UMaBot - Collecte documentaire pilotée par sitemap
Université de Maroua

Installation : pip install requests beautifulsoup4 pandas lxml pymupdf
Exécution    : python collecte.py
"""

from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag, unquote
from urllib.robotparser import RobotFileParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

try:
    import fitz  # PyMuPDF (facultatif : détection des PDF scannés)
except ImportError:
    fitz = None

# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------
PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
RAW_HTML = DATA / "raw" / "html"
RAW_DOCS = DATA / "raw" / "documents"
RAW_MISC = DATA / "raw" / "misc"          # robots.txt, sitemap.xml
TEXT_DIR = DATA / "processed" / "text"
METADATA = DATA / "metadata"
LOG_DIR = PROJECT / "logs"
for d in (RAW_HTML, RAW_DOCS, RAW_MISC, TEXT_DIR, METADATA, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

BASE = "https://www.univ-maroua.cm"
SITEMAP_URL = BASE + "/sitemap.xml"
ALLOWED_HOSTS = {"www.univ-maroua.cm"}
INCLUDE_EN = False                        # miroir anglais exclu par défaut

DOC_EXT = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
           ".odt", ".ods", ".rtf", ".txt"}
DOC_TYPES = {
    "application/pdf": ".pdf",
    "application/msword": ".doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.ms-excel": ".xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
}
DOC_PATH_HINTS = ("/storage/", "/uploads/", "/download", "/fichier", "/documents/")
BLOCKED_PATHS = ("/admin", "/recherche", "/en/recherche", "/login", "/logout",
                 "/resultats", "/mes-notes")

MAX_FILE_SIZE = 30 * 1024 * 1024
DELAY = 1.5
TIMEOUT = 25
UA = "UMaBotAcademicResearch/1.0"

CATEGORY_MAP = {
    "": "institutionnel",
    "universite": "institutionnel",
    "etablissements": "institutionnel_etablissements",
    "formations": "academique_formations",
    "actualites": "actualites_communiques",
    "bulletins": "bulletins",
    "vie-universitaire": "vie_etudiante",
    "services-numeriques": "services_numeriques",
    "recherche-innovation": "recherche",
    "cooperation": "cooperation",
    "contact": "contact",
}

logging.basicConfig(filename=LOG_DIR / "collection.log", level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    encoding="utf-8")

session = requests.Session()
session.headers.update({"User-Agent": UA, "Accept": "text/html,application/pdf,*/*"})

manifest, registry, external_links, errors = [], [], [], []
_counter = 0


# ---------------------------------------------------------
# 2. UTILITAIRES
# ---------------------------------------------------------
def now():
    return datetime.now(timezone.utc).isoformat()


def next_id():
    global _counter
    _counter += 1
    return f"UMA-{_counter:04d}"


def normalize(url):
    if not url:
        return None
    url, _ = urldefrag(url.strip())
    p = urlparse(url)
    if p.scheme not in ("http", "https") or p.username or p.password:
        return None
    return url.rstrip("/")


def host_ok(url):
    return (urlparse(url).hostname or "").lower() in ALLOWED_HOSTS


def is_blocked(url):
    path = urlparse(url).path.lower()
    return any(path.startswith(b) for b in BLOCKED_PATHS)


def lang_of(url):
    path = urlparse(url).path
    return "en" if path == "/en" or path.startswith("/en/") else "fr"


def category_of(url):
    parts = [p for p in urlparse(url).path.strip("/").split("/") if p]
    if parts and parts[0] == "en":
        parts = parts[1:]
    return CATEGORY_MAP.get(parts[0] if parts else "", parts[0] if parts else "institutionnel")


def sha(data):
    return sha256(data).hexdigest()


def safe_name(name):
    name = re.sub(r'[<>:"/\\|?*\s]+', "_", name)
    return name[:100] or "document"


def record_error(url, msg):
    errors.append({"url": url, "error": str(msg), "date": now()})
    logging.error("%s : %s", url, msg)
    print("[ERREUR]", url, ":", msg)


def http_get(url):
    """GET avec délai, limite de taille et lecture contrôlée."""
    time.sleep(DELAY)
    r = session.get(url, timeout=TIMEOUT, allow_redirects=True, stream=True)
    try:
        r.raise_for_status()
        total, chunks = 0, []
        for c in r.iter_content(65536):
            total += len(c)
            if total > MAX_FILE_SIZE:
                raise ValueError("Limite de taille dépassée")
            chunks.append(c)
        return r, b"".join(chunks)
    finally:
        r.close()


# ---------------------------------------------------------
# 3. ROBOTS.TXT (RFC 9309 : 4xx = libre, 5xx = on s'abstient)
# ---------------------------------------------------------
def load_robots():
    parser = RobotFileParser()
    try:
        r = session.get(BASE + "/robots.txt", timeout=TIMEOUT)
        if r.status_code == 200:
            (RAW_MISC / "robots.txt").write_text(r.text, encoding="utf-8")
            parser.parse(r.text.splitlines())
        elif 400 <= r.status_code < 500:
            parser.parse(["User-agent: *", "Allow: /"])
        else:
            parser.parse(["User-agent: *", "Disallow: /"])
    except requests.RequestException as e:
        logging.warning("robots.txt inaccessible : %s", e)
        parser.parse(["User-agent: *", "Disallow: /"])
    return parser


# ---------------------------------------------------------
# 4. SITEMAP
# ---------------------------------------------------------
def read_sitemap(url, depth=0):
    r, content = http_get(url)
    if depth == 0:
        (RAW_MISC / "sitemap.xml").write_bytes(content)
    soup = BeautifulSoup(content, "xml")
    rows = []
    if soup.find("sitemapindex") and depth < 2:
        for sm in soup.find_all("sitemap"):
            loc = sm.find("loc")
            if loc:
                rows += read_sitemap(loc.text.strip(), depth + 1)
        return rows
    for u in soup.find_all("url"):
        loc, lm = u.find("loc"), u.find("lastmod")
        if loc:
            rows.append({"url": normalize(loc.text.strip()),
                         "lastmod": lm.text.strip() if lm else None})
    return rows


# ---------------------------------------------------------
# 5. EXTRACTION D'UNE PAGE
# ---------------------------------------------------------
def collect_links(soup, page_url):
    """À appeler AVANT le nettoyage : on garde les liens du menu/pied de page."""
    doc_candidates, seen = [], set()
    for tag in soup.find_all("a", href=True):
        absolute = normalize(urljoin(page_url, tag["href"]))
        if not absolute or absolute in seen:
            continue
        seen.add(absolute)
        label = tag.get_text(" ", strip=True)
        if not host_ok(absolute):
            external_links.append({"source_page": page_url, "url": absolute,
                                   "host": urlparse(absolute).hostname,
                                   "label": label, "status": "a_verifier"})
            continue
        path = unquote(urlparse(absolute).path).lower()
        ext = Path(path).suffix
        if is_blocked(absolute):
            continue
        if ext in DOC_EXT or any(h in path for h in DOC_PATH_HINTS):
            doc_candidates.append((absolute, page_url))
    return doc_candidates


def extract_main_text(soup):
    for t in soup(["script", "style", "noscript", "svg", "iframe",
                   "header", "nav", "footer", "aside", "form"]):
        t.decompose()
    main = soup.find("main")
    node = main or soup.find("article") or soup.body or soup
    text = node.get_text("\n", strip=True)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, main is not None


# ---------------------------------------------------------
# 6. TRAITEMENT DES PAGES ET DES DOCUMENTS
# ---------------------------------------------------------
def process_page(url, lastmod, depth_info, text_hashes):
    r, content = http_get(url)
    final = normalize(r.url)
    if not final or not host_ok(final):
        raise ValueError(f"Redirection hors périmètre : {r.url}")
    ctype = r.headers.get("Content-Type", "").lower()
    if "text/html" not in ctype:
        raise ValueError(f"Type inattendu : {ctype}")

    doc_id = next_id()
    soup = BeautifulSoup(content, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    candidates = collect_links(soup, final)
    text, main_found = extract_main_text(soup)

    (RAW_HTML / f"{doc_id}.html").write_bytes(content)
    (TEXT_DIR / f"{doc_id}.txt").write_text(text, encoding="utf-8")

    text_hash = sha(text.encode("utf-8"))
    duplicate_of = text_hashes.get(text_hash, "")
    text_hashes.setdefault(text_hash, doc_id)

    manifest.append({
        "doc_id": doc_id, "type": "html", "title": title,
        "url_demandee": url, "url_finale": final,
        "http_status": r.status_code, "lang": lang_of(final),
        "category": category_of(final),
        "lastmod_sitemap": lastmod, "last_modified_http": r.headers.get("Last-Modified"),
        "collected_at": now(), "sha256": sha(content), "size_bytes": len(content),
        "raw_file": f"raw/html/{doc_id}.html", "text_file": f"processed/text/{doc_id}.txt",
        "text_chars": len(text), "main_found": main_found,
        "duplicate_of": duplicate_of, "has_text_layer": "",
        "source_page": "sitemap", "validation_status": "a_valider",
        "inclusion_reason": "Page officielle listée dans le sitemap (FR)",
    })
    print(f"[PAGE] {doc_id} {len(text):6d} car. {title[:60]}")
    return candidates


def process_document(url, source_page, known_hashes):
    r, content = http_get(url)
    final = normalize(r.url)
    if not final or not host_ok(final):
        raise ValueError(f"Redirection hors périmètre : {r.url}")
    ctype = r.headers.get("Content-Type", "").split(";")[0].strip().lower()
    if "text/html" in ctype:
        return                                   # simple page, pas un document
    ext = Path(unquote(urlparse(final).path)).suffix.lower() or DOC_TYPES.get(ctype, "")
    if ext not in DOC_EXT:
        return
    if ext == ".pdf" and not content.startswith(b"%PDF-"):
        raise ValueError("Contenu PDF invalide")
    digest = sha(content)
    if digest in known_hashes:
        return
    known_hashes.add(digest)

    doc_id = next_id()
    name = safe_name(Path(unquote(urlparse(final).path)).name or "document" + ext)
    filename = f"{doc_id}_{name}"
    (RAW_DOCS / filename).write_bytes(content)

    has_text = ""
    if ext == ".pdf" and fitz:
        try:
            with fitz.open(stream=content, filetype="pdf") as pdf:
                has_text = any(len(p.get_text().strip()) > 30
                               for p in list(pdf)[:5])
        except Exception as e:
            logging.warning("PyMuPDF %s : %s", url, e)

    manifest.append({
        "doc_id": doc_id, "type": ext.lstrip("."), "title": name,
        "url_demandee": url, "url_finale": final, "http_status": r.status_code,
        "lang": "fr", "category": "a_classifier",
        "lastmod_sitemap": "", "last_modified_http": r.headers.get("Last-Modified"),
        "collected_at": now(), "sha256": digest, "size_bytes": len(content),
        "raw_file": f"raw/documents/{filename}", "text_file": "",
        "text_chars": "", "main_found": "", "duplicate_of": "",
        "has_text_layer": has_text, "source_page": source_page,
        "validation_status": "a_valider",
        "inclusion_reason": "Document lié depuis une page officielle",
    })
    print(f"[DOC] {doc_id} {filename}")


# ---------------------------------------------------------
# 7. PROGRAMME PRINCIPAL
# ---------------------------------------------------------
def crawl():
    robots = load_robots()
    rows = read_sitemap(SITEMAP_URL)
    sitemap = {}
    for row in rows:
        if row["url"]:
            sitemap.setdefault(row["url"], row["lastmod"])
    print(f"Sitemap : {len(sitemap)} URL")

    pages = []
    for url in sorted(sitemap):
        decision, reason = "collecte", "Page FR du sitemap"
        if not host_ok(url):
            decision, reason = "exclu", "Hôte hors périmètre"
        elif lang_of(url) == "en" and not INCLUDE_EN:
            decision, reason = "exclu", "Miroir anglais de la version française"
        elif is_blocked(url) or not robots.can_fetch(UA, url):
            decision, reason = "exclu", "Interdit par robots.txt ou chemin sensible"
        registry.append({"url": url, "lastmod": sitemap[url], "lang": lang_of(url),
                         "category": category_of(url), "decision": decision,
                         "reason": reason})
        if decision == "collecte":
            pages.append(url)

    print(f"À collecter : {len(pages)} pages\n")
    text_hashes, all_candidates = {}, []
    for url in pages:
        try:
            all_candidates += process_page(url, sitemap[url], None, text_hashes)
        except Exception as e:
            record_error(url, e)

    # documents découverts dans les liens (hors pages déjà collectées)
    seen, todo = set(), []
    for doc_url, src in all_candidates:
        if doc_url not in seen and doc_url not in sitemap:
            seen.add(doc_url)
            todo.append((doc_url, src))
    print(f"\nDocuments candidats : {len(todo)}")
    known_hashes = set()
    for doc_url, src in sorted(todo):
        if not robots.can_fetch(UA, doc_url):
            continue
        try:
            process_document(doc_url, src, known_hashes)
        except Exception as e:
            record_error(doc_url, e)


def export_results():
    def save(rows, name):
        pd.DataFrame(rows).to_csv(METADATA / name, index=False, encoding="utf-8-sig")

    save(manifest, "manifest.csv")
    save(registry, "sitemap_registry.csv")
    ext = pd.DataFrame(external_links)
    if not ext.empty:
        ext = ext.drop_duplicates(subset=["url"])
    ext.to_csv(METADATA / "external_links_to_review.csv", index=False, encoding="utf-8-sig")
    save(errors, "errors.csv")

    summary = {
        "collection_date": now(), "sitemap_urls": len(registry),
        "pages_collected": sum(1 for m in manifest if m["type"] == "html"),
        "documents_collected": sum(1 for m in manifest if m["type"] != "html"),
        "excluded": sum(1 for r in registry if r["decision"] == "exclu"),
        "external_links": len(ext), "errors": len(errors),
        "include_en": INCLUDE_EN,
    }
    (METADATA / "collection_summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8")
    print("\n========== BILAN ==========")
    for k, v in summary.items():
        print(f"{k} : {v}")


if __name__ == "__main__":
    try:
        crawl()
    except KeyboardInterrupt:
        print("\nCollecte interrompue.")
    finally:
        export_results()