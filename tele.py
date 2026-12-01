
"""
=========================================================
UMaBot - SYSTEME DE COLLECTE DOCUMENTAIRE
Université de Maroua - Cameroun
=========================================================

Installation :
pip install requests beautifulsoup4 pandas

Execution :
python tele.py
"""

from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag, unquote
from urllib.robotparser import RobotFileParser
from collections import deque
from datetime import datetime, timezone
from hashlib import sha256

import requests
import pandas as pd
import logging
import re
import time
import json


# =========================================================
# 1. CONFIGURATION GENERALE
# =========================================================

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"

RAW_HTML = DATA / "raw" / "html"
RAW_DOCS = DATA / "raw" / "documents"
TEXT_DIR = DATA / "processed" / "text"
METADATA = DATA / "metadata"
LOG_DIR = PROJECT / "logs"

for folder in [
    RAW_HTML, RAW_DOCS, TEXT_DIR,
    METADATA, LOG_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


# Sources institutionnelles de départ
SEEDS = [
    "https://www.univ-maroua.cm/",
    "https://www.univ-maroua.cm/etablissements",
    "https://www.univ-maroua.cm/formations",
    "https://www.univ-maroua.cm/plan-du-site",
    "https://www.univ-maroua.cm/services-numeriques",
    "https://www.minesup.gov.cm/",
]


# Domaines autorisés
ALLOWED_HOSTS = {
    "www.univ-maroua.cm",
    "univ-maroua.cm",
    "preinscription.univ-maroua.cm",
    "www.minesup.gov.cm",
    "minesup.gov.cm",
    "ens.univ-maroua.cm",
    "sekande.univ-maroua.cm",
    "falsh-univmaroua.cm",
    "fs.univ-maroua.cm",
    "fseguma.com",
}


DOCUMENT_EXTENSIONS = {
    ".pdf", ".doc", ".docx",
    ".xls", ".xlsx", ".ppt", ".pptx",
    ".odt", ".ods", ".rtf", ".txt"
}


KEYWORDS = [
    "histoire", "historique", "mission",
    "gouvernance", "recteur", "organigramme",
    "etablissement", "formation", "filiere",
    "option", "admission", "concours",
    "inscription", "reinscription",
    "preinscription", "scolarite", "frais",
    "medicale", "campus", "localisation",
    "examen", "evaluation", "calendrier",
    "communique", "reglement", "orientation",
    "baccalaureat", "logement", "cite",
    "etudiant", "universite"
]


MAX_PAGES = 300
MAX_DEPTH = 5
MAX_FILE_SIZE = 30 * 1024 * 1024
DELAY = 1.5
TIMEOUT = 25

USER_AGENT = "UMaBotAcademicResearch/1.0"


# =========================================================
# 2. JOURNALISATION
# =========================================================

logging.basicConfig(
    filename=LOG_DIR / "collection.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    encoding="utf-8"
)


# =========================================================
# 3. SESSION HTTP
# =========================================================

session = requests.Session()

session.headers.update({
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/pdf,*/*"
})


# =========================================================
# 4. STRUCTURES DE DONNEES
# =========================================================

manifest = []
external_links = []
errors = []

visited = set()
robots_cache = {}


# =========================================================
# 5. FONCTIONS UTILITAIRES
# =========================================================

def normalize_url(url):

    if not url:
        return None

    url, _ = urldefrag(url)

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return None

    if parsed.username or parsed.password:
        return None

    return url.rstrip("/")


def is_allowed(url):

    host = (urlparse(url).hostname or "").lower()

    return host in ALLOWED_HOSTS


def is_relevant(url):

    url = unquote(url).lower()

    return any(word in url for word in KEYWORDS)


def safe_filename(name):

    name = re.sub(r'[<>:"/\\|?*]', "_", name)

    name = re.sub(r"\s+", "_", name)

    return name[:130] or "document"


def get_hash(content):

    return sha256(content).hexdigest()


def record_error(url, message):

    error = {
        "url": url,
        "error": str(message),
        "date": datetime.now(timezone.utc).isoformat()
    }

    errors.append(error)

    logging.error("%s : %s", url, message)

    print("[ERREUR]", url, ":", message)


def save_metadata(record):

    manifest.append(record)


# =========================================================
# 6. VERIFICATION ROBOTS.TXT
# =========================================================

def get_robot_parser(url):

    parsed = urlparse(url)

    host = parsed.netloc.lower()

    if host in robots_cache:
        return robots_cache[host]

    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

    parser = RobotFileParser()

    try:

        response = session.get(
            robots_url,
            timeout=TIMEOUT
        )

        if response.status_code == 200:

            parser.parse(response.text.splitlines())

        elif response.status_code in (404, 410):

            parser.parse([
                "User-agent: *",
                "Allow: /"
            ])

        else:

            parser.parse([
                "User-agent: *",
                "Disallow: /"
            ])

    except requests.RequestException as error:

        logging.warning(
            "Robots inaccessible : %s",
            error
        )

        parser.parse([
            "User-agent: *",
            "Disallow: /"
        ])

    robots_cache[host] = parser

    return parser


def allowed_by_robots(url):

    parser = get_robot_parser(url)

    return parser.can_fetch(USER_AGENT, url)


# =========================================================
# 7. EXTRACTION HTML
# =========================================================

from bs4 import BeautifulSoup


def extract_html(content, url):

    soup = BeautifulSoup(content, "html.parser")

    title = ""

    if soup.title:

        title = soup.title.get_text(
            " ",
            strip=True
        )

    # Suppression des éléments inutiles
    for element in soup([
        "script",
        "style",
        "noscript",
        "svg",
        "iframe"
    ]):

        element.decompose()

    # Priorité au contenu principal
    main = (
        soup.find("main")
        or soup.find("article")
        or soup.body
    )

    if main:

        text = main.get_text(
            "\n",
            strip=True
        )

    else:

        text = soup.get_text(
            "\n",
            strip=True
        )

    text = re.sub(r"\n{3,}", "\n\n", text)

    text = re.sub(r"[ \t]+", " ", text)

    digest = get_hash(content)

    slug = safe_filename(
        Path(urlparse(url).path).name or "accueil"
    )

    filename = f"{digest[:12]}_{slug}.txt"

    text_path = TEXT_DIR / filename

    text_path.write_text(
        text,
        encoding="utf-8"
    )

    html_filename = f"{digest[:12]}_{slug}.html"

    html_path = RAW_HTML / html_filename

    html_path.write_bytes(content)

    save_metadata({

        "url": url,
        "title": title,
        "html_file": html_filename,
        "text_file": filename,
        "type": "html",
        "sha256": digest,
        "size_bytes": len(content),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "status": "downloaded",
        "category": "a classifier",
        "relevance": is_relevant(url)

    })

    print("[PAGE]", title or url)

    return soup


# =========================================================
# 8. TELECHARGEMENT DES DOCUMENTS
# =========================================================

def download_document(url, content, headers):

    parsed = urlparse(url)

    filename = safe_filename(
        Path(unquote(parsed.path)).name
    )

    extension = Path(filename).suffix.lower()

    if extension not in DOCUMENT_EXTENSIONS:

        return

    if len(content) > MAX_FILE_SIZE:

        record_error(
            url,
            "Fichier trop volumineux"
        )

        return

    if not content:

        return

    content_type = headers.get(
        "Content-Type",
        ""
    ).lower()

    # Verification PDF
    if extension == ".pdf":

        if not content.startswith(b"%PDF-"):

            record_error(
                url,
                "Contenu PDF invalide"
            )

            return

    digest = get_hash(content)

    filename = f"{digest[:12]}_{filename}"

    destination = RAW_DOCS / filename

    if destination.exists():

        return

    destination.write_bytes(content)

    save_metadata({

        "url": url,
        "filename": filename,
        "type": extension,
        "content_type": content_type,
        "size_bytes": len(content),
        "sha256": digest,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "status": "downloaded",
        "category": "a classifier"

    })

    print("[DOCUMENT]", filename)


# =========================================================
# 9. EXTRACTION DES LIENS
# =========================================================

def extract_links(soup, current_url):

    internal = []

    for tag in soup.find_all("a", href=True):

        absolute = normalize_url(
            urljoin(current_url, tag["href"])
        )

        if not absolute:
            continue

        host = (
            urlparse(absolute).hostname or ""
        ).lower()

        extension = Path(
            urlparse(absolute).path
        ).suffix.lower()

        # Liens externes : inventaire uniquement
        if host not in ALLOWED_HOSTS:

            external_links.append({

                "source_page": current_url,
                "url": absolute,
                "label": tag.get_text(
                    " ",
                    strip=True
                ),
                "status": "a verifier"

            })

            continue

        # Documents internes
        if extension in DOCUMENT_EXTENSIONS:

            internal.append(absolute)

        elif is_allowed(absolute):

            internal.append(absolute)

    return list(set(internal))


# =========================================================
# 10. CRAWLER PRINCIPAL
# =========================================================

def crawl():

    queue = deque(
        (url, 0) for url in SEEDS
    )

    print("\n========== DEBUT DE LA COLLECTE ==========\n")

    while queue and len(visited) < MAX_PAGES:

        url, depth = queue.popleft()

        url = normalize_url(url)

        if not url or url in visited:
            continue

        if not is_allowed(url):
            continue

        if depth > MAX_DEPTH:
            continue

        path = urlparse(url).path.lower()

        blocked = [
            "/login",
            "/logout",
            "/admin",
            "/webmail",
            "/account",
            "/password",
            "/resultats",
            "/mes-notes"
        ]

        if any(item in path for item in blocked):
            continue

        if not allowed_by_robots(url):

            print("[ROBOTS] Accès non autorisé :", url)

            continue

        visited.add(url)

        try:

            time.sleep(DELAY)

            response = session.get(
                url,
                timeout=TIMEOUT,
                allow_redirects=True,
                stream=True
            )

            response.raise_for_status()

            final_url = normalize_url(response.url)

            # Ne pas suivre une redirection hors périmètre
            if not final_url or not is_allowed(final_url):
                continue

            content_length = response.headers.get(
                "Content-Length"
            )

            if content_length:

                if int(content_length) > MAX_FILE_SIZE:

                    record_error(
                        url,
                        "Réponse trop volumineuse"
                    )

                    continue

            # Lecture contrôlée du contenu
            chunks = []
            total = 0

            for chunk in response.iter_content(
                chunk_size=65536
            ):

                if not chunk:
                    continue

                total += len(chunk)

                if total > MAX_FILE_SIZE:

                    raise ValueError(
                        "Limite de taille dépassée"
                    )

                chunks.append(chunk)

            content = b"".join(chunks)

            content_type = response.headers.get(
                "Content-Type",
                ""
            ).lower()

            extension = Path(
                urlparse(final_url).path
            ).suffix.lower()

            # Document
            if extension in DOCUMENT_EXTENSIONS:

                download_document(
                    final_url,
                    content,
                    response.headers
                )

                continue

            # Page HTML
            if "text/html" not in content_type:

                print(
                    "[IGNOREE]",
                    final_url,
                    content_type
                )

                continue

            soup = extract_html(
                content,
                final_url
            )

            links = extract_links(
                soup,
                final_url
            )

            for link in links:

                if link not in visited:

                    queue.append(
                        (link, depth + 1)
                    )

        except Exception as error:

            record_error(url, error)

        finally:

            if "response" in locals():

                response.close()

    print("\n========== FIN DE LA COLLECTE ==========")

    print("Pages visitées :", len(visited))

    return visited


# =========================================================
# 11. EXPORT DES RESULTATS
# =========================================================

def export_results():

    pd.DataFrame(manifest).to_csv(
        METADATA / "manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(external_links).drop_duplicates(
        subset=["url"]
    ).to_csv(
        METADATA / "external_links_to_review.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(errors).to_csv(
        METADATA / "errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = {

        "collection_date": datetime.now(
            timezone.utc
        ).isoformat(),

        "pages_visited": len(visited),

        "elements_collected": len(manifest),

        "external_links": len(external_links),

        "errors": len(errors),

        "max_pages": MAX_PAGES,

        "max_depth": MAX_DEPTH,

        "sources": SEEDS

    }

    with open(
        METADATA / "collection_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== BILAN FINAL ==========")

    print("Pages visitées :", len(visited))

    print("Eléments collectés :", len(manifest))

    print("Liens externes :", len(external_links))

    print("Erreurs :", len(errors))

    print("\nDossier des résultats :", DATA)


# =========================================================
# 12. PROGRAMME PRINCIPAL
# =========================================================

if __name__ == "__main__":

    try:

        crawl()

    except KeyboardInterrupt:

        print("\nCollecte interrompue.")

    finally:

        export_results()
