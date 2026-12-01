import re
import time
from pathlib import Path
import pandas as pd
import requests
from bs4 import BeautifulSoup

D = Path("data")
UA = "UMaBotAcademicResearch/1.0"

# 1. CONTEXTE DES MOTS-CLES
print("=" * 70, "\nCONTEXTE DES MOTS-CLES\n" + "=" * 70)
textes = {p.stem: p.read_text(encoding="utf-8")
          for p in sorted((D / "processed/text").glob("*.txt"))}
motifs = {
    "frais": r"frais",
    "scolarité": r"scolarit",
    "visite médicale": r"visites?\s+m[ée]dicales?",
    "logement": r"logement",
    "calendrier": r"calendrier",
    "cité (mot entier)": r"\bcités?\b",
    "campus": r"campus",
}
for nom, motif in motifs.items():
    print(f"\n--- {nom} ---")
    n = 0
    for doc_id, t in textes.items():
        for mt in re.finditer(motif, t, flags=re.I):
            a, b = max(0, mt.start() - 90), min(len(t), mt.end() + 90)
            print(f"[{doc_id}] ...{t[a:b]!r}...")
            n += 1
            break          # une occurrence par page
        if n >= 8:
            break

# 2. COUCHE TEXTE DES PDF
print("\n" + "=" * 70, "\nPDF : COUCHE TEXTE\n" + "=" * 70)
try:
    import fitz
    for f in sorted((D / "raw/documents").glob("*.pdf")):
        with fitz.open(f) as pdf:
            chars = sum(len(p.get_text().strip()) for p in list(pdf)[:5])
            print(f"{f.name[:60]:60} pages={len(pdf):3d} "
                  f"car.(5 premières pages)={chars:6d} "
                  f"-> {'texte' if chars > 100 else 'SCANNÉ ?'}")
except ImportError:
    print("PyMuPDF absent : pip install pymupdf")

# 3. SOUS-DOMAINES ET DOMAINES LIES
print("\n" + "=" * 70, "\nSOUS-DOMAINES\n" + "=" * 70)
hotes = ["www.fs.univ-maroua.cm", "www.fsjp.univ-maroua.cm",
         "www.ens.univ-maroua.cm", "www.ensmip.univ-maroua.cm",
         "sekande.univ-maroua.cm", "preinscription.univ-maroua.cm",
         "www.falsh-univmaroua.cm", "www.fseguma.com"]
for h in hotes:
    print("\n" + h)
    for chemin in ["/", "/robots.txt", "/sitemap.xml"]:
        try:
            time.sleep(1.5)
            r = requests.get(f"https://{h}{chemin}", headers={"User-Agent": UA},
                             timeout=25, allow_redirects=True)
            ligne = f"  {chemin:13} {r.status_code} {len(r.content):7d} o  -> {r.url}"
            if chemin == "/" and r.ok:
                s = BeautifulSoup(r.content, "html.parser")
                titre = s.title.get_text(" ", strip=True) if s.title else ""
                for t in s(["script", "style", "noscript"]):
                    t.decompose()
                ligne += f"\n     titre: {titre[:80]} | texte: {len(s.get_text(' ', strip=True))} car."
            print(ligne)
        except requests.RequestException as e:
            print(f"  {chemin:13} ERREUR {type(e).__name__}")