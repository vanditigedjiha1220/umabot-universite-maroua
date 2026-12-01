"""
UMaBot - Extraction et préparation des documents PDF
Université de Maroua
"""

from pathlib import Path
import json
import re

import cv2
import numpy as np
import pandas as pd
import pymupdf

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None


PROJECT = Path(__file__).resolve().parent
RAW_DOCUMENTS = PROJECT / "data" / "raw" / "documents"
PDF_TEXT_DIR = PROJECT / "data" / "processed" / "text_pdf"
METADATA_DIR = PROJECT / "data" / "metadata"

PDF_TEXT_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_native_text(pdf):
    return clean_text("\n".join(
        page.get_text("text").strip()
        for page in pdf
        if page.get_text("text").strip()
    ))


def ocr_pdf(pdf, ocr):
    pages_text = []
    for page_number, page in enumerate(pdf, start=1):
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        image = cv2.imdecode(
            np.frombuffer(pix.tobytes("png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        result, _ = ocr(image)

        lines = []
        if result:
            ordered = sorted(
                result,
                key=lambda item: (
                    min(point[1] for point in item[0]),
                    min(point[0] for point in item[0]),
                ),
            )
            lines = [str(item[1]).strip() for item in ordered if item[1].strip()]

        if lines:
            pages_text.append(f"[PAGE {page_number}]\n" + "\n".join(lines))
    return clean_text("\n\n".join(pages_text))


def process_pdf(pdf_path):
    with pymupdf.open(pdf_path) as pdf:
        native_text = extract_native_text(pdf)
        method = "native"

        if len(native_text) < 100:
            if RapidOCR is None:
                raise RuntimeError("RapidOCR non installé")
            method = "ocr"
            text = ocr_pdf(pdf, RapidOCR())
        else:
            text = native_text

    text_path = PDF_TEXT_DIR / f"{pdf_path.stem}.txt"
    text_path.write_text(text, encoding="utf-8")
    return method, len(text), text_path


def main():
    pdf_files = sorted(RAW_DOCUMENTS.glob("*.pdf"))
    summary_path = METADATA_DIR / "pdf_preprocessing_summary.json"
    existing_summary = {}
    if summary_path.exists():
        for row in json.loads(summary_path.read_text(encoding="utf-8")):
            existing_summary[row["file"]] = row

    summary = []

    for pdf_path in pdf_files:
        try:
            previous = existing_summary.get(pdf_path.name)
            if (
                previous
                and previous["status"] == "ok"
                and previous["text_file"]
                and (PROJECT / previous["text_file"]).exists()
            ):
                summary.append(previous)
                print(
                    f"[PDF] {pdf_path.name}: deja traite "
                    f"({previous['method']}, {previous['text_chars']} caracteres)"
                )
                continue

            method, text_chars, text_path = process_pdf(pdf_path)
            summary.append({
                "file": pdf_path.name,
                "method": method,
                "text_chars": text_chars,
                "text_file": str(text_path.relative_to(PROJECT)).replace("\\", "/"),
                "status": "ok",
            })
            print(f"[PDF] {pdf_path.name}: {method}, {text_chars} caracteres")
        except Exception as error:
            summary.append({
                "file": pdf_path.name,
                "method": "",
                "text_chars": 0,
                "text_file": "",
                "status": f"erreur: {error}",
            })
            print(f"[ERREUR] {pdf_path.name}: {error}")

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest_path = METADATA_DIR / "manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        by_file = {row["file"]: row for row in summary}
        manifest["text_chars"] = pd.to_numeric(
            manifest["text_chars"], errors="coerce"
        )
        manifest["has_text_layer"] = manifest["has_text_layer"].astype("object")

        for index, row in manifest.iterrows():
            raw_file = str(row.get("raw_file", ""))
            filename = Path(raw_file).name
            pdf_result = by_file.get(filename)
            if not pdf_result:
                continue

            manifest.at[index, "text_file"] = pdf_result["text_file"]
            manifest.at[index, "text_chars"] = pdf_result["text_chars"]
            manifest.at[index, "has_text_layer"] = (
                True if pdf_result["method"] == "native"
                else False
            )
            manifest.at[index, "validation_status"] = "a_valider"

        manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    print(f"\nPDF traites : {len(pdf_files)}")
    print(f"Rapport : {summary_path}")


if __name__ == "__main__":
    main()
