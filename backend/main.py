import os
import io
import gc
import re
import base64
import logging
from pathlib import Path
from typing import Optional, List, Dict, Tuple

import httpx
import pandas as pd
from PIL import Image, ImageOps, ImageFilter
import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import fitz  # PyMuPDF

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="TableScan API", version="4.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OCR_API_URL      = os.getenv("OCR_API_URL",      "http://213.250.140.198:8002")
OCR_MODEL        = os.getenv("OCR_MODEL",         "PaddleOCR-VL")
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
PDF_DPI          = int(os.getenv("PDF_DPI",          "220"))


# ═══════════════════════════════════════════════════════════
#  TEMPLATE DEFINITIONS  (exact column + row structure)
# ═══════════════════════════════════════════════════════════

TEMPLATES = {
    "ACTIF": {
        "columns": [
            "Description",
            "Montants Bruts",
            "Amortissements Provisions et pertes de valeurs",
            "Net N",
            "Net N-1",
        ],
        "num_numeric": 4,
        "sections": {
            "ACTIFS NON COURANTS": [
                "Ecart d'acquisition-goodwill positif ou négatif",
                "Immobilisations Incorporelles",
                "Immobilisations corporelles",
                "Terrains",
                "Bâtiments",
                "Autres immobilisations corporelles",
                "Immobilisations en concession",
                "Immobilisations encours",
                "Immobilisations financières",
                "Titres mis en équivalence",
                "Autres participations et créances rattachées",
                "Autres titres immobilisés",
                "Prêts et autres actifs financiers non courants",
                "Impôts différés actif",
                "TOTAL ACTIF NON COURANT",
            ],
            "ACTIF COURANT": [
                "Stocks et encours",
                "Créances et emplois assimilés",
                "Clients",
                "Autres débiteurs",
                "Impôts et assimilés",
                "Autres créances et emplois assimilés",
                "Disponibilités et assimilés",
                "Placements et autres actifs financiers courants",
                "Trésorerie",
                "TOTAL ACTIF COURANT",
                "TOTAL GENERAL ACTIF",
            ],
        },
    },
    "PASSIF": {
        "columns": ["PASSIF", "N", "N-1"],
        "num_numeric": 2,
        "sections": {
            "CAPITAUX PROPRES": [
                "Capital émis",
                "Capital non appelé",
                "Primes et réserves- Réserves consolidées",
                "Ecarts de réévaluation",
                "Ecart d'équivalence",
                "Résultat net - Résultat net part du groupe",
                "Autres capitaux propres I Report à nouveau",
                "Part de la société consolidante",
                "Part des minoritaires",
                "TOTAL I",
            ],
            "PASSIFS NON-COURANTS": [
                "Emprunts et dettes financières",
                "Impôts (différés et provisionnés)",
                "Autres dettes non courantes",
                "Provisions et produits constatés d'avance",
                "TOTAL II",
            ],
            "PASSIFS COURANTS": [
                "Fournisseurs et comptes rattachés",
                "Impôts",
                "Autres dettes",
                "Trésorerie Passif",
                "TOTAL III",
                "TOTAL PASSIF (I+II+III)",
            ],
        },
    },
    "TCR": {
        "columns": [
            "Rubriques",
            "N_DEBIT",
            "N_CREDIT",
            "N-1_DEBIT",
            "N-1_CREDIT",
        ],
        "num_numeric": 4,
        "sections": {
            "CHIFFRE D'AFFAIRES": [
                "Ventes de marchandises",
                "Produits fabriqués",
                "Production vendue Prestations de services",
                "Vente de travaux",
                "Produits annexes",
                "Rabais, remises, ristournes accordés",
                "Chiffre d'affaires net des Rabais, remises, ristournes",
            ],
            "PRODUCTION": [
                "Production stockée ou déstockée",
                "Production immobilisée",
                "Subventions d'exploitation",
                "I-Production de l'exercice",
            ],
            "CONSOMMATIONS": [
                "Achats de marchandises vendues",
                "Matières premières",
                "Autres approvisionnements",
                "Variations des stocks",
                "Achats d'études et de prestations de services",
                "Autres consommations",
                "Rabais, remises, ristournes obtenus sur achats",
                "Sous-traitance générale",
                "Locations",
                "Entretien, réparations et maintenance",
                "Primes d'assurances",
                "Personnel extérieur à l'entreprise",
                "Rémunération d'intermédiaires et honoraires",
                "Publicité",
                "Déplacements, missions et réceptions",
                "Autres services",
                "Rabais, remises, ristournes obtenus sur services extérieurs",
                "II-Consommations de l'exercice",
            ],
            "VALEUR AJOUTÉE": [
                "III-Valeur ajoutée d'exploitation (I-II)",
                "Charges de personnel",
                "Impôts et taxes et versements assimilés",
                "IV-Excédent brut d'exploitation",
            ],
            "RÉSULTAT OPÉRATIONNEL": [
                "Autres produits opérationnels",
                "Autres charges opérationnelles",
                "Dotations aux amortissements",
                "Provision",
                "Pertes de valeur",
                "Reprises sur pertes de valeur et provisions",
                "V-Résultat opérationnel",
            ],
            "RÉSULTAT FINANCIER": [
                "Produits financiers",
                "Charges financières",
                "VI-Résultat financier",
                "VII-Résultat ordinaire (V+VI)",
            ],
            "RÉSULTAT NET": [
                "Eléments extraordinaires (produits)",
                "Eléments extraordinaires (Charges)",
                "VIII-Résultat extraordinaire",
                "Impôts exigibles sur résultats",
                "Impôts différés (variations) sur résultats",
                "IX - RESULTAT NET DE L'EXERCICE",
            ],
        },
    },
}

# Flat ordered row list for each template (used for scaffold + fuzzy match)
def _flat_rows(doc_type: str) -> List[str]:
    tmpl = TEMPLATES[doc_type]
    rows = []
    for section_rows in tmpl["sections"].values():
        rows.extend(section_rows)
    return rows


# ═══════════════════════════════════════════════════════════
#  IMAGE PREPROCESSING
# ═══════════════════════════════════════════════════════════

def crop_table_region(image: Image.Image) -> Image.Image:
    """
    Detect the main table region using contour analysis and crop to it.
    Falls back to original if detection fails.
    Strategy:
     1. Convert to grayscale + threshold
     2. Find the largest rectangular contour (the table border)
     3. Add small padding and crop
    """
    img_np = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # Bilateral filter to preserve edges while reducing noise
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)

    # Adaptive threshold to find lines
    thresh = cv2.adaptiveThreshold(
        filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 8
    )

    # Dilate to connect nearby table lines
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20))
    h_lines = cv2.dilate(thresh, kernel_h)
    v_lines = cv2.dilate(thresh, kernel_v)
    table_mask = cv2.bitwise_or(h_lines, v_lines)

    # Find largest contour
    contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    h, w = gray.shape
    img_area = h * w

    # Filter contours: must be > 10% of image and < 98%
    valid = [c for c in contours if 0.10 * img_area < cv2.contourArea(c) < 0.98 * img_area]
    if not valid:
        return image

    largest = max(valid, key=cv2.contourArea)
    x, y, cw, ch = cv2.boundingRect(largest)

    # Add padding
    PAD = 10
    x1 = max(0, x - PAD)
    y1 = max(0, y - PAD)
    x2 = min(w, x + cw + PAD)
    y2 = min(h, y + ch + PAD)

    # Only crop if the detected region is meaningfully smaller than full image
    if (x2 - x1) < w * 0.98 or (y2 - y1) < h * 0.98:
        return image.crop((x1, y1, x2, y2))

    return image


def enhance_for_ocr(image: Image.Image) -> Image.Image:
    """
    Multi-step enhancement pipeline tuned for scanned Algerian financial tables:
    1. Convert to grayscale
    2. Upscale if small (model works better on larger images)
    3. CLAHE for local contrast
    4. Light sharpening
    5. Gentle denoise
    Returns RGB image.
    """
    # 1. Grayscale
    gray = np.array(image.convert("L"))

    # 2. Upscale if needed (target min 1800px on longest side)
    h, w = gray.shape
    max_side = max(h, w)
    if max_side < 1800:
        scale = 1800 / max_side
        new_w = int(w * scale)
        new_h = int(h * scale)
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # 3. CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 4. Unsharp mask (sharpening)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    sharp = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)

    # 5. Gentle denoise
    denoised = cv2.fastNlMeansDenoising(sharp, h=5, templateWindowSize=7, searchWindowSize=21)

    return Image.fromarray(denoised).convert("RGB")


def preprocess(image: Image.Image, crop: bool = True) -> Image.Image:
    """Full preprocessing pipeline."""
    if crop:
        image = crop_table_region(image)
    return enhance_for_ocr(image)


# ═══════════════════════════════════════════════════════════
#  OCR API CALL
# ═══════════════════════════════════════════════════════════

def pil_to_b64(image: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def make_thumb(image: Image.Image) -> str:
    t = image.copy()
    t.thumbnail((640, 640))
    return pil_to_b64(t, "JPEG")


async def call_ocr(image: Image.Image, client: httpx.AsyncClient) -> str:
    """Send image to PaddleOCR-VL via /v1/chat/completions with table recognition prompt."""
    processed = preprocess(image, crop=True)
    data_url = f"data:image/png;base64,{pil_to_b64(processed)}"

    payload = {
        "model": OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": "Table Recognition:"},
            ],
        }],
        "temperature": 0.0,
        "max_tokens": 4096,
    }

    resp = await client.post(
        f"{OCR_API_URL}/v1/chat/completions",
        json=payload,
        timeout=180,
        headers={"Content-Type": "application/json"},
    )
    logger.info("OCR status %s | preview: %s", resp.status_code, resp.text[:300])
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"]
    logger.info("OCR result preview: %s", text[:400])
    return text


async def call_ocr_region(
    image: Image.Image,
    client: httpx.AsyncClient,
    region_type: str = "table",
) -> str:
    """
    Send a pre-cropped region to PaddleOCR-VL.
    Selects the prompt based on region_type:
      table   → "Table Recognition:"
      formula → "Formula Recognition:"
      *       → "Text Recognition:"
    Skips crop_table_region since the image is already cropped.
    """
    _PROMPTS = {
        "table":   "Table Recognition:",
        "formula": "Formula Recognition:",
    }
    prompt = _PROMPTS.get(region_type, "Text Recognition:")

    enhanced = enhance_for_ocr(image)   # enhance but don't crop again
    data_url = f"data:image/png;base64,{pil_to_b64(enhanced)}"

    payload = {
        "model": OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text",      "text": prompt},
            ],
        }],
        "temperature": 0.0,
        "max_tokens": 4096,
    }
    resp = await client.post(
        f"{OCR_API_URL}/v1/chat/completions",
        json=payload,
        timeout=180,
        headers={"Content-Type": "application/json"},
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ═══════════════════════════════════════════════════════════
#  LOCAL LAYOUT DETECTION  (OpenCV — no extra API needed)
# ═══════════════════════════════════════════════════════════
#
#  Strategy: use the same OpenCV pipeline we already have for
#  crop_table_region, but extended to detect MULTIPLE regions
#  and classify each one as "table", "text", or "header".
#
#  Classification rules (applied per contour bounding-rect):
#    • table   → contains a dense horizontal+vertical line grid
#                (detected by counting long h-lines and v-lines inside bbox)
#    • header  → tall aspect-ratio block near top-20% of page, narrow height
#    • text    → everything else
#
#  Returns a list sorted in reading order (top→bottom, left→right).
# ═══════════════════════════════════════════════════════════

def detect_layout_cv(image: Image.Image) -> List[Dict]:
    """
    Detect layout regions using OpenCV morphology and contour analysis.
    No external API required — runs entirely locally.

    Returns:
        List of region dicts sorted in reading order:
        [{"label": "table"|"text"|"header", "bbox": [x1,y1,x2,y2], "score": float}, ...]

    Falls back to a single full-image "table" region if detection fails.
    """
    img_np = np.array(image.convert("RGB"))
    h_img, w_img = img_np.shape[:2]
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # ── Step 1: find grid lines (table detector) ──────────────────────
    # Binarise
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Horizontal lines kernel: min 40px wide
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w_img // 20), 1))
    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_h)

    # Vertical lines kernel: min 20px tall
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h_img // 30)))
    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_v)

    grid_mask = cv2.bitwise_or(h_lines, v_lines)

    # ── Step 2: find candidate content blocks ─────────────────────────
    # Dilate text/content to merge nearby glyphs into blocks
    k_block = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 10))
    content_mask = cv2.dilate(binary, k_block, iterations=2)

    contours, _ = cv2.findContours(content_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_area = h_img * w_img
    MIN_AREA = img_area * 0.005   # ignore tiny noise blobs < 0.5% of page
    MAX_AREA = img_area * 0.99    # ignore full-page bounding boxes

    regions: List[Dict] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA or area > MAX_AREA:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        x1, y1, x2, y2 = x, y, x + bw, y + bh

        # ── Classify this region ──────────────────────────────────────
        # Count grid pixels inside this bbox
        roi_grid = grid_mask[y1:y2, x1:x2]
        grid_density = roi_grid.sum() / (roi_grid.size + 1)  # fraction of lit pixels

        # A region is a TABLE if it has a meaningful grid density
        # (lots of ruled lines) OR if it occupies a large horizontal strip
        aspect   = bw / (bh + 1)
        rel_y    = y1 / h_img           # 0 = top, 1 = bottom
        rel_h    = bh / h_img

        if grid_density > 0.01 or (rel_h > 0.15 and bw > w_img * 0.5):
            label = "table"
            score = min(1.0, grid_density * 50 + 0.4)
        elif rel_y < 0.15 and bh < h_img * 0.08 and aspect > 3:
            # Narrow, wide band near top → document header / title
            label = "header"
            score = 0.7
        else:
            label = "text"
            score = 0.6

        regions.append({
            "label": label,
            "bbox":  [float(x1), float(y1), float(x2), float(y2)],
            "score": round(score, 3),
        })

    if not regions:
        # Nothing detected → treat whole image as one table
        logger.warning("detect_layout_cv: no regions found, using full image")
        return [{"label": "table", "bbox": [0.0, 0.0, float(w_img), float(h_img)], "score": 1.0}]

    # ── Step 3: merge heavily-overlapping boxes of the same label ─────
    def _iou(a: List[float], b: List[float]) -> float:
        ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = (a[2]-a[0]) * (a[3]-a[1])
        area_b = (b[2]-b[0]) * (b[3]-b[1])
        union = area_a + area_b - inter
        return inter / union if union else 0.0

    merged: List[Dict] = []
    used = [False] * len(regions)
    for i, r in enumerate(regions):
        if used[i]:
            continue
        grp = [r]
        used[i] = True
        for j, s in enumerate(regions):
            if used[j] or s["label"] != r["label"]:
                continue
            if _iou(r["bbox"], s["bbox"]) > 0.3:
                grp.append(s)
                used[j] = True
        # Union of group bboxes
        x1 = min(g["bbox"][0] for g in grp)
        y1 = min(g["bbox"][1] for g in grp)
        x2 = max(g["bbox"][2] for g in grp)
        y2 = max(g["bbox"][3] for g in grp)
        merged.append({
            "label": r["label"],
            "bbox":  [x1, y1, x2, y2],
            "score": max(g["score"] for g in grp),
        })

    # Sort reading order: top→bottom primary, left→right secondary
    merged.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))

    logger.info("detect_layout_cv: %d regions → %s",
                len(merged), [r["label"] for r in merged])
    return merged


def crop_bbox(image: Image.Image, bbox: List[float], pad: int = 8) -> Image.Image:
    """Crop image to bbox=[x1,y1,x2,y2] with padding, clamped to image bounds."""
    w, h = image.size
    x1 = max(0, int(bbox[0]) - pad)
    y1 = max(0, int(bbox[1]) - pad)
    x2 = min(w, int(bbox[2]) + pad)
    y2 = min(h, int(bbox[3]) + pad)
    if x2 <= x1 or y2 <= y1:
        return image
    return image.crop((x1, y1, x2, y2))


# ═══════════════════════════════════════════════════════════
#  FULL DOCUMENT PIPELINE
#  Local Layout Detection → Region Crop → PaddleOCR-VL per region
# ═══════════════════════════════════════════════════════════

async def run_pipeline(
    image: Image.Image,
    client: httpx.AsyncClient,
    doc_type: str = "ACTIF",
) -> Dict:
    """
    Two-stage pipeline using only PaddleOCR-VL:

    Stage 1 — Local Layout Detection (OpenCV, no API call)
        Detects bounding boxes for tables, text blocks, and headers.
        Runs instantly on the server CPU.

    Stage 2 — PaddleOCR-VL per region
        Each detected region is cropped and sent to OCR-VL with the
        appropriate prompt:
          table  → "Table Recognition:"  (returns tagged <fcel>/… output)
          text   → "Text Recognition:"   (returns plain text)
          header → "Text Recognition:"   (returns plain text)

    Post-processing
        Table regions → parse_ocr_to_table / scaffold / template alignment.
        Text/header   → kept as plain text in reading order.
        The "best" table (most non-empty cells) is surfaced as merged_table.

    Returns:
    {
      "doc_type": str,
      "regions": [
        {
          "index":        int,
          "label":        "table" | "text" | "header",
          "score":        float,        # layout confidence
          "bbox":         [x1,y1,x2,y2],
          "raw_text":     str,          # raw OCR-VL output
          "content_type": "table" | "text",
          "table":        dict | None,  # structured table (table regions only)
          "text":         str  | None,  # plain text (text/header regions)
          "thumbnail":    str,          # base64 JPEG of the cropped region
        }, ...
      ],
      "merged_table":    dict | None,   # best table across all regions
      "full_text":       str,           # all non-table text in reading order
      "region_count":    int,
    }
    """
    # ── Stage 1: local layout detection ───────────────────────────────
    layout_regions = detect_layout_cv(image)

    # ── Stage 2: OCR-VL per region ────────────────────────────────────
    region_results: List[Dict] = []

    for idx, region in enumerate(layout_regions):
        label  = region["label"]
        bbox   = region["bbox"]
        score  = region["score"]

        cropped = crop_bbox(image, bbox)
        thumb   = make_thumb(cropped)

        try:
            raw_text = await call_ocr_region(cropped, client, region_type=label)
        except Exception as exc:
            logger.error("OCR-VL failed for region %d (%s): %s", idx, label, exc)
            raw_text = ""

        # ── Post-process ───────────────────────────────────────────────
        if label == "table":
            table = parse_ocr_to_table(raw_text, doc_type)
            region_results.append({
                "index": idx, "label": label, "score": score, "bbox": bbox,
                "raw_text": raw_text, "content_type": "table",
                "table": table, "text": None, "thumbnail": thumb,
            })
        else:
            # text or header → plain text
            region_results.append({
                "index": idx, "label": label, "score": score, "bbox": bbox,
                "raw_text": raw_text, "content_type": "text",
                "table": None, "text": raw_text, "thumbnail": thumb,
            })

        gc.collect()

    # ── Pick best table ────────────────────────────────────────────────
    table_regions = [r for r in region_results if r["content_type"] == "table"]

    def _nonempty(t: Optional[Dict]) -> int:
        if not t:
            return 0
        return sum(1 for row in t.get("rows", []) for v in row[1:] if v)

    merged_table: Optional[Dict] = None
    if len(table_regions) == 1:
        merged_table = table_regions[0]["table"]
    elif len(table_regions) > 1:
        merged_table = max(
            (r["table"] for r in table_regions if r["table"]),
            key=_nonempty,
            default=None,
        )

    # ── Fallback: if no table regions or all empty, OCR the full image ─
    if _nonempty(merged_table) == 0:
        logger.info("run_pipeline: no table regions with data, falling back to full-image OCR")
        try:
            raw_fallback = await call_ocr(image, client)
            merged_table = parse_ocr_to_table(raw_fallback, doc_type)
            # Inject as a synthetic region so the caller can see raw_text
            region_results.append({
                "index": len(region_results), "label": "table", "score": 0.5,
                "bbox": [0.0, 0.0, float(image.width), float(image.height)],
                "raw_text": raw_fallback, "content_type": "table",
                "table": merged_table, "text": None,
                "thumbnail": make_thumb(image),
            })
        except Exception as exc:
            logger.error("run_pipeline fallback OCR failed: %s", exc)

    full_text = "\n".join(
        r["text"] for r in region_results
        if r["content_type"] == "text" and r["text"]
    )

    return {
        "doc_type":     doc_type,
        "regions":      region_results,
        "merged_table": merged_table,
        "full_text":    full_text,
        "region_count": len(layout_regions),
    }


# ═══════════════════════════════════════════════════════════
#  TAGGED TEXT PARSER  (<fcel>/<lcel>/<ecel>/<ucel>/<nl>)
# ═══════════════════════════════════════════════════════════

# PaddleOCR-VL table recognition tags:
#   <fcel> = first cell in row
#   <lcel> = last cell in row
#   <ecel> = empty cell
#   <ucel> = unit/regular cell
#   <nl>   = newline (row separator)

CELL_TAG = re.compile(r'<(fcel|lcel|ecel|ucel)>')
NL_TAG   = re.compile(r'<nl>')

def parse_tagged(text: str) -> List[List[str]]:
    """
    Parse PaddleOCR-VL tagged table output into a 2-D list of strings.
    Each inner list is one row, cells may be empty strings.
    """
    rows: List[List[str]] = []
    current_row: List[str] = []

    # Split on <nl> first to get rows
    row_chunks = NL_TAG.split(text.strip())

    for chunk in row_chunks:
        chunk = chunk.strip()
        if not chunk:
            if current_row:
                rows.append(current_row)
                current_row = []
            continue

        # Split this row chunk on cell tags
        parts = CELL_TAG.split(chunk)
        # parts = [text_before_first_tag, tag1, text1, tag2, text2, ...]
        cells = []
        i = 1  # skip leading text before first tag
        while i < len(parts):
            tag  = parts[i] if i < len(parts) else ""
            val  = parts[i + 1].strip() if i + 1 < len(parts) else ""
            if tag == "ecel":
                cells.append("")   # explicitly empty cell
            else:
                cells.append(val)
            i += 2

        if cells:
            rows.append(cells)

    if current_row:
        rows.append(current_row)

    return [r for r in rows if any(c for c in r)]  # drop fully empty rows


# ═══════════════════════════════════════════════════════════
#  NUMBER EXTRACTION + CLEANING
# ═══════════════════════════════════════════════════════════

# Algerian / French accounting numbers:
#   Thousands separators: spaces ("1 234 567") or dots ("1.234.567")
#   Decimal separator:    comma ("699 541 847,40")
#   Negative:             leading minus ("-1 234")
#
# Strategy: match a digit sequence that may contain inner spaces/dots
# (thousands seps) AND optionally a comma + decimal digits at the end.
#
# Pattern breakdown:
#   -?              optional leading minus
#   \d+             at least one digit
#   (?:[\s.]\d+)*  zero or more  (space-or-dot + digits) groups  → thousands
#   (?:,\d+)?       optional comma + digits                       → decimal part
NUMBER_RE = re.compile(
    r'-?'               # optional minus
    r'\d+'              # integer part start
    r'(?:[\s.]\d+)*'   # thousands groups (space or dot separated)
    r'(?:,\d+)?'        # optional French decimal (comma)
)

# Variant used when comma is a thousands separator (not decimal).
# Matches "13,368,507", "756,303", "67,595,748" as single tokens.
NUMBER_RE_COMMA_THOUSANDS = re.compile(
    r'-?'               # optional minus
    r'\d+'              # integer part start
    r'(?:[,\s.]\d+)*'  # thousands groups: comma OR space OR dot separated
)


def detect_comma_convention(raw_text: str) -> bool:
    """
    Scan raw OCR text and decide whether commas are thousands separators.

    Rule:
      • If ANY numeric token contains 2+ digit-flanked commas (e.g. "13,368,507")
        → comma is a thousands separator throughout this document (return True).
        Single-comma values like "756,303" are then ALSO thousands (= 756 303).
      • Otherwise → standard French convention: one trailing comma = decimal
        separator (e.g. "699 541,40")  (return False).
    """
    # One match with 2+ comma groups is enough to flip the whole document
    if re.search(r'\d(?:,\d+){2,}', raw_text):
        return True
    return False


def clean_num(raw: str, comma_as_thousands: bool = False) -> str:
    """
    Normalise a raw Algerian accounting number to a plain numeric string.
    Keeps the decimal comma (converts to dot for standard float notation).

    comma_as_thousands=True  → treat ALL commas as thousands separators:
        "13,368,507" → "13368507"    "756,303" → "756303"
    comma_as_thousands=False (default) → standard French convention:
        one trailing comma = decimal:  "699 541,40" → "699541.40"
        no comma or non-decimal comma  → strip spaces/dots only.

    Examples (default mode):
        "699 541 847,40"  → "699541847.40"
        "1 135 228 500,27" → "1135228500.27"
        "38 036 312 833"   → "38036312833"
        "232.519.736"      → "232519736"
    Examples (comma_as_thousands=True):
        "13,368,507"  → "13368507"
        "756,303"     → "756303"
        "67,595,748"  → "67595748"
    """
    s = raw.strip()

    if comma_as_thousands:
        # Remove ALL separators (comma, space, dot) — they are all thousands seps
        result = re.sub(r'[,\s.]', '', s)
    else:
        # Detect whether comma is decimal separator:
        # It is decimal if it appears exactly once AND is followed by 1-2 digits at end.
        has_decimal_comma = bool(re.search(r',\d{1,2}$', s))

        if has_decimal_comma:
            # Split integer part and decimal part
            int_part, dec_part = s.rsplit(',', 1)
            # Remove thousands separators (spaces and dots) from integer part
            int_part = re.sub(r'[\s.]', '', int_part)
            # Remove any non-digit from decimal part
            dec_part = re.sub(r'\D', '', dec_part)
            result = f"{int_part}.{dec_part}"
        else:
            # No decimal — remove all spaces and dots (thousands seps only)
            result = re.sub(r'[\s.]', '', s)

    # Final safety: keep only digits, dot, leading minus
    result = re.sub(r'[^\d.\-]', '', result)
    return result or raw.strip()


def _split_greedy_match(m: str) -> List[str]:
    """
    NUMBER_RE is intentionally greedy so it captures space-separated thousands
    groups ("26 563 402"). But that same greediness causes it to merge two
    separate numbers when they happen to be adjacent ("5000000 5000000" →
    one match) or to straddle a footnote ref ("26 12024").

    Rule: in a space-separated match, every group AFTER the first must be
    exactly 3 digits to qualify as a thousands separator.  If any group fails
    that check we split at that boundary, yielding two independent tokens.

    Dot-separated groups must also be exactly 3 digits; if they are not, the
    whole match is returned as-is (rare edge case).
    """
    m = m.strip()
    # No separator at all in the integer body → nothing to split
    if not re.search(r'[\s.]', re.sub(r',\d+$', '', m)):
        return [m]

    # Peel off the optional decimal tail  ",XX"
    dec_match = re.search(r',\d+$', m)
    dec_tail  = dec_match.group(0) if dec_match else ''
    body      = m[:dec_match.start()] if dec_match else m

    # Dot-separated thousands (e.g. "232.519.736")
    if '.' in body:
        parts = body.split('.')
        if all(re.fullmatch(r'\d{3}', p) for p in parts[1:]):
            return [m]   # valid dot-thousands, keep as one token
        return [body + dec_tail]   # unexpected; return unmodified

    # Space-separated: validate each group after the first is exactly 3 digits
    parts   = body.split(' ')
    tokens: List[str] = []
    current = parts[0]
    for p in parts[1:]:
        if re.fullmatch(r'\d{3}', p):
            current += ' ' + p   # valid thousands group → keep in current token
        else:
            tokens.append(current)   # close current token
            current = p              # start a new one
    tokens.append(current + dec_tail)
    return tokens


def _is_date_token(raw: str) -> bool:
    """
    Return True if `raw` looks like a date/year value rather than an
    accounting number.  Covers OCR artefacts seen in Algerian financial docs:

      • 4-digit year alone:      2024, 2023 …
      • Glued day+year (5-6d):   12024 (-> 1/2024), 52024, 312024 ...

    We intentionally do NOT flag 8-digit or 6-digit numbers here:
      - 8-digit: "20708430" = 20,708,430 DZD is a perfectly valid balance
        and would be wrongly dropped by a (19|20)[0-9]{6} pattern.
      - 6-digit: "302023" = 302,023 DZD could be a real accounting value.
    Dates in Algerian financial statements appear as "D/M/YYYY" or the
    garbled OCR form "D MA1 YYYY" — the month-abbr check in _is_noise_label
    handles those at the row level.
    """
    compact = re.sub(r'[\s.]', '', raw)
    if re.fullmatch(r'(19|20)\d{2}', compact):         return True   # YYYY alone
    if re.fullmatch(r'\d{1,2}(19|20)\d{2}', compact): return True   # D/YYYY or DD/YYYY glued
    return False


def _is_plausible_accounting_number(raw: str, cell_context: str) -> bool:
    """
    Return False for values that are clearly NOT accounting amounts:

    1. Date-like tokens (handled by _is_date_token).
    2. Short values (≤ 4 digits) inside a mixed text+number cell.
       In the Algerian financial tables we process, all real accounting values
       are ≥ 5 digits.  A short number adjacent to alphabetic text is a
       footnote ref or OCR noise (e.g. "26" in "Ecart d'équivalence 26").
       Exception: if the entire cell is purely numeric, even short values are
       kept (they would never appear mixed with label text).

    `cell_context` — the full original cell string.
    `raw`          — a single token from _split_greedy_match (not yet cleaned).
    """
    if _is_date_token(raw):
        return False

    compact    = re.sub(r'[\s.]', '', raw)
    digit_count = len(re.sub(r'\D', '', compact))
    cell_has_alpha = bool(re.search(r'[A-Za-zÀ-öø-ÿ]', cell_context))
    if cell_has_alpha and digit_count <= 4:
        return False

    return True


def extract_numbers_from_cell(cell: str, comma_as_thousands: bool = False) -> List[str]:
    """
    Return list of cleaned accounting numbers found in a cell string.

    comma_as_thousands=True  → commas are thousands separators; use
        NUMBER_RE_COMMA_THOUSANDS which matches them as part of the number.
    comma_as_thousands=False → standard mode; NUMBER_RE treats comma as
        optional French decimal suffix.

    Pipeline:
      1. Run the appropriate NUMBER_RE variant to get raw matches.
      2. Post-process each match with _split_greedy_match to separate numbers
         that were merged because of the greedy space-group rule.
      3. Filter each token with _is_plausible_accounting_number.
      4. Normalise survivors with clean_num (passing the same flag).
    """
    if not cell:
        return []

    regex = NUMBER_RE_COMMA_THOUSANDS if comma_as_thousands else NUMBER_RE
    greedy_matches = regex.findall(cell)
    raw_tokens: List[str] = []
    for m in greedy_matches:
        raw_tokens.extend(_split_greedy_match(m.strip()))

    result = []
    for tok in raw_tokens:
        tok = tok.strip()
        if not tok:
            continue
        if not _is_plausible_accounting_number(tok, cell):
            continue
        result.append(clean_num(tok, comma_as_thousands=comma_as_thousands))
    return result


# Raw number pattern for label stripping (covers both separator styles)
_NUM_STRIP_RE = re.compile(
    r'-?\d+(?:[,\s.]\d+)*'
)


def split_label_and_numbers(cell: str, comma_as_thousands: bool = False) -> Tuple[str, List[str]]:
    """
    Split a cell text into (label_text, [number, ...]).

    Only numbers that pass _is_plausible_accounting_number are extracted.
    Everything else (dates, footnote-ref digits, noise) stays in the label.

    Parenthesised footnote refs like (1), (I+II+III) are always kept as label
    text and never extracted as numbers.
    """
    FOOTNOTE_RE = re.compile(r'\([^)]{1,20}\)')

    footnotes = FOOTNOTE_RE.findall(cell)
    masked    = FOOTNOTE_RE.sub('\x00FN\x00', cell)

    nums = extract_numbers_from_cell(masked, comma_as_thousands=comma_as_thousands)

    # Strip from the label only the tokens we actually extracted as numbers.
    label_masked = masked
    for n_cleaned in nums:
        def _make_remover(target: str, cat: bool = comma_as_thousands):
            def _remover(m: re.Match) -> str:
                raw = m.group(0)
                for tok in _split_greedy_match(raw.strip()):
                    tok = tok.strip()
                    if _is_plausible_accounting_number(tok, masked) and clean_num(tok, comma_as_thousands=cat) == target:
                        if not _remover.__dict__.get('_done'):
                            _remover._done = True
                            return raw.replace(tok, '', 1)
                return raw
            return _remover
        label_masked = _NUM_STRIP_RE.sub(_make_remover(n_cleaned), label_masked)

    for fn in footnotes:
        label_masked = label_masked.replace('\x00FN\x00', fn, 1)

    label = re.sub(r'\s+', ' ', label_masked).strip()
    return label, nums


# ═══════════════════════════════════════════════════════════
#  FUZZY ROW LABEL MATCHING
# ═══════════════════════════════════════════════════════════

def _norm(s: str) -> str:
    return re.sub(r'[\s\-_\'\'«»()\[\]]+', '', s.lower())

def similarity(a: str, b: str) -> float:
    from difflib import SequenceMatcher
    return SequenceMatcher(None, _norm(a), _norm(b)).ratio()

def best_match_label(label: str, candidates: List[str]) -> Tuple[int, float]:
    best_i, best_s = -1, 0.0
    for i, c in enumerate(candidates):
        s = similarity(label, c)
        if s > best_s:
            best_s = s
            best_i = i
    return best_i, best_s


# ═══════════════════════════════════════════════════════════
#  COLUMN MAPPER  (core logic)
# ═══════════════════════════════════════════════════════════

def _is_header_row(cells: List[str], doc_type: str) -> bool:
    """Return True if this row looks like a column-header row (skip it)."""
    combined = " ".join(cells).lower()
    header_keywords = {
        "ACTIF":  ["montants", "bruts", "amortissement", "provisions", "pertes"],
        "PASSIF": ["passif", "capitaux", "n-1"],
        "TCR":    ["rubriques", "debit", "credit", "débit", "crédit"],
    }
    kws = header_keywords.get(doc_type, [])
    hits = sum(1 for kw in kws if kw in combined)
    return hits >= 2


# Month abbreviations seen in Algerian/French date strings (OCR may mangle them).
# "MA1" and "MA0" are common PaddleOCR misreads of month abbreviations.
_MONTH_ABBR_RE = re.compile(
    r'\b(jan|fev|fév|mar|avr|mai|juin|juil|jul|aou|ao\u00fb|sep|oct|nov|dec|d\u00e9c'
    r'|ma1|ma0|jui)\b',
    re.IGNORECASE
)


def _is_noise_label(label: str) -> bool:
    """
    Return True when `label` is purely a date, a garbled date fragment, or
    OCR noise with no real financial label text — so the row should be dropped.

    Criteria (any one → noise):
    1. Contains a month abbreviation (real or OCR-mangled: MA1, MA0, JUI …).
    2. After stripping digits, spaces, and punctuation, only single-char or
       two-char alphabetic fragments remain (no real words).
    3. Nothing alphabetic remains at all (pure digit/punctuation string).
    """
    if _MONTH_ABBR_RE.search(label):
        return True

    alpha_only = re.sub(r'[\d\s\-./\\|_,;:\'"]+', '', label)
    alpha_words = [w for w in re.split(r'[^A-Za-z\u00C0-\u00F6\u00F8-\u00FF]+', alpha_only) if w]
    if not alpha_words:
        return True
    if all(len(w) <= 2 for w in alpha_words):
        return True

    return False


# ═══════════════════════════════════════════════════════════
#  COLUMN ASSIGNMENT HELPERS  (v2 — compact-non-empty)
# ═══════════════════════════════════════════════════════════

def _is_dash_cell(cell: str) -> bool:
    """Return True when the cell is an explicit dash meaning zero / not applicable."""
    return cell.strip() in ("-", "–", "—", "−")


def _is_zero_amort_cell(cell: str) -> bool:
    """
    Return True when the cell is a literal "0" that represents zero amortissement.
    In Algerian BILAN ACTIF, the Amortissements column is sometimes printed as "0"
    (not left blank) when the asset has no depreciation.  We must not treat this
    zero as a Net value.
    """
    return cell.strip() == "0"


def _compact_numeric_cells(value_cells: List[str]) -> List[str]:
    """
    Strip phantom empty columns introduced by:
      - <ecel> tags that sit between two real value cells
      - Year-header column leakage (model adds extra column from N / N-1 header)

    Keep only cells with real content. Truly empty strings are dropped.
    Dash cells are kept as "" (they mark an explicit zero/N-A slot in TCR).
    """
    result = []
    for cell in value_cells:
        stripped = cell.strip()
        if not stripped:
            continue           # true <ecel> — no column slot consumed
        if _is_dash_cell(stripped):
            result.append("")  # explicit N-A marker — keep as empty slot
            continue
        result.append(stripped)
    return result


def _assign_actif_3values(v0: str, v1: str, v2: str) -> List[str]:
    """
    ACTIF 3-value disambiguation: given [v0, v1, v2] decide which layout:

    Case A — [Bruts, Amort, Net_N] with Net_N-1 absent:
        Accounting identity holds: v0 - v1 ≈ v2
        Output: [v0, v1, v2, ""]

    Case B — [Bruts, Net_N, Net_N1] with Amort zero/absent:
        Identity does NOT hold (v0 - v1 ≠ v2).
        Output: [v0, "", v1, v2]

    This replaces the old blind heuristic (n0 > n1*2) which silently
    put Amort values into the Net_N slot when exactly 3 values appeared.
    """
    try:
        b = float(v0.replace(",", "."))
        x = float(v1.replace(",", "."))
        y = float(v2.replace(",", "."))
        tolerance = max(1.0, b * 0.002)   # 0.2% for OCR rounding
        if abs((b - x) - y) <= tolerance:
            return [v0, v1, v2, ""]       # Case A: identity holds
        else:
            return [v0, "", v1, v2]       # Case B: identity fails → Amort absent
    except (ValueError, AttributeError):
        return [v0, "", v1, v2]           # Default to Case B on parse error


def _assign_actif_2values(v0: str, v1: str) -> List[str]:
    """
    ACTIF 2-value disambiguation: given [v0, v1] decide which layout:

    Case A — [Bruts, Amort] with Net = 0 (fully amortised asset):
        Bruts == Amort  →  Net N = Bruts - Amort = 0
        This happens when the <ecel> trailing cells are compacted away,
        e.g. raw: ['280 000', '280 000', '', '']
        Output: [v0, v1, "", ""]

    Case B — [Net N, Net N-1] with Bruts/Amort absent:
        Two values that are NOT equal (or both look like net figures).
        Output: ["", "", v0, v1]

    Heuristic: if v0 == v1 numerically, that is the classic "fully
    amortised" pattern (Bruts = Amort).  Otherwise treat as Net columns.
    """
    try:
        n0 = float(v0.replace(",", "."))
        n1 = float(v1.replace(",", "."))
        if abs(n0 - n1) < max(1.0, n0 * 0.002):   # equal within 0.2% OCR tolerance
            return [v0, v1, "", ""]                 # Case A: Bruts + Amort
    except (ValueError, AttributeError):
        pass
    return ["", "", v0, v1]                         # Case B: Net N + Net N-1


def _assign_actif_columns(nums: List[str]) -> List[str]:
    """
    ACTIF: [Montants Bruts, Amortissements, Net N, Net N-1]

    Handles all count variants produced by OCR:
      0 → all empty
      1 → only Net N visible            → ["", "", num, ""]
      2 → smart disambiguation          → _assign_actif_2values()
            • v0 == v1  → [Bruts, Amort, "", ""]   (fully amortised, Net=0)
            • v0 != v1  → ["", "", Net_N, Net_N-1]
      3 → smart disambiguation          → _assign_actif_3values()
      4 → perfect                       → as-is
      5+→ phantom extras, trim to 4
    """
    n = len(nums)
    if n == 0:
        return ["", "", "", ""]
    if n == 1:
        return ["", "", nums[0], ""]
    if n == 2:
        return _assign_actif_2values(nums[0], nums[1])
    if n == 3:
        return _assign_actif_3values(nums[0], nums[1], nums[2])
    if n == 4:
        return nums
    return nums[:4]   # 5+: drop phantom extras


def _assign_passif_columns(nums: List[str]) -> List[str]:
    """PASSIF: [N, N-1]"""
    n = len(nums)
    if n >= 2:
        return nums[:2]
    if n == 1:
        return [nums[0], ""]
    return ["", ""]


def _assign_tcr_columns(value_cells: List[str]) -> List[str]:
    """
    TCR half: [DEBIT, CREDIT]

    Dash "-" means "zero on this side". Preserves positional order
    so the first non-empty cell becomes DEBIT and the second CREDIT.
    """
    slots = []
    for cell in value_cells:
        stripped = cell.strip()
        if not stripped:
            continue
        if _is_dash_cell(stripped):
            slots.append("")
        else:
            cell_nums = extract_numbers_from_cell(stripped)
            slots.append(cell_nums[0] if cell_nums else "")

    if len(slots) >= 2:
        return slots[:2]
    if len(slots) == 1:
        first_real = next((c.strip() for c in value_cells if c.strip()), "")
        if _is_dash_cell(first_real):
            return ["", slots[0]]   # DEBIT was dash → value is CREDIT
        return [slots[0], ""]
    return ["", ""]


def _is_plausible_single_digit(raw: str, all_extracted: List[str]) -> bool:
    """
    Return False for isolated single-digit values (1-3 digits) that appear
    alone in all numeric cols — they are almost always OCR noise (footnote refs,
    page numbers, section marks) rather than real accounting values in DZD.
    Exception: if other numeric columns in the row already have real values,
    a small value could be legitimate (e.g. "0" amortissement).
    """
    compact = re.sub(r"[^\d]", "", raw)
    if len(compact) <= 2 and not any(
        len(re.sub(r"[^\d]", "", v)) > 3 for v in all_extracted if v != raw
    ):
        return False
    return True


def _is_repeated_concat(raw: str) -> bool:
    """
    Detect concatenated repetitions like "246960246960246960" which arise when
    a single value "246 960" appears in 3 adjacent header-bleed columns and
    NUMBER_RE greedily merges them into one 18-digit token.

    Heuristic: the string is a repeating pattern of a short sub-sequence.
    """
    s = str(raw)
    n = len(s)
    if n < 10:
        return False
    # Try sub-lengths from 3 to n//2
    for sub_len in range(3, n // 2 + 1):
        if n % sub_len == 0:
            sub = s[:sub_len]
            if sub * (n // sub_len) == s:
                return True
    return False


# ═══════════════════════════════════════════════════════════
#  NULL PLACEHOLDER  ("-" / "—" / "–" as explicit empty cell)
# ═══════════════════════════════════════════════════════════

def _is_null_placeholder(cell: str) -> bool:
    """
    Return True if `cell` is a standalone dash meaning "not applicable / zero".
    These must consume ONE column slot to keep subsequent values aligned.

    Examples:
        "-"   → True    "-1 234 567" → False (has digits)
        "—"   → True    "- some text" → False (has alpha)
        "–"   → True
    """
    s = cell.strip()
    if not s:
        return False
    if re.search(r'\d', s):
        return False
    return bool(re.fullmatch(r'[\-\u2013\u2014\s]+', s))


# ═══════════════════════════════════════════════════════════
#  COLUMN MAPPER  (OCR raw grid → template-aligned rows)
# ═══════════════════════════════════════════════════════════

def map_to_template(grid: List[List[str]], doc_type: str,
                    comma_as_thousands: bool = False,
                    positional: bool = False) -> Dict:
    """
    Convert a raw OCR grid into template-aligned rows.

    For each non-header row:
      1. cell[0] → label candidate  (may contain an embedded number)
      2. cells[1:] → value cells

    TCR / _TCR_HALF:
      Standalone dash cells are null placeholders that occupy one column slot.
      This preserves DEBIT/CREDIT alignment even when one side is "-".

      When positional=True (tagged OCR output), every cell in the row is
      a deliberate column slot — including empty strings from <ecel> tags.
      Empty cells must therefore consume a slot rather than be skipped,
      so that N_DEBIT/N_CREDIT/N-1_DEBIT/N-1_CREDIT stay correctly aligned.

      When positional=False (plain-text fallback), empty strings are phantom
      gaps with no positional meaning and are skipped as before.

    ACTIF / PASSIF:
      Phantom <ecel> empties are compacted away, then values are assigned to
      the correct column slots via _assign_*_columns().

    comma_as_thousands: when True, commas in numbers are thousands separators
      (e.g. "13,368,507" → 13368507).  Detected document-wide by
      detect_comma_convention() before this function is called.

    Returns {"headers": [...], "rows": [[label, v1, v2, ...], ...]}
    """
    tmpl  = TEMPLATES[doc_type]
    cols  = tmpl["columns"]
    n_num = tmpl["num_numeric"]
    is_tcr = doc_type in ("TCR", "_TCR_HALF")

    result_rows: List[List[str]] = []

    for row in grid:
        if not row:
            continue
        if _is_header_row(row, doc_type):
            continue

        first_cell = row[0] if row else ""
        desc_label, nums_in_first = split_label_and_numbers(
            first_cell, comma_as_thousands=comma_as_thousands)
        value_cells = row[1:]

        if is_tcr:
            # Preserve positional slots: dash → empty slot
            # When positional=True (tagged output): empty string from <ecel>
            # also consumes a slot — it represents a real empty column.
            # When positional=False (plain-text fallback): empty strings are
            # phantom gaps with no positional meaning and are skipped.
            all_nums: List[str] = list(nums_in_first)
            for vc in value_cells:
                vc_s = vc.strip()
                if not vc_s:
                    if positional:
                        all_nums.append("")   # <ecel> → real empty slot
                    # else: phantom gap → skip (old behaviour)
                    continue
                if _is_null_placeholder(vc_s):
                    all_nums.append("")   # explicit dash → empty slot
                    continue
                cell_nums = extract_numbers_from_cell(
                    vc_s, comma_as_thousands=comma_as_thousands)
                if cell_nums:
                    all_nums.extend(cell_nums)
                elif not desc_label:
                    desc_label = vc_s

            while len(all_nums) < n_num:
                all_nums.append("")
            nums = all_nums[:n_num]

        else:
            # ACTIF / PASSIF: try positional first, fall back to compact+assign
            #
            # Positional path: OCR emitted exactly n_num value cells (including
            # <ecel> slots).  Their column positions are authoritative — e.g.
            #   <ecel><ecel><ecel><fcel>97 695 176
            # means [Bruts="", Amort="", Net_N="", Net_N-1=97695176].
            # We use this path when no number leaked into the label cell AND
            # the value_cells count equals n_num exactly.
            #
            # Compact+assign path: OCR produced more or fewer cells than
            # expected (phantom extras, merged columns, header bleed) — use
            # the original heuristic assignment logic.

            positional_used = False
            if not nums_in_first and len(value_cells) == n_num:
                # All value cells are positional; extract number-or-empty per slot
                pos_nums: List[str] = []
                for vc in value_cells:
                    vc_s = vc.strip()
                    if not vc_s or _is_dash_cell(vc_s):
                        pos_nums.append("")
                        continue
                    cell_nums = extract_numbers_from_cell(
                        vc_s, comma_as_thousands=comma_as_thousands)
                    if cell_nums:
                        pos_nums.append(cell_nums[0])
                    elif not desc_label:
                        desc_label = vc_s
                        pos_nums.append("")
                    else:
                        pos_nums.append("")

                # Sanity: reject if position-read gives more real values than
                # the compact path would — that means phantom columns snuck in.
                n_real_pos = sum(1 for v in pos_nums if v)
                compacted_check = _compact_numeric_cells(value_cells)
                n_real_compact = sum(
                    1 for vc in compacted_check
                    for _ in extract_numbers_from_cell(
                        vc, comma_as_thousands=comma_as_thousands)
                )
                if n_real_pos == n_real_compact:
                    pos_nums = [v for v in pos_nums
                                if not v or _is_plausible_single_digit(v, pos_nums)]
                    pos_nums = [v for v in pos_nums if not _is_repeated_concat(v)]
                    # Pad / trim to n_num (should already be exact)
                    while len(pos_nums) < n_num:
                        pos_nums.append("")
                    nums = pos_nums[:n_num]
                    positional_used = True

            if not positional_used:
                compacted = _compact_numeric_cells(value_cells)
                raw_nums: List[str] = list(nums_in_first)
                for vc in compacted:
                    vc_s = vc.strip()
                    if not vc_s:
                        raw_nums.append("")
                        continue
                    cell_nums = extract_numbers_from_cell(
                        vc_s, comma_as_thousands=comma_as_thousands)
                    if cell_nums:
                        raw_nums.extend(cell_nums)
                    elif not desc_label:
                        desc_label = vc_s

                raw_nums = [v for v in raw_nums
                            if not v or _is_plausible_single_digit(v, raw_nums)]
                raw_nums = [v for v in raw_nums if not _is_repeated_concat(v)]

                if doc_type == "ACTIF":
                    nums = _assign_actif_columns(raw_nums)
                else:
                    nums = _assign_passif_columns(raw_nums)

        if not desc_label.strip() or _is_noise_label(desc_label):
            continue

        result_rows.append([desc_label] + nums)

    return {"headers": cols, "rows": result_rows}


# ═══════════════════════════════════════════════════════════
#  SCAFFOLD BUILDER  (fills in rows from template, merges OCR values)
# ═══════════════════════════════════════════════════════════

def scaffold_table(ocr_rows: List[List[str]], doc_type: str) -> Dict:
    """
    Build a complete table with ALL template rows, filling values from OCR.
    Uses fuzzy matching to align OCR rows to template rows.
    Rows in the template that got no OCR match stay empty.
    """
    tmpl = TEMPLATES[doc_type]
    cols = tmpl["columns"]
    n_num = tmpl["num_numeric"]
    all_labels = _flat_rows(doc_type)

    # Build a lookup: normalized_label → [nums] from OCR
    ocr_lookup: Dict[str, List[str]] = {}
    for row in ocr_rows:
        if not row:
            continue
        desc = row[0].strip()
        nums = row[1:]
        if desc:
            ocr_lookup[_norm(desc)] = nums

    result_rows: List[List[str]] = []
    used_ocr_keys = set()

    for label in all_labels:
        label_norm = _norm(label)

        # Try exact match first
        if label_norm in ocr_lookup and label_norm not in used_ocr_keys:
            nums = ocr_lookup[label_norm]
            used_ocr_keys.add(label_norm)
        else:
            # Fuzzy match among unused OCR rows
            candidates = [k for k in ocr_lookup if k not in used_ocr_keys]
            best_key, best_score = "", 0.0
            for k in candidates:
                s = similarity(label, k)  # compare original vs original via norm inside
                if s > best_score:
                    best_score = s
                    best_key = k
            if best_score >= 0.55 and best_key:
                nums = ocr_lookup[best_key]
                used_ocr_keys.add(best_key)
            else:
                nums = []

        # Pad/trim
        while len(nums) < n_num:
            nums.append("")
        nums = nums[:n_num]

        result_rows.append([label] + nums)

    return {"headers": cols, "rows": result_rows}


# ═══════════════════════════════════════════════════════════
#  TOP-LEVEL PARSER
# ═══════════════════════════════════════════════════════════

def parse_ocr_to_table(raw_text: str, doc_type: str) -> Dict:
    """
    Full pipeline:
    1. Detect comma convention for this document (thousands vs decimal).
    2. Parse tagged output → raw grid.
    3. Map raw grid to template columns (label + N numeric values).
    4. Scaffold: fill all template rows, align via fuzzy match.
    Returns {headers, rows}

    Comma convention (detected once per document, applied everywhere):
      • Any value with 2+ digit-flanked commas (e.g. "13,368,507") →
        comma is a thousands separator throughout: "756,303" → 756303.
      • Otherwise → French decimal convention: "699,40" → 699.40.
    """
    raw_text = raw_text.strip()
    if not raw_text:
        return {"headers": TEMPLATES[doc_type]["columns"], "rows": []}

    # ── Step 1: detect comma convention ───────────────────────────────
    comma_as_thousands = detect_comma_convention(raw_text)
    if comma_as_thousands:
        logger.info("parse_ocr_to_table: comma-as-thousands detected for this document")

    # ── Step 2: parse tagged output → raw grid ─────────────────────────
    has_tags = any(t in raw_text for t in ("<fcel>", "<lcel>", "<ecel>", "<ucel>"))

    if has_tags:
        grid = parse_tagged(raw_text)
    else:
        # Fallback: treat each line as a row, split on 2+ spaces or |
        grid = []
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            if "|" in line:
                cells = [c.strip() for c in line.split("|")]
            else:
                cells = re.split(r'\s{2,}', line)
            grid.append([c for c in cells if c is not None])

    if not grid:
        return {"headers": TEMPLATES[doc_type]["columns"], "rows": []}

    # ── Step 3: map to template structure ──────────────────────────────
    mapped = map_to_template(grid, doc_type, comma_as_thousands=comma_as_thousands)

    # ── Step 4: scaffold to ensure all template rows are present ───────
    final = scaffold_table(mapped["rows"], doc_type)

    return final


# ═══════════════════════════════════════════════════════════
#  TCR MERGE  (combine two OCR results into one 5-column table)
# ═══════════════════════════════════════════════════════════

# merge_tcr is kept as a thin alias for backward compatibility (unused internally)
def merge_tcr(table_page1: Dict, table_page2: Dict) -> Dict:
    """Alias for concat_tcr — kept for API/import compatibility."""
    return concat_tcr(table_page1, table_page2)


# ═══════════════════════════════════════════════════════════
#  PDF → IMAGES
# ═══════════════════════════════════════════════════════════

def pdf_to_images(pdf_bytes: bytes) -> List[Image.Image]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    mat = fitz.Matrix(PDF_DPI / 72, PDF_DPI / 72)
    imgs = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    doc.close()
    return imgs


def load_file(content: bytes, ext: str) -> List[Image.Image]:
    if ext == ".pdf":
        return pdf_to_images(content)
    return [Image.open(io.BytesIO(content)).convert("RGB")]


# ═══════════════════════════════════════════════════════════
#  API ENDPOINTS
# ═══════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    return {"status": "ok", "ocr_api": OCR_API_URL, "version": "4.0.0"}


@app.get("/api/ocr-api-status")
async def ocr_status():
    for path in ("/v1/models", "/health", "/"):
        try:
            async with httpx.AsyncClient() as c:
                r = await c.get(f"{OCR_API_URL}{path}", timeout=5)
                if r.status_code < 500:
                    return {"online": True}
        except Exception:
            pass
    return {"online": False}


# ── Legacy single-file endpoint ────────────────────────────────────────

@app.post("/api/extract")
async def extract(
    file: UploadFile = File(...),
    page_numbers: Optional[str] = Form(None),
    doc_type: str = Form("ACTIF"),
    use_pipeline: bool = Form(False),
):
    """
    Single-file extraction: ACTIF, PASSIF, or first-half of TCR.

    use_pipeline=false (default): direct whole-image OCR-VL (legacy behaviour).
    use_pipeline=true:  runs the full Layout→Crop→OCR-VL pipeline,
                        returns the same response shape for compatibility.
    """
    doc_type = doc_type.upper()
    if doc_type not in TEMPLATES:
        doc_type = "ACTIF"

    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}:
        raise HTTPException(400, f"Unsupported: {ext}")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(413, "File too large")

    try:
        all_images = load_file(content, ext)
    except Exception as e:
        raise HTTPException(400, f"Cannot open file: {e}")

    if page_numbers:
        try:
            pages = [int(p.strip()) - 1 for p in page_numbers.split(",") if p.strip()]
            pages = [p for p in pages if 0 <= p < len(all_images)]
        except ValueError:
            pages = list(range(len(all_images)))
    else:
        pages = list(range(len(all_images)))
    if not pages:
        raise HTTPException(400, "No valid pages")

    results = []
    async with httpx.AsyncClient() as client:
        for pi in pages:
            img   = all_images[pi]
            label = f"Page {pi+1}" if ext == ".pdf" else filename
            thumb = make_thumb(img)

            if use_pipeline:
                try:
                    pr = await run_pipeline(img, client, doc_type=doc_type)
                    table    = pr["merged_table"] or {"headers": TEMPLATES[doc_type]["columns"], "rows": []}
                    raw_text = "\n".join(r["raw_text"] for r in pr["regions"] if r["raw_text"])
                    results.append({
                        "page": pi+1, "label": label,
                        "table": table, "raw_text": raw_text,
                        "word_count": len(raw_text.split()),
                        "thumbnail": thumb,
                        "regions": pr["regions"],
                        "region_count": pr["region_count"],
                    })
                except Exception as e:
                    logger.error("Pipeline error p%s: %s", pi+1, e)
                    results.append({
                        "page": pi+1, "label": label, "error": str(e),
                        "raw_text": "", "table": {"headers": TEMPLATES[doc_type]["columns"], "rows": []},
                        "word_count": 0, "thumbnail": thumb,
                    })
            else:
                try:
                    raw_text = await call_ocr(img, client)
                except Exception as e:
                    logger.error("OCR error p%s: %s", pi+1, e)
                    results.append({
                        "page": pi+1, "label": label, "error": str(e),
                        "raw_text": "", "table": {"headers": TEMPLATES[doc_type]["columns"], "rows": []},
                        "word_count": 0, "thumbnail": thumb,
                    })
                    continue
                table = parse_ocr_to_table(raw_text, doc_type)
                results.append({
                    "page": pi+1, "label": label,
                    "table": table, "raw_text": raw_text,
                    "word_count": len(raw_text.split()),
                    "thumbnail": thumb,
                })
            gc.collect()

    return JSONResponse({
        "filename": filename,
        "total_pages": len(all_images),
        "processed_pages": len(pages),
        "doc_type": doc_type,
        "results": results,
    })


# ── Pipeline endpoint ──────────────────────────────────────────────────

@app.post("/api/pipeline")
async def pipeline_endpoint(
    file: UploadFile = File(...),
    doc_type: str = Form("ACTIF"),
    page_numbers: Optional[str] = Form(None),
):
    """
    Full two-stage document pipeline using only PaddleOCR-VL:

    Stage 1 — Local layout detection (OpenCV, runs on server CPU)
        Detects tables, text blocks, and headers using morphological analysis.
        No external API call. Returns bounding boxes with labels.

    Stage 2 — PaddleOCR-VL per region
        Each region is cropped and sent to OCR-VL with the right prompt:
          table  → "Table Recognition:"  → tagged <fcel>/… structured output
          text   → "Text Recognition:"   → plain text
          header → "Text Recognition:"   → plain text
        If all table regions come back empty, falls back to whole-image OCR.

    Response:
    {
      "filename": str,
      "total_pages": int,
      "processed_pages": int,
      "doc_type": str,
      "results": [{
        "page": int,
        "label": str,
        "region_count": int,
        "regions": [{
          "index": int,
          "label": "table"|"text"|"header",
          "score": float,
          "bbox": [x1, y1, x2, y2],
          "raw_text": str,
          "content_type": "table"|"text",
          "table": dict|null,
          "text": str|null,
          "thumbnail": str          // base64 JPEG of cropped region
        }],
        "merged_table": dict|null,  // best table for this page
        "full_text": str,           // all non-table text in reading order
        "thumbnail": str            // base64 JPEG of full page
      }]
    }
    """
    doc_type = doc_type.upper()
    if doc_type not in TEMPLATES:
        doc_type = "ACTIF"

    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(413, "File too large")

    try:
        all_images = load_file(content, ext)
    except Exception as e:
        raise HTTPException(400, f"Cannot open file: {e}")

    if page_numbers:
        try:
            pages = [int(p.strip()) - 1 for p in page_numbers.split(",") if p.strip()]
            pages = [p for p in pages if 0 <= p < len(all_images)]
        except ValueError:
            pages = list(range(len(all_images)))
    else:
        pages = list(range(len(all_images)))
    if not pages:
        raise HTTPException(400, "No valid pages selected")

    results = []
    async with httpx.AsyncClient() as client:
        for pi in pages:
            img   = all_images[pi]
            label = f"Page {pi+1}" if ext == ".pdf" else filename
            thumb = make_thumb(img)

            try:
                pr = await run_pipeline(img, client, doc_type=doc_type)
            except Exception as exc:
                logger.error("Pipeline error page %d: %s", pi+1, exc)
                pr = {
                    "doc_type": doc_type, "regions": [],
                    "merged_table": {"headers": TEMPLATES[doc_type]["columns"], "rows": []},
                    "full_text": "", "region_count": 0, "error": str(exc),
                }

            results.append({
                "page":         pi + 1,
                "label":        label,
                "thumbnail":    thumb,
                "region_count": pr["region_count"],
                "regions":      pr["regions"],
                "merged_table": pr["merged_table"],
                "full_text":    pr["full_text"],
            })
            gc.collect()

    return JSONResponse({
        "filename":        filename,
        "total_pages":     len(all_images),
        "processed_pages": len(pages),
        "doc_type":        doc_type,
        "results":         results,
    })


# ── TCR endpoints ──────────────────────────────────────────────────────

@app.post("/api/extract-tcr-pdf")
async def extract_tcr_pdf(
    file: UploadFile = File(...),
    page_n:   int = Form(1),
    page_n1:  int = Form(2),
    use_pipeline: bool = Form(False),
):
    """
    TCR single-PDF variant.

    Accepts ONE multi-page PDF (or image) where:
      page_n   → 1-based page index for the current-year   (N)  side  [default 1]
      page_n1  → 1-based page index for the prior-year   (N-1)  side  [default 2]

    Splits the PDF into the two selected pages, runs the same OCR pipeline
    as /api/extract-tcr, then merges into the identical 5-column TCR response.

    Returns same shape as /api/extract-tcr:
    {
        "doc_type":    "TCR",
        "table":       {headers, rows},
        "raw_text_n":  str,
        "raw_text_n1": str,
        "thumbnail_n":  str,
        "thumbnail_n1": str,
    }
    """
    fname   = file.filename or "upload"
    ext     = Path(fname).suffix.lower()
    if ext not in {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(413, "File too large")

    try:
        all_images = load_file(content, ext)
    except Exception as e:
        raise HTTPException(400, f"Cannot open file: {e}")

    total = len(all_images)
    # Convert 1-based page numbers to 0-based indices, clamp to valid range
    idx_n  = max(0, min(page_n  - 1, total - 1))
    idx_n1 = max(0, min(page_n1 - 1, total - 1))

    if total < 2 and idx_n == idx_n1:
        raise HTTPException(400,
            f"PDF has only {total} page(s). "
            "TCR requires 2 pages (N and N-1). "
            "Upload a multi-page PDF or use the two-file endpoint."
        )

    img_n  = all_images[idx_n]
    img_n1 = all_images[idx_n1]
    thumb_n  = make_thumb(img_n)
    thumb_n1 = make_thumb(img_n1)

    async def _ocr_page(img: Image.Image) -> tuple[Dict, str]:
        async with httpx.AsyncClient() as client:
            if use_pipeline:
                regions = detect_layout_cv(img)
                table_regs = [r for r in regions if r["label"] == "table"] or regions
                best = max(
                    table_regs,
                    key=lambda r: (r["bbox"][2] - r["bbox"][0]) * (r["bbox"][3] - r["bbox"][1]),
                )
                cropped = crop_bbox(img, best["bbox"])
                raw = await call_ocr_region(cropped, client, region_type="table")
            else:
                raw = await call_ocr(img, client)
        table = parse_ocr_to_table_tcr_page(raw)
        return table, raw

    try:
        table_n,  raw_n  = await _ocr_page(img_n)
        table_n1, raw_n1 = await _ocr_page(img_n1)
    except Exception as e:
        raise HTTPException(502, f"OCR error: {e}")

    merged = merge_tcr(table_n, table_n1)

    return JSONResponse({
        "doc_type":     "TCR",
        "table":        merged,
        "raw_text_n":   raw_n,
        "raw_text_n1":  raw_n1,
        "thumbnail_n":  thumb_n,
        "thumbnail_n1": thumb_n1,
        "source_pages": {"n": idx_n + 1, "n1": idx_n1 + 1},
        "total_pages":  total,
    })


@app.post("/api/extract-tcr")
async def extract_tcr(
    file_n:       UploadFile = File(...),
    file_n1:      UploadFile = File(...),
    use_pipeline: bool = Form(False),
):
    """
    TCR two-file merge.
    file_n  → page with N columns  (current year)
    file_n1 → page with N-1 columns (prior year)

    use_pipeline=false: legacy direct whole-image OCR.
    use_pipeline=true:  layout detection → crop largest table → OCR-VL.
    """
    async def _process(f: UploadFile) -> Tuple[Dict, str, str]:
        fname   = f.filename or "upload"
        ext     = Path(fname).suffix.lower()
        content = await f.read()
        imgs    = load_file(content, ext)
        img     = imgs[0]
        thumb   = make_thumb(img)

        async with httpx.AsyncClient() as client:
            if use_pipeline:
                regions = detect_layout_cv(img)
                # Pick the largest table region
                table_regs = [r for r in regions if r["label"] == "table"] or regions
                best = max(table_regs, key=lambda r: (r["bbox"][2]-r["bbox"][0])*(r["bbox"][3]-r["bbox"][1]))
                cropped = crop_bbox(img, best["bbox"])
                raw = await call_ocr_region(cropped, client, region_type="table")
            else:
                raw = await call_ocr(img, client)

        table = parse_ocr_to_table_tcr_page(raw)
        return table, raw, thumb

    try:
        table_n,  raw_n,  thumb_n  = await _process(file_n)
        table_n1, raw_n1, thumb_n1 = await _process(file_n1)
    except Exception as e:
        raise HTTPException(502, f"OCR error: {e}")

    merged = concat_tcr(table_n, table_n1)

    return JSONResponse({
        "doc_type":    "TCR",
        "table":       merged,
        "raw_text_n":  raw_n,
        "raw_text_n1": raw_n1,
        "thumbnail_n":  thumb_n,
        "thumbnail_n1": thumb_n1,
    })


@app.post("/api/pipeline-tcr")
async def pipeline_tcr(
    file_n:  UploadFile = File(...),
    file_n1: UploadFile = File(...),
):
    """
    TCR pipeline variant: layout detection → crop largest table → OCR-VL.
    Returns the same merged 5-column TCR structure as /api/extract-tcr,
    plus per-file region details.
    """
    async def _process_half(f: UploadFile) -> Tuple[Dict, str, str, List[Dict]]:
        fname   = f.filename or "upload"
        ext     = Path(fname).suffix.lower()
        content = await f.read()
        imgs    = load_file(content, ext)
        img     = imgs[0]
        thumb   = make_thumb(img)

        regions = detect_layout_cv(img)
        table_regs = [r for r in regions if r["label"] == "table"] or regions
        best = max(table_regs, key=lambda r: (r["bbox"][2]-r["bbox"][0])*(r["bbox"][3]-r["bbox"][1]))
        cropped = crop_bbox(img, best["bbox"])

        async with httpx.AsyncClient() as client:
            raw = await call_ocr_region(cropped, client, region_type="table")

        table = parse_ocr_to_table_tcr_page(raw)
        return table, raw, thumb, regions

    try:
        table_n,  raw_n,  thumb_n,  regions_n  = await _process_half(file_n)
        table_n1, raw_n1, thumb_n1, regions_n1 = await _process_half(file_n1)
    except Exception as e:
        raise HTTPException(502, f"Pipeline error: {e}")

    merged = concat_tcr(table_n, table_n1)

    return JSONResponse({
        "doc_type":    "TCR",
        "table":       merged,
        "raw_text_n":  raw_n,
        "raw_text_n1": raw_n1,
        "thumbnail_n":  thumb_n,
        "thumbnail_n1": thumb_n1,
        "regions_n":   regions_n,
        "regions_n1":  regions_n1,
    })


def parse_ocr_to_table_tcr_page(raw_text: str) -> Dict:
    """
    Parse ONE page of a TCR document as a full 5-column table.

    The TCR is a single continuous table (Rubriques | N_DEBIT | N_CREDIT | N-1_DEBIT | N-1_CREDIT)
    that may span 2 pages.  Each page already contains ALL columns — there is no
    "N page" vs "N-1 page" split in the document itself.

    Returns {"headers": TCR_COLUMNS, "rows": [[label, nd, nc, n1d, n1c], ...]}
    Only rows that actually carry data on this page are returned (no scaffold yet —
    scaffolding happens after both pages are concatenated).
    """
    raw_text = raw_text.strip()
    if not raw_text:
        return {"headers": TEMPLATES["TCR"]["columns"], "rows": []}

    comma_as_thousands = detect_comma_convention(raw_text)
    has_tags = any(t in raw_text for t in ("<fcel>", "<lcel>", "<ecel>", "<ucel>"))
    if has_tags:
        grid = parse_tagged(raw_text)
    else:
        grid = []
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            cells = re.split(r'\s{2,}', line) if "|" not in line else [c.strip() for c in line.split("|")]
            grid.append(cells)

    mapped = map_to_template(grid, "TCR", comma_as_thousands=comma_as_thousands)
    return mapped   # raw rows only — caller will concat then scaffold


def concat_tcr(table_page1: Dict, table_page2: Dict) -> Dict:
    """
    Combine two parsed TCR page dicts into one final scaffolded table.

    Strategy:
      • Collect all non-empty OCR rows from page 1 then page 2 (in document order).
      • Run scaffold_table once over the combined set so every template row is
        present and values are aligned via fuzzy matching.

    This replaces the old split-merge approach that treated page 1 as the "N half"
    and page 2 as the "N-1 half" — which was wrong because each page already has
    all four numeric columns (N_DEBIT, N_CREDIT, N-1_DEBIT, N-1_CREDIT).
    """
    rows1 = table_page1.get("rows", [])
    rows2 = table_page2.get("rows", [])

    # Combine: page1 rows first, then page2 rows (document reading order)
    combined_rows = rows1 + rows2

    # Scaffold over the merged set: fills every template row, deduplicates via
    # fuzzy matching so rows present on both pages don't appear twice.
    final = scaffold_table(combined_rows, "TCR")
    return final


@app.post("/api/export/csv")
async def export_csv(payload: dict):
    t = payload.get("table", {})
    df = pd.DataFrame(t.get("rows", []), columns=t.get("headers", []))
    return JSONResponse({"csv": df.to_csv(index=False)})


@app.post("/api/export/json")
async def export_json_ep(payload: dict):
    t = payload.get("table", {})
    h, rows = t.get("headers", []), t.get("rows", [])
    return JSONResponse({"data": [dict(zip(h, r)) for r in rows]})