#!/usr/bin/env python3
"""
English-to-Marathi PDF Translator — single-file pipeline for Colab / CLI.

Translates OCR-based English PDFs into Marathi using a local Ollama model,
preserving the original layout (images, tables, vector drawings, text positions).

Usage in Colab:
    !pip install PyMuPDF pdfplumber Pillow requests tqdm
    !apt-get install -y fonts-noto-cjk 2>/dev/null
    !ollama pull qwen2.5:7b-instruct

    from pdf_translate_colab import PDFTranslator
    PDFTranslator().run("input.pdf", "output.pdf")

CLI:
    python pdf_translate_colab.py input.pdf output.pdf [--model ...]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sqlite3
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import fitz
import pdfplumber
import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_SERVER = os.environ.get("OLLAMA_SERVER", "http://localhost:11434")
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "120"))
OLLAMA_TEMPERATURE = float(os.environ.get("OLLAMA_TEMPERATURE", "0.1"))
OLLAMA_MAX_TOKENS = int(os.environ.get("OLLAMA_MAX_TOKENS", "2048"))

CACHE_DB = os.environ.get("TRANSLATION_CACHE", "translation_cache.db")
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "3"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "3"))
FONT_SIZE_SCALE = float(os.environ.get("FONT_SIZE_SCALE", "0.88"))
MIN_FONT_SIZE = float(os.environ.get("MIN_FONT_SIZE", "4.0"))

FONT_URL = (
    "https://github.com/notofonts/noto-fonts/raw/main/hinted/ttf/"
    "NotoSansDevanagari/NotoSansDevanagari-Regular.ttf"
)
FONT_FALLBACK_URL = (
    "https://raw.githubusercontent.com/googlefonts/noto-fonts/main/hinted/ttf/"
    "NotoSansDevanagari/NotoSansDevanagari-Regular.ttf"
)

log = logging.getLogger("pdf_translator")


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class TextBlock:
    text: str
    bbox: tuple[float, float, float, float]
    font_size: float
    font_name: str
    alignment: int
    page_num: int
    block_id: int
    is_heading: bool = False
    is_bullet: bool = False
    is_numbered: bool = False

    @property
    def x0(self) -> float: return self.bbox[0]
    @property
    def y0(self) -> float: return self.bbox[1]
    @property
    def x1(self) -> float: return self.bbox[2]
    @property
    def y1(self) -> float: return self.bbox[3]


@dataclass
class ImageBlock:
    bbox: tuple[float, float, float, float]
    image_bytes: bytes
    page_num: int


@dataclass
class TableCell:
    text: str
    bbox: tuple[float, float, float, float]


@dataclass
class TableBlock:
    bbox: tuple[float, float, float, float]
    cells: list[list[TableCell]]
    page_num: int


@dataclass
class PageContent:
    page_num: int
    page_width: float
    page_height: float
    text_blocks: list[TextBlock] = field(default_factory=list)
    images: list[ImageBlock] = field(default_factory=list)
    tables: list[TableBlock] = field(default_factory=list)
    drawings: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Font helpers
# ---------------------------------------------------------------------------

def _download_file(url: str, dest: str) -> bool:
    try:
        log.info("Downloading %s …", url.split("/")[-1])
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        with open(dest, "wb") as f:
            f.write(data)
        log.info("Saved → %s", dest)
        return True
    except Exception as exc:
        log.warning("Download failed: %s", exc)
        return False


def ensure_font(font_path: str | None = None) -> str | None:
    if font_path and os.path.isfile(font_path):
        return font_path

    candidates = [
        str(Path.home() / ".fonts/NotoSansDevanagari-Regular.ttf"),
        str(Path.home() / ".local/share/fonts/NotoSansDevanagari-Regular.ttf"),
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagariUI-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf",
        "NotoSansDevanagari-Regular.ttf",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c

    dest = "NotoSansDevanagari-Regular.ttf"
    if _download_file(FONT_URL, dest):
        return dest
    if _download_file(FONT_FALLBACK_URL, dest):
        return dest
    log.warning("No Devanagari font found. Text will show as '?'.")
    return None


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _extract_text_blocks(page: fitz.Page, page_num: int) -> list[TextBlock]:
    out: list[TextBlock] = []
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        bnum = block.get("number", 0)
        balign = block.get("alignment", 0)
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(s.get("text", "") for s in spans)
            if not text.strip():
                continue
            bbox = line.get("bbox")
            if not bbox:
                continue
            sizes = [s.get("size", 12) for s in spans]
            avg_size = sum(sizes) / len(sizes)
            out.append(TextBlock(
                text=text,
                bbox=tuple(float(v) for v in bbox),
                font_size=avg_size,
                font_name=spans[0].get("font", "Unknown") if spans else "Unknown",
                alignment=balign,
                page_num=page_num,
                block_id=bnum,
                is_heading=avg_size > 14,
            ))
    return out


def _extract_images(page: fitz.Page, page_num: int) -> list[ImageBlock]:
    out: list[ImageBlock] = []
    seen: set[int] = set()
    for img in page.get_images(full=True):
        xref = img[0]
        if xref in seen:
            continue
        seen.add(xref)
        bbox = page.get_image_bbox(img)
        if bbox is None:
            continue
        try:
            data = page.parent.extract_image(xref)
        except Exception:
            continue
        out.append(ImageBlock(
            bbox=(float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1)),
            image_bytes=data["image"],
            page_num=page_num,
        ))
    return out


def _extract_tables(plumber_page, page_num: int) -> list[TableBlock]:
    out: list[TableBlock] = []
    try:
        tables = plumber_page.find_tables()
    except Exception:
        return out
    for tbl in tables:
        bbox = tbl.bbox
        cells: list[list[TableCell]] = []
        for ri, row in enumerate(tbl.data):
            row_cells: list[TableCell] = []
            for ci, ct in enumerate(row):
                idx = ri * len(row) + ci
                cb = (tbl.cells[idx] if tbl.cells and idx < len(tbl.cells) else bbox)
                row_cells.append(TableCell(
                    text=str(ct) if ct is not None else "",
                    bbox=tuple(float(v) for v in cb),
                ))
            cells.append(row_cells)
        out.append(TableBlock(
            bbox=tuple(float(v) for v in bbox),
            cells=cells,
            page_num=page_num,
        ))
    return out


def _extract_drawings(page: fitz.Page) -> list[dict]:
    try:
        return page.get_drawings()
    except Exception:
        return []


def extract_page(pdf_path: str, page_num: int) -> PageContent:
    pdf = fitz.open(pdf_path)
    plumb = pdfplumber.open(pdf_path)
    try:
        page = pdf[page_num]
        ppage = plumb.pages[page_num]
        rect = page.mediabox
        pw = float(rect.width) if rect else 612
        ph = float(rect.height) if rect else 792
        return PageContent(
            page_num=page_num,
            page_width=pw,
            page_height=ph,
            text_blocks=_extract_text_blocks(page, page_num),
            images=_extract_images(page, page_num),
            tables=_extract_tables(ppage, page_num),
            drawings=_extract_drawings(page),
        )
    finally:
        pdf.close()
        plumb.close()


# ---------------------------------------------------------------------------
# Translation (Ollama + SQLite cache)
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = """Translate the following English text into natural, fluent Marathi.

Rules:
- Never summarize or omit any information.
- Preserve headings, numbering, bullet lists, equations, units.
- Preserve proper nouns unless they have a well-known Marathi equivalent.
- Keep placeholders like {{var}} unchanged.
- Output ONLY the Marathi translation — no explanations, no English.

English text:
{text}"""


class TranslationCache:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                hash TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                translation TEXT NOT NULL,
                created_at REAL NOT NULL
            )
        """)
        self.conn.commit()
        self.hits = self.misses = 0

    def get(self, text: str) -> str | None:
        h = hashlib.md5(text.encode()).hexdigest()
        cur = self.conn.execute(
            "SELECT translation FROM cache WHERE hash=? AND source=?", (h, text)
        )
        row = cur.fetchone()
        if row:
            self.hits += 1
            return row[0]
        self.misses += 1
        return None

    def put(self, text: str, translation: str):
        h = hashlib.md5(text.encode()).hexdigest()
        self.conn.execute(
            "INSERT OR REPLACE INTO cache VALUES (?,?,?,?)",
            (h, text, translation, time.time()),
        )
        self.conn.commit()

    def stats(self) -> str:
        tot = self.hits + self.misses
        pct = (self.hits / tot * 100) if tot else 0
        return f"Cache: {self.hits} hits / {self.misses} misses ({pct:.1f}%)"

    def close(self):
        self.conn.close()


def _ollama_translate(text: str, model: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a professional English→Marathi translator."},
            {"role": "user", "content": PROMPT_TEMPLATE.format(text=text)},
        ],
        "stream": False,
        "options": {
            "temperature": OLLAMA_TEMPERATURE,
            "num_predict": OLLAMA_MAX_TOKENS,
        },
    }
    resp = requests.post(
        f"{OLLAMA_SERVER}/api/chat",
        json=payload,
        timeout=OLLAMA_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "").strip()


def translate_block(text: str, model: str, cache: TranslationCache) -> str:
    if not text.strip():
        return text
    cached = cache.get(text)
    if cached is not None:
        return cached

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            translation = _ollama_translate(text, model)
            cache.put(text, translation)
            return translation
        except Exception as e:
            last_err = e
            log.debug("Attempt %d/%d failed: %s", attempt + 1, MAX_RETRIES, e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(1.5 ** attempt)
    log.error("Translation failed after %d retries, keeping original: %s",
              MAX_RETRIES, text[:80])
    return text


def build_tasks(pages: list[PageContent]) -> list[tuple[int, int, str]]:
    tasks: list[tuple[int, int, str]] = []
    for pc in pages:
        for blk in pc.text_blocks:
            if blk.text.strip():
                tasks.append((pc.page_num, blk.block_id, blk.text))
    return tasks


def run_translations(
    tasks: list[tuple[int, int, str]],
    model: str,
    cache: TranslationCache,
    workers: int,
) -> dict[int, dict[int, str]]:
    results: dict[int, dict[int, str]] = {}
    if not tasks:
        return results
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut_map = {pool.submit(translate_block, txt, model, cache): (pn, bid)
                   for pn, bid, txt in tasks}
        with tqdm(total=len(fut_map), desc="Translating", unit="block") as pbar:
            for fut in as_completed(fut_map):
                pn, bid = fut_map[fut]
                try:
                    translated = fut.result()
                except Exception:
                    translated = next((t for p, b, t in tasks if p == pn and b == bid), "")
                results.setdefault(pn, {})[bid] = translated
                pbar.update(1)
    log.info(cache.stats())
    return results


# ---------------------------------------------------------------------------
# Rendering  (TextWriter + embedded Devanagari font)
# ---------------------------------------------------------------------------

FONTNAME = "Mfont"


def _has_shaper() -> bool:
    try:
        import uharfbuzz  # noqa: F401
        return True
    except ImportError:
        return False


def _render_page(
    page: fitz.Page,
    pc: PageContent,
    translations: dict[int, str],
    font: fitz.Font | None,
    font_path: str | None,
    fscale: float,
):
    pw, ph = pc.page_width, pc.page_height

    # ---- drawings ---------------------------------------------------------
    for d in pc.drawings:
        try:
            color = d.get("color", (0, 0, 0))
            width = d.get("width", 1)
            fill = d.get("fill")
            for item in d.get("items", []):
                if not item:
                    continue
                op = item[0]
                args = item[1:]
                if op == "re":
                    page.draw_rect(fitz.Rect(args[0]), color=color, width=width, fill=fill)
                elif op == "l":
                    page.draw_line(args[0], args[1], color=color, width=width)
        except Exception:
            pass

    # ---- images -----------------------------------------------------------
    for img in pc.images:
        try:
            page.insert_image(img.bbox, stream=img.image_bytes, keepaspectratio=True)
        except Exception:
            pass

    # ---- text blocks (via TextWriter) ------------------------------------
    if font is None:
        # No Devanagari font — fallback to helv (will produce '?' for Devanagari)
        for blk in pc.text_blocks:
            mr = translations.get(blk.block_id, blk.text)
            if not mr.strip():
                continue
            sz = max(blk.font_size * fscale, MIN_FONT_SIZE)
            try:
                page.insert_textbox(blk.bbox, mr, fontname="helv",
                                    fontsize=sz, color=(0, 0, 0))
            except Exception:
                pass
    else:
        try:
            page.insert_font(fontname=FONTNAME, fontfile=font_path)
        except Exception as exc:
            log.warning("Font embed failed: %s", exc)

        tw = fitz.TextWriter(fitz.Rect(0, 0, pw, ph))
        align_map = {0: fitz.TEXT_ALIGN_LEFT, 1: fitz.TEXT_ALIGN_CENTER,
                     2: fitz.TEXT_ALIGN_RIGHT}

        for blk in pc.text_blocks:
            mr = translations.get(blk.block_id, blk.text)
            if not mr.strip():
                continue
            sz = max(blk.font_size * fscale, MIN_FONT_SIZE)
            align = align_map.get(blk.alignment, fitz.TEXT_ALIGN_LEFT)
            try:
                overflow = tw.fill_textbox(blk.bbox, mr, font=font,
                                           fontsize=sz, align=align, warn=False)
                while overflow and sz >= MIN_FONT_SIZE:
                    sz *= 0.92
                    overflow = tw.fill_textbox(blk.bbox, mr, font=font,
                                               fontsize=sz, align=align, warn=False)
            except Exception as exc:
                log.debug("fill_textbox failed: %s", exc)

        try:
            tw.write_text(page, overlay=True)
        except Exception as exc:
            log.warning("write_text failed: %s", exc)

    # ---- tables (borders + cell text) ------------------------------------
    if font is not None:
        for tbl in pc.tables:
            tw2 = fitz.TextWriter(fitz.Rect(0, 0, pw, ph))
            for row in tbl.cells:
                for cell in row:
                    try:
                        page.draw_rect(fitz.Rect(cell.bbox), color=(0, 0, 0), width=0.5)
                        if cell.text.strip():
                            csz = max(8 * fscale, MIN_FONT_SIZE)
                            tw2.fill_textbox(cell.bbox, cell.text, font=font,
                                             fontsize=csz, warn=True)
                    except Exception:
                        pass
            tw2.write_text(page, overlay=True)


def render_pdf(
    output_path: str,
    pages: list[PageContent],
    translations: dict[int, dict[int, str]],
    font_path: str | None,
    fscale: float,
):
    doc = fitz.Document()
    font: fitz.Font | None = None
    if font_path and os.path.isfile(font_path):
        try:
            font = fitz.Font(fontfile=font_path)
        except Exception as exc:
            log.warning("Font load failed: %s", exc)

    if font is None:
        log.warning("No Devanagari font — Marathi text will show as '?'.")

    for pc in pages:
        page = doc.new_page(width=pc.page_width, height=pc.page_height)
        trans = translations.get(pc.page_num, {})
        _render_page(page, pc, trans, font, font_path, fscale)

    doc.save(output_path, deflate=True, garbage=4)
    doc.close()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

class PDFTranslator:
    """End-to-end English→Marathi PDF translator using a local Ollama model."""

    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        workers: int = NUM_WORKERS,
        cache_path: str = CACHE_DB,
        font_path: str | None = None,
        font_size_scale: float = FONT_SIZE_SCALE,
        log_level: str = "INFO",
    ):
        self.model = model
        self.workers = workers
        self.cache_path = cache_path
        self.font_path = ensure_font(font_path)
        self.font_size_scale = font_size_scale

        logging.basicConfig(
            format="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%H:%M:%S",
            level=getattr(logging, log_level.upper(), logging.INFO),
        )

    def run(self, input_pdf: str, output_pdf: str, **kw) -> None:
        """Run the full pipeline: extract → translate → render."""
        log.info("=" * 54)
        log.info("PDF Translator")
        log.info("%s → Marathi  |  Model: %s  |  Workers: %d",
                 input_pdf, self.model, self.workers)
        if self.font_path:
            log.info("Font: %s  |  Scale: %.2f", self.font_path, self.font_size_scale)
        log.info("=" * 54)

        start = max(0, kw.get("start_page", 0))
        end = kw.get("end_page")

        pdf_check = fitz.open(input_pdf)
        total = len(pdf_check)
        pdf_check.close()
        if end is None or end > total:
            end = total
        page_nums = list(range(start, end))
        log.info("Pages: %d – %d / %d", start + 1 if page_nums else 0, end, total)

        # 1. Extract
        log.info("Extracting pages …")
        pages: list[PageContent] = []
        for pn in tqdm(page_nums, desc="Extracting", unit="page"):
            pages.append(extract_page(input_pdf, pn))

        # 2. Translate
        cache = TranslationCache(self.cache_path)
        tasks = build_tasks(pages)
        log.info("Translation tasks: %d", len(tasks))
        translations = run_translations(tasks, self.model, cache, self.workers)
        cache.close()

        # 3. Render
        log.info("Rendering PDF …")
        render_pdf(output_pdf, pages, translations, self.font_path, self.font_size_scale)
        log.info("Done → %s", output_pdf)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Translate OCR PDF from English to Marathi (Ollama)."
    )
    p.add_argument("input", help="Input PDF path")
    p.add_argument("output", help="Output PDF path")
    p.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct"))
    p.add_argument("--workers", type=int, default=NUM_WORKERS)
    p.add_argument("--cache", default=CACHE_DB)
    p.add_argument("--font", default=None, help="Path to Devanagari TTF font")
    p.add_argument("--font-size-scale", type=float, default=FONT_SIZE_SCALE)
    p.add_argument("--start-page", type=int, default=None)
    p.add_argument("--end-page", type=int, default=None)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    t = PDFTranslator(
        model=args.model,
        workers=args.workers,
        cache_path=args.cache,
        font_path=args.font,
        font_size_scale=args.font_size_scale,
        log_level=args.log_level,
    )
    t.run(
        args.input, args.output,
        start_page=(args.start_page - 1) if args.start_page else 0,
        end_page=args.end_page,
    )


if __name__ == "__main__":
    main()
