#!/usr/bin/env python3
"""
=============================================================================
  English → Marathi PDF Translator  —  Single-file Colab / CLI pipeline
=============================================================================

  Translates OCR-based English PDFs into Marathi using a local Ollama model
  while preserving the original layout — images, tables, vector drawings,
  headers, footers, and page numbers remain in place.

Usage in Colab — copy-paste each cell:

  ═══ Cell 1 — Setup + create this file ═══════════════════════════════════
  %%writefile pdf_translate_colab_complete.py
  # Paste the entire content of this file here, then run the cell.
  # This creates the .py file in Colab's runtime.

  ═══ Cell 2 — Install + Upload ══════════════════════════════════════════
  !pip install -q PyMuPDF pdfplumber Pillow requests tqdm
  !apt-get install -y -qq fonts-noto-cjk 2>/dev/null
  !curl -fsSL https://ollama.com/install.sh | sh
  !ollama pull qwen2.5:7b-instruct

  from google.colab import files
  uploaded = files.upload()
  INPUT = list(uploaded.keys())[0]

  ═══ Cell 3 — Translate ═════════════════════════════════════════════════
  from pdf_translate_colab_complete import PDFTranslator
  t = PDFTranslator()
  t.run(INPUT, "output.pdf")

  ═══ Cell 4 — Download ══════════════════════════════════════════════════
  from google.colab import files
  files.download("output.pdf")

CLI usage:
  python pdf_translate_colab_complete.py input.pdf output.pdf [options]
=============================================================================
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import sqlite3
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import fitz
import pdfplumber
import requests
from tqdm import tqdm

# ============================================================================
#  CONFIGURATION
# ============================================================================

OLLAMA_SERVER = os.environ.get("OLLAMA_SERVER", "http://localhost:11434")
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "180"))
OLLAMA_TEMPERATURE = float(os.environ.get("OLLAMA_TEMPERATURE", "0.1"))
OLLAMA_MAX_TOKENS = int(os.environ.get("OLLAMA_MAX_TOKENS", "2048"))

CACHE_DB = os.environ.get("TRANSLATION_CACHE", "translation_cache.db")
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "3"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "3"))
FONT_SIZE_SCALE = float(os.environ.get("FONT_SIZE_SCALE", "0.85"))
MIN_FONT_SIZE = float(os.environ.get("MIN_FONT_SIZE", "4.0"))
LINE_SPACING = float(os.environ.get("LINE_SPACING", "1.15"))

FONT_DEV = "NotoSansDevanagari-Regular.ttf"
FONT_URL = (
    "https://github.com/notofonts/noto-fonts/raw/main/hinted/ttf/"
    "NotoSansDevanagari/NotoSansDevanagari-Regular.ttf"
)
FONT_FALLBACK_URL = (
    "https://raw.githubusercontent.com/googlefonts/noto-fonts/main/hinted/ttf/"
    "NotoSansDevanagari/NotoSansDevanagari-Regular.ttf"
)

log = logging.getLogger("pdf_translator")

# ============================================================================
#  DATA CONTAINERS
# ============================================================================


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


# ============================================================================
#  COLAB SETUP
# ============================================================================


def colab_setup(model: str = "qwen2.5:7b-instruct") -> None:
    """Install everything needed: packages, font, Ollama, model."""
    from IPython.display import clear_output
    clear_output(wait=True)
    print("=" * 60)
    print("  PDF Translator — Environment Setup")
    print("=" * 60)

    print("\n[1/4] Python packages …")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "PyMuPDF", "pdfplumber", "Pillow", "requests", "tqdm"])

    print("[2/4] Devanagari font …")
    subprocess.run(["apt-get", "install", "-y", "-qq", "fonts-noto-cjk"],
                   capture_output=True)
    if not os.path.isfile(FONT_DEV):
        for url in (FONT_URL, FONT_FALLBACK_URL):
            try:
                urllib.request.urlretrieve(url, FONT_DEV)
                print(f"       Downloaded {FONT_DEV}")
                break
            except Exception:
                continue

    print("[3/4] Ollama …")
    try:
        requests.get(f"{OLLAMA_SERVER}/api/tags", timeout=3)
        print("       Already running")
    except Exception:
        subprocess.run(["curl", "-fsSL", "https://ollama.com/install.sh",
                        "-o", "/tmp/ollama_install.sh"])
        subprocess.run(["sh", "/tmp/ollama_install.sh"], capture_output=True)
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        time.sleep(3)
        print("       Installed & started")

    print(f"[4/4] Model {model} …")
    subprocess.run(["ollama", "pull", model])
    print("       Ready")

    print("\n" + "=" * 60)
    print("  Setup complete! Upload a PDF and run the translator.")
    print("=" * 60)


def colab_upload() -> str:
    """Upload a file via Colab widget; return the local path."""
    from google.colab import files
    return list(files.upload().keys())[0]


def colab_download(path: str) -> None:
    """Trigger a Colab download of *path*."""
    from google.colab import files
    files.download(path)


# ============================================================================
#  FONT RESOLUTION
# ============================================================================


def resolve_font(custom_path: Optional[str] = None) -> Optional[str]:
    if custom_path and os.path.isfile(custom_path):
        return custom_path
    for c in [
        FONT_DEV,
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        str(Path.home() / ".fonts/NotoSansDevanagari-Regular.ttf"),
    ]:
        if os.path.isfile(c):
            return c
    for url in (FONT_URL, FONT_FALLBACK_URL):
        try:
            urllib.request.urlretrieve(url, FONT_DEV)
            return FONT_DEV
        except Exception:
            continue
    return None


# ============================================================================
#  SCRIPT DETECTION
# ============================================================================


def _is_devanagari(ch: str) -> bool:
    cp = ord(ch)
    return (0x0900 <= cp <= 0x097F) or (0xA8E0 <= cp <= 0xA8FF) or (0x1CD0 <= cp <= 0x1CFF)


def script_segments(text: str) -> list[tuple[str, str]]:
    """Split *text* into ('devanagari', …) and ('latin', …) segments."""
    segs: list[tuple[str, str]] = []
    cur = ""
    mode: Optional[str] = None

    for ch in text:
        m = "devanagari" if _is_devanagari(ch) else "latin"
        if mode is None:
            mode = m
            cur = ch
        elif m == mode:
            cur += ch
        else:
            segs.append((mode, cur))
            cur = ch
            mode = m

    if cur:
        segs.append((mode, cur))
    return segs


# ============================================================================
#  PDF EXTRACTION
# ============================================================================


def _extract_text(page: fitz.Page, pn: int) -> list[TextBlock]:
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
            avg = sum(sizes) / len(sizes)
            out.append(TextBlock(
                text=text,
                bbox=tuple(float(v) for v in bbox),
                font_size=avg,
                font_name=spans[0].get("font", "?") if spans else "?",
                alignment=balign,
                page_num=pn,
                block_id=bnum,
                is_heading=avg > 14,
            ))
    return out


def _extract_images(page: fitz.Page, pn: int) -> list[ImageBlock]:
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
            page_num=pn,
        ))
    return out


def _extract_tables(ppage, pn: int) -> list[TableBlock]:
    out: list[TableBlock] = []
    try:
        tables = ppage.find_tables()
    except Exception:
        return out
    for tbl in tables:
        bbox = tbl.bbox
        data = tbl.extract()
        cells_flat = list(tbl.cells) if tbl.cells else []
        cells: list[list[TableCell]] = []
        ncols = max(len(r) for r in data) if data else 0
        for ri, row in enumerate(data):
            row_cells: list[TableCell] = []
            for ci, ct in enumerate(row):
                idx = ri * ncols + ci
                cb = cells_flat[idx] if idx < len(cells_flat) else bbox
                row_cells.append(TableCell(
                    text=str(ct) if ct is not None else "",
                    bbox=tuple(float(v) for v in cb),
                ))
            cells.append(row_cells)
        out.append(TableBlock(
            bbox=tuple(float(v) for v in bbox),
            cells=cells,
            page_num=pn,
        ))
    return out


def _extract_drawings(page: fitz.Page) -> list[dict]:
    try:
        return page.get_drawings()
    except Exception:
        return []


def extract_page(pdf_path: str, pn: int) -> PageContent:
    pdf = fitz.open(pdf_path)
    plumb = pdfplumber.open(pdf_path)
    try:
        page = pdf[pn]
        pp = plumb.pages[pn]
        rect = page.mediabox
        return PageContent(
            page_num=pn,
            page_width=float(rect.width) if rect else 612,
            page_height=float(rect.height) if rect else 792,
            text_blocks=_extract_text(page, pn),
            images=_extract_images(page, pn),
            tables=_extract_tables(pp, pn),
            drawings=_extract_drawings(page),
        )
    finally:
        pdf.close()
        plumb.close()


# ============================================================================
#  TRANSLATION  (Ollama + SQLite cache)
# ============================================================================

PROMPT_TMPL = """\
Translate the following English text into natural, fluent Marathi.

Rules:
- Never summarize or omit anything.
- Preserve headings, numbering, bullet lists, equations, units.
- Preserve proper nouns unless they have a well-known Marathi equivalent.
- Keep placeholders like {{var}} unchanged.
- Output ONLY Marathi — no explanations, no English.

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

    def get(self, text: str) -> Optional[str]:
        h = hashlib.md5(text.encode()).hexdigest()
        cur = self.conn.execute(
            "SELECT translation FROM cache WHERE hash=? AND source=?", (h, text))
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
            (h, text, translation, time.time()))
        self.conn.commit()

    def stats(self) -> str:
        t = self.hits + self.misses
        p = (self.hits / t * 100) if t else 0
        return f"Cache: {self.hits} hits / {self.misses} misses ({p:.1f}%)"

    def close(self):
        self.conn.close()


def _ollama(text: str, model: str) -> str:
    resp = requests.post(
        f"{OLLAMA_SERVER}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system",
                 "content": "You are a professional English→Marathi translator."},
                {"role": "user", "content": PROMPT_TMPL.format(text=text)},
            ],
            "stream": False,
            "options": {
                "temperature": OLLAMA_TEMPERATURE,
                "num_predict": OLLAMA_MAX_TOKENS,
            },
        },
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
    for attempt in range(MAX_RETRIES):
        try:
            t = _ollama(text, model)
            cache.put(text, t)
            return t
        except Exception as e:
            log.debug("Attempt %d/%d failed: %s", attempt + 1, MAX_RETRIES, e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(1.5 ** attempt)
    log.error("Translation failed for: %s", text[:80])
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
        fmap = {pool.submit(translate_block, txt, model, cache): (pn, bid)
                for pn, bid, txt in tasks}
        with tqdm(total=len(fmap), desc="Translating", unit="block") as pbar:
            for fut in as_completed(fmap):
                pn, bid = fmap[fut]
                try:
                    r = fut.result()
                except Exception:
                    r = next((t for p, b, t in tasks if p == pn and b == bid), "")
                results.setdefault(pn, {})[bid] = r
                pbar.update(1)
    log.info(cache.stats())
    return results


# ============================================================================
#  RENDERING  (script-aware two-font TextWriter)
# ============================================================================

FONTNAME_DEV = "MDev"
FONTNAME_LATIN = "MLat"


def _append_segmented(
    tw: fitz.TextWriter,
    text: str,
    dev_font: fitz.Font,
    lat_font: fitz.Font,
    start_pos: tuple[float, float],
    font_size: float,
) -> tuple[float, float]:
    """Append text to *tw*, auto-selecting Devanagari / Latin font per segment.
    Returns the final cursor position (x, y)."""
    pos = fitz.Point(start_pos)
    for mode, seg in script_segments(text):
        f = dev_font if mode == "devanagari" else lat_font
        tw.append(pos, seg, font=f, fontsize=font_size)
        pos = tw.last_point
    return (pos.x, pos.y)


def render_page(
    doc: fitz.Document,
    pc: PageContent,
    translations: dict[int, str],
    dev_font_path: Optional[str],
    fscale: float,
):
    pw, ph = pc.page_width, pc.page_height
    page = doc.new_page(width=pw, height=ph)

    dev_font: Optional[fitz.Font] = None
    lat_font = fitz.Font("helv")

    if dev_font_path and os.path.isfile(dev_font_path):
        try:
            dev_font = fitz.Font(fontfile=dev_font_path)
            page.insert_font(fontname=FONTNAME_DEV, fontfile=dev_font_path)
        except Exception as e:
            log.warning("Font embed failed: %s", e)

    # ---- vector drawings ------------------------------------------------
    for d in pc.drawings:
        try:
            color = d.get("color", (0, 0, 0))
            width = d.get("width", 1)
            fill = d.get("fill")
            for item in d.get("items", []):
                if not item:
                    continue
                op, args = item[0], item[1:]
                if op == "re":
                    page.draw_rect(fitz.Rect(args[0]), color=color,
                                   width=width, fill=fill)
                elif op == "l":
                    page.draw_line(args[0], args[1], color=color, width=width)
        except Exception:
            pass

    # ---- images ---------------------------------------------------------
    for img in pc.images:
        try:
            page.insert_image(img.bbox, stream=img.image_bytes,
                              keepaspectratio=True)
        except Exception:
            pass

    # ---- text blocks ----------------------------------------------------
    if dev_font is None:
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
        for blk in pc.text_blocks:
            mr = translations.get(blk.block_id, blk.text)
            if not mr.strip():
                continue
            sz = max(blk.font_size * fscale, MIN_FONT_SIZE)
            bbox = fitz.Rect(blk.bbox)
            bw = bbox.width
            bh = bbox.height
            if bw <= 0 or bh <= 0:
                continue

            segs = script_segments(mr)

            # Fill the textbox in segments — each segment with its own font.
            # We process word-by-word within the bbox, wrapping manually.
            tw = fitz.TextWriter(fitz.Rect(0, 0, pw, ph))
            cursor_x = blk.x0
            cursor_y = blk.y1  # bottom of bbox

            line_h = sz * LINE_SPACING
            line_start_x = blk.x0

            for mode, seg in segs:
                f = dev_font if mode == "devanagari" else lat_font
                seg_width = _segment_width(f, seg, sz)

                if cursor_x + seg_width > blk.x1 and cursor_x > line_start_x:
                    # Wrap to next line
                    cursor_x = line_start_x
                    cursor_y -= line_h

                    if cursor_y < blk.y0:
                        break

                tw.append((cursor_x, cursor_y), seg, font=f, fontsize=sz)
                cursor_x = tw.last_point.x

            try:
                tw.write_text(page, overlay=True)
            except Exception:
                pass

    # ---- tables ---------------------------------------------------------
    if dev_font is not None:
        tw = fitz.TextWriter(fitz.Rect(0, 0, pw, ph))
        for tbl in pc.tables:
            for row in tbl.cells:
                for cell in row:
                    try:
                        page.draw_rect(fitz.Rect(cell.bbox), color=(0, 0, 0),
                                       width=0.5)
                        if cell.text.strip():
                            csz = max(8 * fscale, MIN_FONT_SIZE)
                            segs = script_segments(cell.text)
                            cx = cell.bbox[0] + 2
                            cy = cell.bbox[3] - 2
                            for mode, seg in segs:
                                f = dev_font if mode == "devanagari" else lat_font
                                tw.append((cx, cy), seg, font=f, fontsize=csz)
                                cx = tw.last_point.x
                    except Exception:
                        pass
        tw.write_text(page, overlay=True)


def _segment_width(font: fitz.Font, text: str, size: float) -> float:
    try:
        return font.text_length(text, fontsize=size)
    except Exception:
        return len(text) * size * 0.5


# ============================================================================
#  MAIN PIPELINE
# ============================================================================


class PDFTranslator:
    """End-to-end English→Marathi PDF translator using a local Ollama model."""

    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        workers: int = NUM_WORKERS,
        cache_path: str = CACHE_DB,
        font_path: Optional[str] = None,
        font_size_scale: float = FONT_SIZE_SCALE,
        log_level: str = "INFO",
    ):
        self.model = model
        self.workers = workers
        self.cache_path = cache_path
        self.font_path = resolve_font(font_path)
        self.font_size_scale = font_size_scale

        logging.basicConfig(
            format="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%H:%M:%S",
            level=getattr(logging, log_level.upper(), logging.INFO),
        )

    def run(self, input_pdf: str, output_pdf: str, **kw) -> None:
        """Run the full pipeline: extract, translate, render."""
        log.info("=" * 54)
        log.info("PDF Translator  |  EN → MR")
        log.info("Model: %s  |  Workers: %d", self.model, self.workers)
        if self.font_path:
            log.info("Font: %s  |  Scale: %.2f",
                     self.font_path, self.font_size_scale)
        log.info("=" * 54)

        start = max(0, kw.get("start_page", 0))
        end = kw.get("end_page")

        pdf_check = fitz.open(input_pdf)
        total = len(pdf_check)
        pdf_check.close()
        if end is None or end > total:
            end = total
        page_nums = list(range(start, end))
        log.info("Pages: %d–%d / %d",
                 start + 1 if page_nums else 0, end, total)

        # 1. Extract
        log.info("Extracting …")
        pages: list[PageContent] = []
        for pn in tqdm(page_nums, desc="Extracting", unit="page"):
            pages.append(extract_page(input_pdf, pn))

        # 2. Translate
        cache = TranslationCache(self.cache_path)
        tasks = build_tasks(pages)
        log.info("Tasks: %d  |  Workers: %d", len(tasks), self.workers)
        translations = run_translations(tasks, self.model, cache, self.workers)
        cache.close()

        # 3. Render
        log.info("Rendering …")
        doc = fitz.Document()
        for pc in tqdm(pages, desc="Rendering", unit="page"):
            trans = translations.get(pc.page_num, {})
            render_page(doc, pc, trans, self.font_path, self.font_size_scale)
        doc.save(output_pdf, deflate=True, garbage=4)
        doc.close()

        log.info("Done → %s", output_pdf)


# ============================================================================
#  CLI
# ============================================================================


def main():
    p = argparse.ArgumentParser(
        description="Translate OCR PDF from English to Marathi (Ollama).")
    p.add_argument("input", help="Input PDF path")
    p.add_argument("output", help="Output PDF path")
    p.add_argument("--model",
                   default=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct"))
    p.add_argument("--workers", type=int, default=NUM_WORKERS)
    p.add_argument("--cache", default=CACHE_DB)
    p.add_argument("--font", default=None,
                   help="Path to Devanagari TTF font")
    p.add_argument("--font-size-scale", type=float, default=FONT_SIZE_SCALE)
    p.add_argument("--start-page", type=int, default=None)
    p.add_argument("--end-page", type=int, default=None)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    PDFTranslator(
        model=args.model,
        workers=args.workers,
        cache_path=args.cache,
        font_path=args.font,
        font_size_scale=args.font_size_scale,
        log_level=args.log_level,
    ).run(
        args.input, args.output,
        start_page=(args.start_page - 1) if args.start_page else 0,
        end_page=args.end_page,
    )


if __name__ == "__main__":
    main()
