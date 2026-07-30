#!/usr/bin/env python3
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import fitz
import pdfplumber
from tqdm import tqdm

from pdf_translator import config
from pdf_translator.extractor import extract_page_content
from pdf_translator.renderer import create_output_pdf, find_font_path as resolve_font
from pdf_translator.translator import TranslationCache, translate_text_block
from pdf_translator.utils import setup_logging


def resolve_font_path() -> str | None:
    fp = os.environ.get("MARATHI_FONT") or config.FONT_PATH
    if fp and os.path.isfile(fp):
        return fp
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "NotoSansDevanagari-Regular.ttf",
        os.path.expanduser("~/.fonts/NotoSansDevanagari-Regular.ttf"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Translate OCR PDFs from English to Marathi using local Ollama models."
    )
    p.add_argument("input", help="Input PDF file path")
    p.add_argument("output", help="Output PDF file path")
    p.add_argument("--model", default=config.MODEL)
    p.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--cache", default=config.CACHE_DB)
    p.add_argument("--font", default=None)
    p.add_argument("--font-size-scale", type=float, default=config.FONT_SIZE_SCALE)
    p.add_argument("--start-page", type=int, default=None)
    p.add_argument("--end-page", type=int, default=None)
    p.add_argument("--log-level", default=config.LOG_LEVEL)
    return p


def extract_pages(pdf_path: str, start: int, end: int, logger):
    pdf = fitz.open(pdf_path)
    plumb = pdfplumber.open(pdf_path)
    pages = []
    for pn in range(start, end):
        logger.info("Extracting page %d", pn + 1)
        pages.append(extract_page_content(pdf, plumb, pn))
    pdf.close()
    plumb.close()
    return pages


def build_tasks(pages):
    tasks = []
    for pc in pages:
        for blk in pc.text_blocks:
            if blk.text.strip():
                tasks.append((pc.page_num, blk.block_id, blk.text))
    return tasks


def translate_all(tasks, model, cache, workers, logger):
    results = {}
    if not tasks:
        return results
    logger.info("Translating %d blocks …", len(tasks))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fmap = {pool.submit(translate_text_block, txt, model, cache, logger): (pn, bid)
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
    logger.info(cache.stats())
    return results


def main():
    args = build_arg_parser().parse_args()
    logger = setup_logging(args.log_level)

    if not os.path.exists(args.input):
        logger.error("Input not found: %s", args.input)
        sys.exit(1)

    doc = fitz.open(args.input)
    total = len(doc)
    doc.close()

    start = (args.start_page - 1) if args.start_page else 0
    end = args.end_page if args.end_page else total
    start, end = max(0, start), min(end, total)
    if start >= end:
        logger.error("Invalid page range")
        sys.exit(1)

    logger.info("PDF: %s  |  Pages: %d-%d/%d", args.input, start + 1, end, total)
    logger.info("Model: %s  |  Workers: %d", args.model, args.workers)

    cache = TranslationCache(args.cache)
    pages = extract_pages(args.input, start, end, logger)
    tasks = build_tasks(pages)
    translations = translate_all(tasks, args.model, cache, args.workers, logger)
    cache.close()

    font_path = resolve_font_path()
    if font_path:
        logger.info("Font: %s", font_path)
    else:
        logger.warning("No Devanagari font found. Text may show as '?'.")

    logger.info("Rendering …")
    create_output_pdf(args.output, pages, translations, font_path, args.font_size_scale, logger)
    logger.info("Done → %s", args.output)


if __name__ == "__main__":
    main()
