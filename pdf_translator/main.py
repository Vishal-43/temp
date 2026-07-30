#!/usr/bin/env python3
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import fitz
import pdfplumber
from tqdm import tqdm

import config
from extractor import extract_page_content
from renderer import create_output_pdf
from translator import TranslationCache, translate_text_block
from utils import setup_logging


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Translate OCR PDFs from English to Marathi using local Ollama models."
    )
    p.add_argument("input", help="Input PDF file path")
    p.add_argument("output", help="Output PDF file path")
    p.add_argument("--model", default=config.MODEL,
                    help=f"Ollama model name (default: {config.MODEL})")
    p.add_argument("--workers", type=int, default=config.NUM_WORKERS,
                    help=f"Parallel workers (default: {config.NUM_WORKERS})")
    p.add_argument("--cache", default=config.CACHE_DB,
                    help=f"Translation cache db path (default: {config.CACHE_DB})")
    p.add_argument("--font", default=config.FONT_PATH,
                    help="Path to Marathi-supporting TrueType font")
    p.add_argument("--font-size-scale", type=float, default=config.FONT_SIZE_SCALE,
                    help=f"Font size scaling factor (default: {config.FONT_SIZE_SCALE})")
    p.add_argument("--start-page", type=int, default=None,
                    help="First page to process (1-indexed)")
    p.add_argument("--end-page", type=int, default=None,
                    help="Last page to process (1-indexed)")
    p.add_argument("--log-level", default=config.LOG_LEVEL,
                    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                    help="Logging level")
    return p


def extract_all_pages(
    pdf_path: str,
    start: int,
    end: int,
    logger,
) -> tuple[list, fitz.Document, pdfplumber.PDF]:
    pdf_doc = fitz.open(pdf_path)
    plumber_pdf = pdfplumber.open(pdf_path)
    pages_content = []

    for page_num in range(start, end):
        logger.info(f"Extracting page {page_num + 1}")
        pc = extract_page_content(pdf_doc, plumber_pdf, page_num)
        pages_content.append(pc)

    return pages_content, pdf_doc, plumber_pdf


def build_translation_tasks(
    pages_content: list,
) -> list[tuple[int, int, str]]:
    tasks: list[tuple[int, int, str]] = []
    for pc in pages_content:
        for block in pc.text_blocks:
            if block.text.strip():
                tasks.append((pc.page_num, block.block_id, block.text))
    return tasks


def run_translations(
    tasks: list[tuple[int, int, str]],
    model: str,
    cache: TranslationCache,
    workers: int,
    logger,
) -> dict[int, dict[int, str]]:
    results: dict[int, dict[int, str]] = {}

    if not tasks:
        return results

    logger.info(f"Translating {len(tasks)} text blocks across {workers} workers...")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        fut_map = {}
        for pn, bid, text in tasks:
            fut = executor.submit(translate_text_block, text, model, cache, logger)
            fut_map[fut] = (pn, bid)

        with tqdm(total=len(fut_map), desc="Translating", unit="block") as pbar:
            for fut in as_completed(fut_map):
                pn, bid = fut_map[fut]
                try:
                    translated = fut.result()
                except Exception as e:
                    logger.error(f"Translation task failed for page {pn} block {bid}: {e}")
                    translated = next((t for p, b, t in tasks if p == pn and b == bid), "")
                results.setdefault(pn, {})[bid] = translated
                pbar.update(1)

    logger.info(cache.stats())
    return results


def main():
    args = build_arg_parser().parse_args()
    logger = setup_logging(args.log_level)

    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)

    pdf_doc_check = fitz.open(args.input)
    total_pages = len(pdf_doc_check)
    pdf_doc_check.close()

    start = (args.start_page - 1) if args.start_page else 0
    end = args.end_page if args.end_page else total_pages
    start = max(0, start)
    end = min(end, total_pages)

    if start >= end:
        logger.error(f"Invalid page range: {start + 1} to {end}")
        sys.exit(1)

    logger.info(f"PDF: {args.input}  |  Pages: {start + 1}-{end}/{total_pages}")
    logger.info(f"Model: {args.model}  |  Workers: {args.workers}  |  Font scale: {args.font_size_scale}")

    cache = TranslationCache(args.cache)

    pages_content, pdf_doc, plumber_pdf = extract_all_pages(args.input, start, end, logger)
    pdf_doc.close()
    plumber_pdf.close()

    tasks = build_translation_tasks(pages_content)
    all_translations = run_translations(tasks, args.model, cache, args.workers, logger)

    logger.info("Rendering output PDF...")
    create_output_pdf(
        args.output,
        pages_content,
        all_translations,
        args.font,
        args.font_size_scale,
        logger,
    )

    cache.close()
    logger.info(f"Done. Output: {args.output}")


if __name__ == "__main__":
    main()
