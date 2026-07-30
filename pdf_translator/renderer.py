import os
from typing import Optional

import fitz

import config
from extractor import PageContent, ImageBlock, TableBlock
from layout import scale_font_to_fit

CANDIDATE_FONTS = [
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagariUI-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/truetype/google/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/truetype/NotoSansDevanagari-Regular.ttf",
    "/usr/local/share/fonts/NotoSansDevanagari-Regular.ttf",
    "NotoSansDevanagari-Regular.ttf",
    os.path.expanduser("~/.fonts/NotoSansDevanagari-Regular.ttf"),
    os.path.expanduser("~/.local/share/fonts/NotoSansDevanagari-Regular.ttf"),
]

FONTNAME = "Mfont"


def load_marathi_font(font_path: Optional[str] = None) -> Optional[fitz.Font]:
    paths_to_try: list[str] = []
    if font_path and os.path.exists(font_path):
        paths_to_try.append(font_path)
    paths_to_try.extend(CANDIDATE_FONTS)

    for path in paths_to_try:
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    fontbuf = f.read()
                font = fitz.Font(fontname=FONTNAME, fontbuf=fontbuf)
                return font
            except Exception:
                continue

    try:
        font = fitz.Font(fontname="notosansdevanagari")
        return font
    except Exception:
        pass

    return None


def render_page(
    output_doc: fitz.Document,
    page_content: PageContent,
    translations: dict[int, str],
    font: Optional[fitz.Font],
    font_size_scale: float,
    logger,
):
    pw = page_content.page_width
    ph = page_content.page_height
    page = output_doc.new_page(width=pw, height=ph)

    _draw_vector_drawings(page, page_content.drawings, logger)
    _insert_images(page, page_content.images, logger)
    _place_translated_text(page, page_content, translations, font, font_size_scale, logger)
    _draw_tables(page, page_content.tables, font, font_size_scale, logger)


def _draw_vector_drawings(page: fitz.Page, drawings: list[dict], logger):
    for d in drawings:
        try:
            color = d.get("color", (0, 0, 0))
            width = d.get("width", 1)
            fill = d.get("fill", None)
            items = d.get("items", [])
            for item in items:
                if not item:
                    continue
                op = item[0]
                args = item[1:]
                if op == "re":
                    rect = fitz.Rect(args[0])
                    page.draw_rect(rect, color=color, width=width, fill=fill)
                elif op == "qu":
                    quad = fitz.Quad(args[0])
                    page.draw_quad(quad, color=color, width=width, fill=fill)
                elif op == "l":
                    page.draw_line(args[0], args[1], color=color, width=width)
                elif op == "c":
                    page.draw_bezier(args[0], args[1], args[2], args[3],
                                     color=color, width=width)
                elif op == "ll":
                    page.draw_line(args[0], args[1], color=color, width=width)
        except Exception as exc:
            logger.debug(f"Drawing failed: {exc}")


def _insert_images(page: fitz.Page, images: list[ImageBlock], logger):
    for img in images:
        try:
            page.insert_image(
                img.bbox,
                stream=img.image_bytes,
                keepaspectratio=True,
            )
        except Exception as exc:
            logger.warning(f"Image insert failed at {img.bbox}: {exc}")


def _place_translated_text(
    page: fitz.Page,
    pc: PageContent,
    translations: dict[int, str],
    font: Optional[fitz.Font],
    font_size_scale: float,
    logger,
):
    text_color = (0.0, 0.0, 0.0)

    for block in pc.text_blocks:
        translated = translations.get(block.block_id, block.text)
        if not translated.strip():
            continue

        bbox = block.bbox
        new_size = block.font_size * font_size_scale

        if font is not None:
            new_size = scale_font_to_fit(translated, bbox, new_size, font)
        new_size = max(new_size, config.MIN_FONT_SIZE)

        align_map = {0: fitz.TEXT_ALIGN_LEFT, 1: fitz.TEXT_ALIGN_CENTER, 2: fitz.TEXT_ALIGN_RIGHT}
        align = align_map.get(block.alignment, fitz.TEXT_ALIGN_LEFT)

        try:
            if font is not None:
                page.insert_textbox(
                    bbox, translated,
                    fontname=FONTNAME,
                    fontsize=new_size,
                    color=text_color,
                    align=align,
                    lineheight=1.1,
                )
            else:
                page.insert_textbox(
                    bbox, translated,
                    fontname="helv",
                    fontsize=new_size,
                    color=text_color,
                    align=align,
                    lineheight=1.1,
                )
        except Exception as exc:
            logger.warning(f"Text insert failed at {bbox}: {exc}")


def _draw_tables(
    page: fitz.Page,
    tables: list[TableBlock],
    font: Optional[fitz.Font],
    font_size_scale: float,
    logger,
):
    for table in tables:
        for row in table.cells:
            for cell in row:
                try:
                    cell_rect = fitz.Rect(cell.bbox)
                    page.draw_rect(cell_rect, color=(0, 0, 0), width=0.5)

                    cell_text = cell.text.strip()
                    if cell_text:
                        cell_font_size = 8 * font_size_scale
                        cell_font_size = max(cell_font_size, config.MIN_FONT_SIZE)
                        if font is not None:
                            page.insert_textbox(
                                cell.bbox, cell_text,
                                fontname=FONTNAME,
                                fontsize=cell_font_size,
                                color=(0, 0, 0),
                                align=fitz.TEXT_ALIGN_LEFT,
                            )
                        else:
                            page.insert_textbox(
                                cell.bbox, cell_text,
                                fontname="helv",
                                fontsize=cell_font_size,
                                color=(0, 0, 0),
                            )
                except Exception as exc:
                    logger.debug(f"Table cell draw failed: {exc}")


def create_output_pdf(
    output_path: str,
    pages_content: list[PageContent],
    all_translations: dict[int, dict[int, str]],
    font_path: Optional[str],
    font_size_scale: float,
    logger,
):
    doc = fitz.Document()
    font = load_marathi_font(font_path)

    if font is None:
        logger.warning(
            "No Devanagari font found. Marathi text may not render correctly. "
            "Install Noto Sans Devanagari: sudo apt install fonts-noto-cjk"
        )

    for pc in pages_content:
        translations = all_translations.get(pc.page_num, {})
        render_page(doc, pc, translations, font, font_size_scale, logger)

    doc.save(output_path, deflate=True, garbage=4)
    doc.close()
