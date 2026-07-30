import os
from typing import Optional

import fitz

from pdf_translator import config
from pdf_translator.extractor import PageContent

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagariUI-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf",
    "NotoSansDevanagari-Regular.ttf",
    os.path.expanduser("~/.fonts/NotoSansDevanagari-Regular.ttf"),
    os.path.expanduser("~/.local/share/fonts/NotoSansDevanagari-Regular.ttf"),
]

FONTNAME_DEV = "MDev"


def find_font_path(custom_path: Optional[str] = None) -> Optional[str]:
    if custom_path and os.path.isfile(custom_path):
        return custom_path
    for p in FONT_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


def _is_devanagari(ch: str) -> bool:
    cp = ord(ch)
    return (0x0900 <= cp <= 0x097F) or (0xA8E0 <= cp <= 0xA8FF) or (0x1CD0 <= cp <= 0x1CFF)


def _script_segments(text: str) -> list[tuple[str, str]]:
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


def render_page(
    doc: fitz.Document,
    pc: PageContent,
    translations: dict[int, str],
    dev_font_path: Optional[str],
    font_size_scale: float,
    logger,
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
            logger.warning("Font embed failed: %s", e)

    # Drawings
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
                    page.draw_rect(fitz.Rect(args[0]), color=color, width=width, fill=fill)
                elif op == "l":
                    page.draw_line(args[0], args[1], color=color, width=width)
        except Exception:
            pass

    # Images
    for img in pc.images:
        try:
            page.insert_image(img.bbox, stream=img.image_bytes, keepaspectratio=True)
        except Exception:
            pass

    # Text blocks
    if dev_font is None:
        for blk in pc.text_blocks:
            mr = translations.get(blk.block_id, blk.text)
            if not mr.strip():
                continue
            sz = max(blk.font_size * font_size_scale, config.MIN_FONT_SIZE)
            try:
                page.insert_textbox(blk.bbox, mr, fontname="helv", fontsize=sz, color=(0, 0, 0))
            except Exception:
                pass
    else:
        line_spacing = 1.15
        for blk in pc.text_blocks:
            mr = translations.get(blk.block_id, blk.text)
            if not mr.strip():
                continue
            sz = max(blk.font_size * font_size_scale, config.MIN_FONT_SIZE)
            bw = blk.x1 - blk.x0
            bh = blk.y1 - blk.y0
            if bw <= 0 or bh <= 0:
                continue

            tw = fitz.TextWriter(fitz.Rect(0, 0, pw, ph))
            cursor_x = blk.x0
            cursor_y = blk.y1
            line_h = sz * line_spacing
            line_start_x = blk.x0

            for mode, seg in _script_segments(mr):
                f = dev_font if mode == "devanagari" else lat_font
                seg_w = f.text_length(seg, fontsize=sz) if f else len(seg) * sz * 0.5
                if cursor_x + seg_w > blk.x1 and cursor_x > line_start_x:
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

    # Tables
    if dev_font is not None:
        tw = fitz.TextWriter(fitz.Rect(0, 0, pw, ph))
        for tbl in pc.tables:
            for row in tbl.cells:
                for cell in row:
                    try:
                        page.draw_rect(fitz.Rect(cell.bbox), color=(0, 0, 0), width=0.5)
                        if cell.text.strip():
                            csz = max(8 * font_size_scale, config.MIN_FONT_SIZE)
                            cx = cell.bbox[0] + 2
                            cy = cell.bbox[3] - 2
                            for mode, seg in _script_segments(cell.text):
                                f = dev_font if mode == "devanagari" else lat_font
                                tw.append((cx, cy), seg, font=f, fontsize=csz)
                                cx = tw.last_point.x
                    except Exception:
                        pass
        tw.write_text(page, overlay=True)


def create_output_pdf(
    output_path: str,
    pages: list[PageContent],
    translations: dict[int, dict[int, str]],
    font_path: Optional[str],
    font_size_scale: float,
    logger,
):
    doc = fitz.Document()
    fp = find_font_path(font_path)
    if fp is None:
        logger.warning("No Devanagari font. Install Noto Sans Devanagari.")
    for pc in pages:
        trans = translations.get(pc.page_num, {})
        render_page(doc, pc, trans, fp, font_size_scale, logger)
    doc.save(output_path, deflate=True, garbage=4)
    doc.close()
