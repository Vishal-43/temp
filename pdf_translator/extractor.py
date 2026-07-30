from dataclasses import dataclass, field
from typing import Optional

import fitz
import pdfplumber


@dataclass
class TextBlock:
    text: str
    bbox: tuple[float, float, float, float]
    font_size: float
    font_name: str
    alignment: int
    page_num: int
    block_id: int
    line_idx: int
    is_heading: bool = False
    is_bullet: bool = False
    is_numbered: bool = False

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class ImageBlock:
    bbox: tuple[float, float, float, float]
    image_bytes: bytes
    page_num: int
    xref: int

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]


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


def _is_bullet(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    prefixes = ("\u2022", "\u25cf", "\u25e6", "\u2219", "- ", "* ", "\u2013 ")
    return any(t.startswith(p) for p in prefixes)


def _is_numbered(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    import re
    return bool(re.match(r"^\d+[.)]\s", t))


def _get_block_alignment(page_dict_block: dict) -> int:
    try:
        return page_dict_block.get("alignment", 0)
    except Exception:
        return 0


def extract_text_blocks(page: fitz.Page, page_num: int) -> list[TextBlock]:
    blocks: list[TextBlock] = []
    page_dict = page.get_text("dict")

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue

        block_number = block.get("number", 0)
        block_alignment = _get_block_alignment(block)

        for line_idx, line in enumerate(block.get("lines", [])):
            line_text = ""
            font_names: set[str] = set()
            font_sizes: list[float] = []

            for span in line.get("spans", []):
                line_text += span.get("text", "")
                font_names.add(span.get("font", "Unknown"))
                font_sizes.append(span.get("size", 12.0))

            if not line_text.strip():
                continue

            raw_bbox = line.get("bbox")
            if raw_bbox is None:
                continue
            bbox = (float(raw_bbox[0]), float(raw_bbox[1]),
                    float(raw_bbox[2]), float(raw_bbox[3]))

            avg_size = sum(font_sizes) / len(font_sizes) if font_sizes else 12.0
            avg_font = max(font_names, key=lambda f: len(f)) if font_names else "Unknown"

            blocks.append(TextBlock(
                text=line_text,
                bbox=bbox,
                font_size=avg_size,
                font_name=avg_font,
                alignment=block_alignment,
                page_num=page_num,
                block_id=block_number,
                line_idx=line_idx,
                is_heading=avg_size > 14,
                is_bullet=_is_bullet(line_text),
                is_numbered=_is_numbered(line_text),
            ))

    return blocks


def extract_images(page: fitz.Page, page_num: int) -> list[ImageBlock]:
    images: list[ImageBlock] = []
    image_list = page.get_images(full=True)

    seen_xrefs: set[int] = set()
    for img in image_list:
        xref = img[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)

        bbox = page.get_image_bbox(img)
        if bbox is None:
            continue

        try:
            base_image = page.parent.extract_image(xref)
            image_bytes = base_image["image"]
        except Exception:
            continue

        images.append(ImageBlock(
            bbox=(float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1)),
            image_bytes=image_bytes,
            page_num=page_num,
            xref=xref,
        ))

    return images


def extract_tables(plumber_page, page_num: int) -> list[TableBlock]:
    tables: list[TableBlock] = []
    try:
        detected = plumber_page.find_tables()
    except Exception:
        return tables

    for table in detected:
        raw_bbox = table.bbox
        cells: list[list[TableCell]] = []
        cell_grid = table.cells if hasattr(table, "cells") and table.cells else []
        data_grid = table.data if hasattr(table, "data") else []

        for row_idx, row_data in enumerate(data_grid):
            cell_row: list[TableCell] = []
            for col_idx, cell_text in enumerate(row_data):
                cell_index = row_idx * len(row_data) + col_idx
                cell_bbox = raw_bbox
                if cell_grid and cell_index < len(cell_grid):
                    cb = cell_grid[cell_index]
                    cell_bbox = (float(cb[0]), float(cb[1]), float(cb[2]), float(cb[3]))
                cell_row.append(TableCell(
                    text=str(cell_text) if cell_text is not None else "",
                    bbox=cell_bbox,
                ))
            cells.append(cell_row)

        tables.append(TableBlock(
            bbox=(float(raw_bbox[0]), float(raw_bbox[1]),
                  float(raw_bbox[2]), float(raw_bbox[3])),
            cells=cells,
            page_num=page_num,
        ))

    return tables


def extract_drawings(page: fitz.Page) -> list[dict]:
    try:
        return page.get_drawings()
    except Exception:
        return []


def extract_page_content(
    pdf_document: fitz.Document,
    pdfplumber_pdf: pdfplumber.PDF,
    page_num: int,
) -> PageContent:
    page = pdf_document[page_num]
    plumber_page = pdfplumber_pdf.pages[page_num]

    rect = page.mediabox
    page_width = float(rect.width) if rect else 612.0
    page_height = float(rect.height) if rect else 792.0

    text_blocks = extract_text_blocks(page, page_num)
    images = extract_images(page, page_num)
    tables = extract_tables(plumber_page, page_num)
    drawings = extract_drawings(page)

    return PageContent(
        page_num=page_num,
        page_width=page_width,
        page_height=page_height,
        text_blocks=text_blocks,
        images=images,
        tables=tables,
        drawings=drawings,
    )
