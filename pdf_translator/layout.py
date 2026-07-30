from typing import Optional

import fitz

from pdf_translator.extractor import TextBlock


BT = 0


def get_text_width(text: str, font_size: float, font: Optional[fitz.Font]) -> float:
    if font is None:
        return len(text) * font_size * 0.55
    try:
        return font.text_length(text, fontsize=font_size)
    except Exception:
        return len(text) * font_size * 0.55


def scale_font_to_fit(
    text: str,
    bbox: tuple[float, float, float, float],
    original_size: float,
    font: Optional[fitz.Font],
    min_scale: float = 0.5,
) -> float:
    box_width = bbox[2] - bbox[0]
    if box_width <= 0:
        return original_size * min_scale

    text_width = get_text_width(text, original_size, font)
    if text_width <= box_width:
        return original_size

    new_size = original_size * (box_width / text_width)
    return max(new_size, original_size * min_scale)


def group_nearby_blocks(
    blocks: list[TextBlock],
    vertical_gap: float = 6.0,
) -> list[list[TextBlock]]:
    if not blocks:
        return []

    sorted_blocks = sorted(blocks, key=lambda b: (b.y0, b.x0))
    groups: list[list[TextBlock]] = [[sorted_blocks[0]]]

    for block in sorted_blocks[1:]:
        prev = groups[-1][-1]
        gap = block.y0 - prev.y1
        same_column = abs(block.x0 - prev.x0) < 20
        if gap <= vertical_gap and block.font_size == prev.font_size and same_column:
            groups[-1].append(block)
        else:
            groups.append([block])

    return groups
