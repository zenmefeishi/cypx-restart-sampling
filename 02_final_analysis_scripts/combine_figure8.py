#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Combine Figure 8 panels vertically:

    A
    B + C
    D + E

The D/E block is shifted to the left to improve the symmetry of the
final combined figure.

Working directory in WSL:
    /mnt/d/cypx/paper/figure_new

Equivalent Windows directory:
    D:\\cypx\\paper\\figure_new

Supported input names:
    Panel A:
        Figure8A_A.png
        Figure8B_A.png

    Panels B/C:
        Figure8B_BC.png

    Panels D/E:
        Figure8C_DE.png
        Figure8B_DE.png

Outputs:
    Figure8_combined_600dpi.png
    Figure8_combined_600dpi.tif
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image


# =============================================================================
# Configuration
# =============================================================================

WORK_DIR = Path(__file__).resolve().parent

OUTPUT_PNG = WORK_DIR / "Figure8_combined_600dpi.png"
OUTPUT_TIF = WORK_DIR / "Figure8_combined_600dpi.tif"

DPI = 600
VERTICAL_GAP = 35

TOP_MARGIN = 20
BOTTOM_MARGIN = 20
LEFT_MARGIN = 20
RIGHT_MARGIN = 20

# Horizontal offsets relative to automatic centering.
# Positive values move ablock right; negative values move it left.
PANEL_A_X_OFFSET = 0
PANEL_BC_X_OFFSET = 0
PANEL_DE_X_OFFSET = -950


# =============================================================================
# Input-file resolution
# =============================================================================

def find_existing_file(
    directory: Path,
    candidates: Iterable[str],
    description: str,
) -> Path:
    """Return the first existing file from a list of candidate names."""

    checked: list[str] = []

    for filename in candidates:
        path = directory / filename
        checked.append(str(path))

        if path.is_file():
            return path

    checked_text = "\n".join(
        f"  - {item}"
        for item in checked
    )

    raise FileNotFoundError(
        f"Could not find {description}.\n"
        f"Checked:\n{checked_text}"
    )


def open_on_white(path: Path) -> Image.Image:
    """Open an image and replace transparent regions with white."""

    image = Image.open(path).convert("RGBA")

    background = Image.new(
        mode="RGBA",
        size=image.size,
        color=(255, 255, 255, 255),
    )

    background.alpha_composite(image)

    return background.convert("RGB")


# =============================================================================
# Figure assembly
# =============================================================================

def main() -> int:
    if not WORK_DIR.is_dir():
        raise NotADirectoryError(
            f"Input directory does not exist:\n{WORK_DIR}"
        )

    panel_a_path = find_existing_file(
        WORK_DIR,
        [
            "Figure8A_A.png",
            "Figure8B_A.png",
        ],
        "Figure 8 panel A",
    )

    panel_bc_path = find_existing_file(
        WORK_DIR,
        [
            "Figure8B_BC.png",
        ],
        "Figure 8 panels B/C",
    )

    panel_de_path = find_existing_file(
        WORK_DIR,
        [
            "Figure8C_DE.png",
            "Figure8B_DE.png",
        ],
        "Figure 8 panels D/E",
    )

    panel_a = open_on_white(panel_a_path)
    panel_bc = open_on_white(panel_bc_path)
    panel_de = open_on_white(panel_de_path)

    image_blocks = [
        ("Panel A", panel_a, PANEL_A_X_OFFSET),
        ("Panels B/C", panel_bc, PANEL_BC_X_OFFSET),
        ("Panels D/E", panel_de, PANEL_DE_X_OFFSET),
    ]

    content_width = max(
        image.width
        for _, image, _ in image_blocks
    )

    canvas_width = (
        LEFT_MARGIN
        + content_width
        + RIGHT_MARGIN
    )

    canvas_height = (
        TOP_MARGIN
        + sum(
            image.height
            for _, image, _ in image_blocks
        )
        + VERTICAL_GAP * (len(image_blocks) - 1)
        + BOTTOM_MARGIN
    )

    canvas = Image.new(
        mode="RGB",
        size=(canvas_width, canvas_height),
        color="white",
    )

    current_y = TOP_MARGIN
    placement_report: list[tuple[str, int, int]] = []

    for label, image, x_offset in image_blocks:
        centered_x = (
            LEFT_MARGIN
            + (content_width - image.width) // 2
        )

        current_x = centered_x + x_offset

        if current_x < 0:
            raise ValueError(
                f"{label} is shifted beyond the left edge.\n"
                f"Calculated x position: {current_x}"
            )

        if current_x + image.width > canvas_width:
            raise ValueError(
                f"{label} is shifted beyond the right edge.\n"
                f"Calculated right edge: {current_x + image.width}\n"
                f"Canvas width: {canvas_width}"
            )

        canvas.paste(
            image,
            (current_x, current_y),
        )

        placement_report.append(
            (label, current_x, current_y)
        )

        current_y += image.height + VERTICAL_GAP

    canvas.save(
        OUTPUT_PNG,
        format="PNG",
        dpi=(DPI, DPI),
        optimize=True,
    )

    canvas.save(
        OUTPUT_TIF,
        format="TIFF",
        dpi=(DPI, DPI),
        compression="tiff_lzw",
    )

    print()
    print("Figure 8 assembled successfully.")
    print("=" * 72)
    print(
        f"Panel A:   {panel_a_path.name:<22} "
        f"{panel_a.size}"
    )
    print(
        f"Panels BC: {panel_bc_path.name:<22} "
        f"{panel_bc.size}"
    )
    print(
        f"Panels DE: {panel_de_path.name:<22} "
        f"{panel_de.size}"
    )
    print("-" * 72)

    for label, x_position, y_position in placement_report:
        print(
            f"{label:<12} "
            f"x={x_position:>5}, y={y_position:>5}"
        )

    print("-" * 72)
    print(
        f"D/E horizontal offset: "
        f"{PANEL_DE_X_OFFSET:+d} pixels"
    )
    print(
        f"Output size: "
        f"{canvas.width} × {canvas.height} pixels"
    )
    print()
    print(f"PNG: {OUTPUT_PNG}")
    print(f"TIF: {OUTPUT_TIF}")
    print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
