#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Combine Figure4A and Figure4B horizontally.

Layout
------
A | B

The panel letters are placed in a separate white band above
the source images, preventing overlap with axis labels.

Outputs
-------
Figure4_combined_600dpi.png
Figure4_combined_600dpi.tif
"""

from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


# ============================================================
# Paths
# ============================================================

WORK_DIR = Path(__file__).resolve().parent

FIGURE_A = WORK_DIR / "Figure4A.png"
FIGURE_B = WORK_DIR / "Figure4B.png"

OUTPUT_PNG = WORK_DIR / "Figure4_combined_600dpi.png"
OUTPUT_TIF = WORK_DIR / "Figure4_combined_600dpi.tif"


# ============================================================
# Output and layout settings
# ============================================================

DPI = 600

# Both source panels will be resized to this height.
TARGET_PANEL_HEIGHT = 2200

# Space between the two panels
PANEL_GAP = 45

# Outer margins
LEFT_MARGIN = 35
RIGHT_MARGIN = 35
TOP_MARGIN = 20
BOTTOM_MARGIN = 35

# Separate white area above each source image for A/B labels
LABEL_BAND_HEIGHT = 185

# Panel-label appearance
LABEL_FONT_SIZE = 150
LABEL_OFFSET_X = 12
LABEL_OFFSET_Y = 0

# Optional white rectangle behind the letters
LABEL_BACKGROUND_PADDING = 6


# ============================================================
# Helper functions
# ============================================================

def check_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Input image not found:\n{path}"
        )


def load_on_white(path: Path) -> Image.Image:
    """
    Load an image and flatten any transparency onto white.
    """

    check_file(path)

    image = Image.open(path)

    print(
        f"Loaded {path.name}: "
        f"{image.width} × {image.height} px, "
        f"mode={image.mode}"
    )

    if image.mode in {"RGBA", "LA"}:
        rgba = image.convert("RGBA")

        background = Image.new(
            "RGBA",
            rgba.size,
            (255, 255, 255, 255),
        )

        background.alpha_composite(rgba)

        return background.convert("RGB")

    if image.mode == "P" and "transparency" in image.info:
        rgba = image.convert("RGBA")

        background = Image.new(
            "RGBA",
            rgba.size,
            (255, 255, 255, 255),
        )

        background.alpha_composite(rgba)

        return background.convert("RGB")

    return image.convert("RGB")


def resize_to_height(
    image: Image.Image,
    target_height: int,
) -> Image.Image:
    """
    Resize while preserving the image aspect ratio.
    """

    scale = target_height / image.height

    new_width = round(
        image.width * scale
    )

    return image.resize(
        (
            new_width,
            target_height,
        ),
        Image.Resampling.LANCZOS,
    )


def load_bold_font(
    font_size: int,
):
    """
    Load a common Windows bold font.
    """

    font_candidates: Sequence[str] = [
        "/mnt/c/Windows/Fonts/arialbd.ttf",
        "/mnt/c/Windows/Fonts/calibrib.ttf",
        "/mnt/c/Windows/Fonts/timesbd.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]

    for font_path in font_candidates:
        try:
            return ImageFont.truetype(
                font_path,
                font_size,
            )
        except OSError:
            continue

    print(
        "Warning: bold system font was not found; "
        "using Pillow's default font."
    )

    return ImageFont.load_default()


def draw_panel_label(
    draw: ImageDraw.ImageDraw,
    label: str,
    panel_x: int,
    label_band_y: int,
    font,
) -> None:
    """
    Draw a panel letter inside the dedicated top label band.
    """

    text_x = panel_x + LABEL_OFFSET_X
    text_y = label_band_y + LABEL_OFFSET_Y

    text_bbox = draw.textbbox(
        (
            text_x,
            text_y,
        ),
        label,
        font=font,
    )

    background_bbox = (
        text_bbox[0] - LABEL_BACKGROUND_PADDING,
        text_bbox[1] - LABEL_BACKGROUND_PADDING,
        text_bbox[2] + LABEL_BACKGROUND_PADDING,
        text_bbox[3] + LABEL_BACKGROUND_PADDING,
    )

    draw.rectangle(
        background_bbox,
        fill="white",
    )

    draw.text(
        (
            text_x,
            text_y,
        ),
        label,
        fill="black",
        font=font,
    )


# ============================================================
# Load source images
# ============================================================

panel_a = load_on_white(FIGURE_A)
panel_b = load_on_white(FIGURE_B)


# ============================================================
# Resize to equal height
# ============================================================

panel_a = resize_to_height(
    panel_a,
    TARGET_PANEL_HEIGHT,
)

panel_b = resize_to_height(
    panel_b,
    TARGET_PANEL_HEIGHT,
)

print()
print(
    f"Resized Figure4A: "
    f"{panel_a.width} × {panel_a.height} px"
)

print(
    f"Resized Figure4B: "
    f"{panel_b.width} × {panel_b.height} px"
)


# ============================================================
# Create white canvas
# ============================================================

canvas_width = (
    LEFT_MARGIN
    + panel_a.width
    + PANEL_GAP
    + panel_b.width
    + RIGHT_MARGIN
)

canvas_height = (
    TOP_MARGIN
    + LABEL_BAND_HEIGHT
    + TARGET_PANEL_HEIGHT
    + BOTTOM_MARGIN
)

canvas = Image.new(
    "RGB",
    (
        canvas_width,
        canvas_height,
    ),
    "white",
)


# ============================================================
# Panel positions
# ============================================================

panel_a_x = LEFT_MARGIN

panel_b_x = (
    LEFT_MARGIN
    + panel_a.width
    + PANEL_GAP
)

label_band_y = TOP_MARGIN

panel_y = (
    TOP_MARGIN
    + LABEL_BAND_HEIGHT
)


# ============================================================
# Paste source panels
# ============================================================

canvas.paste(
    panel_a,
    (
        panel_a_x,
        panel_y,
    ),
)

canvas.paste(
    panel_b,
    (
        panel_b_x,
        panel_y,
    ),
)


# ============================================================
# Add larger A/B labels above the plots
# ============================================================

draw = ImageDraw.Draw(canvas)

label_font = load_bold_font(
    LABEL_FONT_SIZE
)

draw_panel_label(
    draw=draw,
    label="A",
    panel_x=panel_a_x,
    label_band_y=label_band_y,
    font=label_font,
)

draw_panel_label(
    draw=draw,
    label="B",
    panel_x=panel_b_x,
    label_band_y=label_band_y,
    font=label_font,
)


# ============================================================
# Save outputs
# ============================================================

canvas.save(
    OUTPUT_PNG,
    format="PNG",
    dpi=(
        DPI,
        DPI,
    ),
    optimize=False,
)

canvas.save(
    OUTPUT_TIF,
    format="TIFF",
    dpi=(
        DPI,
        DPI,
    ),
    compression="tiff_lzw",
)


# ============================================================
# Report
# ============================================================

width_mm = (
    canvas.width
    / DPI
    * 25.4
)

height_mm = (
    canvas.height
    / DPI
    * 25.4
)

print()
print("=" * 72)
print("Figure 4 combination completed")
print("=" * 72)

print(
    f"Combined image: "
    f"{canvas.width} × {canvas.height} px"
)

print(
    f"Physical size at {DPI} dpi: "
    f"{width_mm:.1f} × {height_mm:.1f} mm"
)

print()
print(
    f"PNG saved to:\n"
    f"{OUTPUT_PNG}"
)

print()
print(
    f"TIFF saved to:\n"
    f"{OUTPUT_TIF}"
)
