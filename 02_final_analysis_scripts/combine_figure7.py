#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Combine Figure7A and Figure7B horizontally.

Outputs
-------
Figure7_combined_600dpi.png
Figure7_combined_600dpi.tif
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# Working directory and output settings
# ============================================================

WORK_DIR = Path(__file__).resolve().parent

DPI = 600

# Gap between panels
GAP = 80

# Outer margins
LEFT_MARGIN = 50
RIGHT_MARGIN = 50
TOP_MARGIN = 170
BOTTOM_MARGIN = 50

# Panel labels
ADD_PANEL_LABELS = True
LABEL_FONT_SIZE = 180
LABEL_TOP_OFFSET = 10
LABEL_LEFT_OFFSET = 5


# ============================================================
# Find input images
# ============================================================

def find_panel_file(stem: str) -> Path:
    supported_extensions = [
        ".png",
        ".tif",
        ".tiff",
        ".jpg",
        ".jpeg",
        ".bmp",
    ]

    for extension in supported_extensions:
        candidate = WORK_DIR / f"{stem}{extension}"
        if candidate.is_file():
            return candidate

    for file_path in WORK_DIR.iterdir():
        if (
            file_path.is_file()
            and file_path.stem.lower() == stem.lower()
            and file_path.suffix.lower() in supported_extensions
        ):
            return file_path

    raise FileNotFoundError(
        f"Could not find {stem} in:\n{WORK_DIR}\n"
        f"Supported formats: {', '.join(supported_extensions)}"
    )


FIGURE_A = find_panel_file("Figure7A")
FIGURE_B = find_panel_file("Figure7B")


# ============================================================
# Image helpers
# ============================================================

def load_rgb_image(path: Path) -> Image.Image:
    image = Image.open(path)

    print(
        f"Loaded {path.name}: "
        f"{image.width} × {image.height} px, mode={image.mode}"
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


def resize_down_to_height(
    image: Image.Image,
    target_height: int,
) -> Image.Image:
    """Match panel heights without enlarging either image."""

    if image.height <= target_height:
        return image

    scale = target_height / image.height
    new_width = round(image.width * scale)

    return image.resize(
        (new_width, target_height),
        Image.Resampling.LANCZOS,
    )


def load_bold_font(font_size: int):
    font_candidates = [
        "/mnt/c/Windows/Fonts/arialbd.ttf",
        "/mnt/c/Windows/Fonts/calibrib.ttf",
        "/mnt/c/Windows/Fonts/timesbd.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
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
        "Warning: Windows bold font was not found; "
        "using Pillow default font."
    )

    return ImageFont.load_default()


# ============================================================
# Load panels
# ============================================================

panel_a = load_rgb_image(FIGURE_A)
panel_b = load_rgb_image(FIGURE_B)

original_a_size = panel_a.size
original_b_size = panel_b.size


# ============================================================
# Match panel heights
# ============================================================

common_height = min(
    panel_a.height,
    panel_b.height,
)

panel_a = resize_down_to_height(
    panel_a,
    common_height,
)

panel_b = resize_down_to_height(
    panel_b,
    common_height,
)

print()
print(
    f"Figure 7A after matching: "
    f"{panel_a.width} × {panel_a.height} px"
)
print(
    f"Figure 7B after matching: "
    f"{panel_b.width} × {panel_b.height} px"
)


# ============================================================
# Create canvas
# ============================================================

canvas_width = (
    LEFT_MARGIN
    + panel_a.width
    + GAP
    + panel_b.width
    + RIGHT_MARGIN
)

canvas_height = (
    TOP_MARGIN
    + common_height
    + BOTTOM_MARGIN
)

canvas = Image.new(
    "RGB",
    (canvas_width, canvas_height),
    "white",
)

panel_a_x = LEFT_MARGIN
panel_b_x = LEFT_MARGIN + panel_a.width + GAP
panel_y = TOP_MARGIN

canvas.paste(
    panel_a,
    (panel_a_x, panel_y),
)

canvas.paste(
    panel_b,
    (panel_b_x, panel_y),
)


# ============================================================
# Add A and B labels
# ============================================================

if ADD_PANEL_LABELS:
    draw = ImageDraw.Draw(canvas)
    font = load_bold_font(LABEL_FONT_SIZE)

    draw.text(
        (
            panel_a_x + LABEL_LEFT_OFFSET,
            LABEL_TOP_OFFSET,
        ),
        "A",
        fill="black",
        font=font,
    )

    draw.text(
        (
            panel_b_x + LABEL_LEFT_OFFSET,
            LABEL_TOP_OFFSET,
        ),
        "B",
        fill="black",
        font=font,
    )


# ============================================================
# Save outputs
# ============================================================

png_output = WORK_DIR / "Figure7_combined_600dpi.png"
tiff_output = WORK_DIR / "Figure7_combined_600dpi.tif"

canvas.save(
    png_output,
    format="PNG",
    dpi=(DPI, DPI),
    optimize=False,
)

canvas.save(
    tiff_output,
    format="TIFF",
    dpi=(DPI, DPI),
    compression="tiff_lzw",
)


# ============================================================
# Report
# ============================================================

width_mm = canvas.width / DPI * 25.4
height_mm = canvas.height / DPI * 25.4

print()
print("=" * 70)
print("Figure 7 combination completed")
print("=" * 70)

print(
    f"Original Figure 7A: "
    f"{original_a_size[0]} × {original_a_size[1]} px"
)

print(
    f"Original Figure 7B: "
    f"{original_b_size[0]} × {original_b_size[1]} px"
)

print(
    f"Combined image: "
    f"{canvas.width} × {canvas.height} px"
)

print(
    f"Physical size at {DPI} dpi: "
    f"{width_mm:.1f} × {height_mm:.1f} mm"
)

print()
print(f"PNG saved to:\n{png_output}")
print()
print(f"TIFF saved to:\n{tiff_output}")
