#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Combine three existing Figure 5 images.

Layout
------
Left:
    Figure 5A-D

Right:
    Figure 5E on top
    Figure 5F on bottom

The existing panel letters A-F are preserved.
No additional panel letters are added.
"""

from pathlib import Path

from PIL import Image


# ============================================================
# Input and output paths
# ============================================================

ROOT = Path(
    "/mnt/d/cypx/figure/Figure5_contact_PCA"
)

LEFT_IMAGE = (
    ROOT
    / "Figure5ABCD_contact_PCA_2x2_final.png"
)

RIGHT_TOP_IMAGE = (
    ROOT
    / "Figure5E_robust_contact_PCA_coverage.png"
)

RIGHT_BOTTOM_IMAGE = (
    ROOT
    / "Figure5F_replicate_supported_contact_PCA_cells.png"
)

OUTPUT_PNG = (
    ROOT
    / "Figure5_contact_PCA_A_to_F_combined.png"
)

OUTPUT_PDF = (
    ROOT
    / "Figure5_contact_PCA_A_to_F_combined.pdf"
)

OUTPUT_TIFF = (
    ROOT
    / "Figure5_contact_PCA_A_to_F_combined.tiff"
)


# ============================================================
# Layout settings
# ============================================================

# Horizontal space between the ABCD panel and E/F column
COLUMN_GAP = 45

# Vertical space between E and F
ROW_GAP = 30

# White outer margin around the complete figure
OUTER_MARGIN = 30

# Output resolution metadata
OUTPUT_DPI = 600

BACKGROUND = (
    255,
    255,
    255,
)


# ============================================================
# Helper functions
# ============================================================

def require_file(
    path: Path,
) -> None:
    """Raise an informative error when an input image is absent."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Input image not found:\n{path}"
        )


def open_rgb(
    path: Path,
) -> Image.Image:
    """Open an image and place transparency over white."""

    image = Image.open(path)

    if image.mode in {
        "RGBA",
        "LA",
    }:
        rgba = image.convert("RGBA")

        background = Image.new(
            "RGBA",
            rgba.size,
            (
                255,
                255,
                255,
                255,
            ),
        )

        background.alpha_composite(
            rgba
        )

        return background.convert(
            "RGB"
        )

    return image.convert(
        "RGB"
    )


def resize_to_height(
    image: Image.Image,
    target_height: int,
) -> Image.Image:
    """Resize while preserving the original aspect ratio."""

    original_width, original_height = image.size

    if original_height <= 0:
        raise ValueError(
            "Image height must be greater than zero."
        )

    scale = (
        target_height
        / float(original_height)
    )

    target_width = max(
        1,
        int(
            round(
                original_width
                * scale
            )
        ),
    )

    return image.resize(
        (
            target_width,
            target_height,
        ),
        Image.Resampling.LANCZOS,
    )


def center_on_width(
    image: Image.Image,
    target_width: int,
) -> Image.Image:
    """Add white side padding so E and F have equal column width."""

    width, height = image.size

    if width > target_width:
        raise ValueError(
            "Target width is smaller than the image width."
        )

    if width == target_width:
        return image

    canvas = Image.new(
        "RGB",
        (
            target_width,
            height,
        ),
        BACKGROUND,
    )

    x_position = (
        target_width - width
    ) // 2

    canvas.paste(
        image,
        (
            x_position,
            0,
        ),
    )

    return canvas


# ============================================================
# Main workflow
# ============================================================

def main() -> None:
    ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        LEFT_IMAGE,
        RIGHT_TOP_IMAGE,
        RIGHT_BOTTOM_IMAGE,
    ]:
        require_file(
            path
        )

    print(
        "Input images:"
    )

    print(
        f"  A-D: {LEFT_IMAGE}"
    )

    print(
        f"  E:   {RIGHT_TOP_IMAGE}"
    )

    print(
        f"  F:   {RIGHT_BOTTOM_IMAGE}"
    )

    left_image = open_rgb(
        LEFT_IMAGE
    )

    right_top_image = open_rgb(
        RIGHT_TOP_IMAGE
    )

    right_bottom_image = open_rgb(
        RIGHT_BOTTOM_IMAGE
    )

    left_width, left_height = (
        left_image.size
    )

    # E and F together occupy exactly the same height
    # as the A-D panel, excluding the row gap.
    available_right_height = (
        left_height - ROW_GAP
    )

    if available_right_height <= 0:
        raise ValueError(
            "ROW_GAP is too large for the left image height."
        )

    right_top_target_height = (
        available_right_height // 2
    )

    right_bottom_target_height = (
        available_right_height
        - right_top_target_height
    )

    right_top_resized = resize_to_height(
        right_top_image,
        right_top_target_height,
    )

    right_bottom_resized = resize_to_height(
        right_bottom_image,
        right_bottom_target_height,
    )

    right_column_width = max(
        right_top_resized.width,
        right_bottom_resized.width,
    )

    right_top_resized = center_on_width(
        right_top_resized,
        right_column_width,
    )

    right_bottom_resized = center_on_width(
        right_bottom_resized,
        right_column_width,
    )

    content_width = (
        left_width
        + COLUMN_GAP
        + right_column_width
    )

    content_height = left_height

    canvas_width = (
        content_width
        + 2 * OUTER_MARGIN
    )

    canvas_height = (
        content_height
        + 2 * OUTER_MARGIN
    )

    canvas = Image.new(
        "RGB",
        (
            canvas_width,
            canvas_height,
        ),
        BACKGROUND,
    )

    left_x = OUTER_MARGIN
    left_y = OUTER_MARGIN

    right_x = (
        OUTER_MARGIN
        + left_width
        + COLUMN_GAP
    )

    right_top_y = (
        OUTER_MARGIN
    )

    right_bottom_y = (
        OUTER_MARGIN
        + right_top_target_height
        + ROW_GAP
    )

    canvas.paste(
        left_image,
        (
            left_x,
            left_y,
        ),
    )

    canvas.paste(
        right_top_resized,
        (
            right_x,
            right_top_y,
        ),
    )

    canvas.paste(
        right_bottom_resized,
        (
            right_x,
            right_bottom_y,
        ),
    )

    canvas.save(
        OUTPUT_PNG,
        dpi=(
            OUTPUT_DPI,
            OUTPUT_DPI,
        ),
        optimize=True,
    )

    canvas.save(
        OUTPUT_PDF,
        resolution=OUTPUT_DPI,
    )

    canvas.save(
        OUTPUT_TIFF,
        dpi=(
            OUTPUT_DPI,
            OUTPUT_DPI,
        ),
        compression="tiff_lzw",
    )

    print(
        "\nFigure 5 composite completed successfully."
    )

    print(
        f"PNG:  {OUTPUT_PNG}"
    )

    print(
        f"PDF:  {OUTPUT_PDF}"
    )

    print(
        f"TIFF: {OUTPUT_TIFF}"
    )

    print(
        f"Final canvas: "
        f"{canvas_width} × {canvas_height} pixels"
    )

    print(
        f"Left A-D: "
        f"{left_width} × {left_height} pixels"
    )

    print(
        f"Right column: "
        f"{right_column_width} × {left_height} pixels"
    )


if __name__ == "__main__":
    main()
