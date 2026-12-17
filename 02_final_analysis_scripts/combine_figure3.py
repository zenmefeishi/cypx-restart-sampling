from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

# =========================
# basic settings
# =========================
workdir = Path("/mnt/d/cypx/paper/figure_new")

img_a_path = workdir / "Figure3A.png"
img_b_path = workdir / "Figure3B.png"
out_path   = workdir / "Figure3_combined.png"

# panel labels
label_a = "A"
label_b = "B"

# layout
outer_margin = 80        # outer white margin
gap = 50                 # gap between A and B
label_font_size = 120     # panel-letter size
label_x_offset = 18      # distance from left edge of each panel
label_y_offset = 10      # distance from top edge of each panel

# scale panels to the same height
target_panel_height = 2200   # can increase to 2400/2600 if needed

# =========================
# helper functions
# =========================
def load_font(size):
    candidates = [
        "/mnt/c/Windows/Fonts/arialbd.ttf",
        "/mnt/c/Windows/Fonts/Arialbd.ttf",
        "/mnt/c/Windows/Fonts/ARIALBD.TTF",
        "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for f in candidates:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()

def resize_to_height(img, target_h):
    w, h = img.size
    new_w = int(w * target_h / h)
    return img.resize((new_w, target_h), Image.LANCZOS)

# =========================
# load images
# =========================
img_a = Image.open(img_a_path).convert("RGBA")
img_b = Image.open(img_b_path).convert("RGBA")

print(f"Loaded A: {img_a_path.name} -> {img_a.size[0]} x {img_a.size[1]}")
print(f"Loaded B: {img_b_path.name} -> {img_b.size[0]} x {img_b.size[1]}")

# resize
img_a = resize_to_height(img_a, target_panel_height)
img_b = resize_to_height(img_b, target_panel_height)

print(f"Resized A: {img_a.size[0]} x {img_a.size[1]}")
print(f"Resized B: {img_b.size[0]} x {img_b.size[1]}")

# =========================
# create canvas
# =========================
canvas_w = outer_margin * 2 + img_a.width + gap + img_b.width
canvas_h = outer_margin * 2 + target_panel_height

canvas = Image.new("RGBA", (canvas_w, canvas_h), (255, 255, 255, 255))

# paste images
x_a = outer_margin
y_a = outer_margin
x_b = x_a + img_a.width + gap
y_b = outer_margin

canvas.paste(img_a, (x_a, y_a), img_a)
canvas.paste(img_b, (x_b, y_b), img_b)

# =========================
# draw panel letters
# =========================
draw = ImageDraw.Draw(canvas)
font = load_font(label_font_size)

draw.text((x_a + label_x_offset, y_a + label_y_offset), label_a, fill="black", font=font)
draw.text((x_b + label_x_offset, y_b + label_y_offset), label_b, fill="black", font=font)

# save
canvas = canvas.convert("RGB")
canvas.save(out_path, dpi=(600, 600))

print(f"Saved combined figure to: {out_path}")
