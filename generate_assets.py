"""
Generates a small starter set of transparent-background glasses PNGs
so the try-on app works out-of-the-box. Replace these with real
product cutout PNGs later for a more realistic look.
"""

from PIL import Image, ImageDraw
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "assets", "glasses")
os.makedirs(OUT_DIR, exist_ok=True)

CANVAS_W, CANVAS_H = 600, 220
FRAME_COLOR_DEFAULT = (25, 25, 25, 255)


def new_canvas():
    return Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))


def save(img, name):
    path = os.path.join(OUT_DIR, name)
    img.save(path, "PNG")
    print("Saved:", path)


def draw_round(color=FRAME_COLOR_DEFAULT, thickness=10):
    img = new_canvas()
    d = ImageDraw.Draw(img)
    r = 85
    cy = CANVAS_H // 2
    left_cx = 150
    right_cx = CANVAS_W - 150
    for cx in (left_cx, right_cx):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=thickness)
    d.line([(left_cx + r - 8, cy - 10), (right_cx - r + 8, cy - 10)], fill=color, width=thickness)
    d.line([(left_cx - r, cy), (left_cx - r - 40, cy - 15)], fill=color, width=thickness - 2)
    d.line([(right_cx + r, cy), (right_cx + r + 40, cy - 15)], fill=color, width=thickness - 2)
    save(img, "round.png")


def draw_wayfarer(color=FRAME_COLOR_DEFAULT):
    img = new_canvas()
    d = ImageDraw.Draw(img)
    cy = CANVAS_H // 2
    w, h = 160, 100
    left_cx = 150
    right_cx = CANVAS_W - 150
    for cx in (left_cx, right_cx):
        box = [cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2]
        d.rounded_rectangle(box, radius=18, outline=color, width=12)
    d.line([(left_cx + w // 2 - 6, cy - 25), (right_cx - w // 2 + 6, cy - 25)], fill=color, width=12)
    d.line([(left_cx - w // 2, cy), (left_cx - w // 2 - 40, cy - 15)], fill=color, width=10)
    d.line([(right_cx + w // 2, cy), (right_cx + w // 2 + 40, cy - 15)], fill=color, width=10)
    save(img, "wayfarer.png")


def draw_cat_eye(color=(120, 30, 30, 255)):
    img = new_canvas()
    d = ImageDraw.Draw(img)
    cy = CANVAS_H // 2
    left_cx = 150
    right_cx = CANVAS_W - 150
    for cx, flip in ((left_cx, 1), (right_cx, -1)):
        pts = [
            (cx - 90 * flip, cy + 40),
            (cx - 95 * flip, cy - 10),
            (cx - 40 * flip, cy - 55),
            (cx + 70 * flip, cy - 35),
            (cx + 85 * flip, cy + 20),
            (cx + 30 * flip, cy + 45),
        ]
        d.polygon(pts, outline=color, width=10)
    d.line([(left_cx + 60, cy - 30), (right_cx - 60, cy - 30)], fill=color, width=10)
    save(img, "cat_eye.png")


def draw_aviator(color=(180, 150, 40, 255)):
    img = new_canvas()
    d = ImageDraw.Draw(img)
    cy = CANVAS_H // 2 + 5
    left_cx = 150
    right_cx = CANVAS_W - 150
    for cx in (left_cx, right_cx):
        d.pieslice([cx - 95, cy - 90, cx + 95, cy + 40], 180, 360, outline=color, width=10)
        d.line([(cx - 95, cy - 25), (cx - 95, cy + 20)], fill=color, width=10)
        d.line([(cx + 95, cy - 25), (cx + 95, cy + 20)], fill=color, width=10)
        d.arc([cx - 95, cy - 30, cx + 95, cy + 70], 0, 180, fill=color, width=10)
    d.line([(left_cx + 90, cy - 55), (right_cx - 90, cy - 55)], fill=color, width=10)
    save(img, "aviator.png")


if __name__ == "__main__":
    draw_round()
    draw_wayfarer()
    draw_cat_eye()
    draw_aviator()
    print("Done. Generated", len(os.listdir(OUT_DIR)), "glasses assets.")