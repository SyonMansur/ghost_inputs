# read the creator's input display (stick dots, the + and the a/r icons) into per-frame labels

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# 2 vids use a bar-style display instead of the stick circle, so we skip them
SKIP = {"fe7lMZETjZM", "_acwyyCETyc"}

# where the overlay is, in 1080p px (same spot in every vid)
CX, CY = 960, 1000  # center of the stick circle
ROI = (890, 925, 1030, 1075)  # box around the circle (x0, y0, x1, y1)
RING = (40, 57)  # radii every dot covers: the inner dark disc + the grey ring
PLUS = (940, 980, 40, 40)  # the + that shows up when the stick is centered (x, y, w, h)
ICONS = {"A": (1053, 1037, 31, 31), "R": (1085, 1038, 30, 28)}

# hsv ranges for the 2 dot colors (we don't know what the color means, the position is what matters)
ORANGE = ((8, 150, 170), (25, 255, 255))
CYAN = ((75, 120, 150), (100, 255, 255))



def find_dots(hsv, color):
    # unwrap the circle into rows of angles, and only look at radii the dots always cover,
    # so orange/cyan stuff in the background (outside the circle) can't fool us
    polar = cv2.warpPolar(hsv, (RING[1], 360), (CX - ROI[0], CY - ROI[1]), RING[1], cv2.WARP_POLAR_LINEAR)
    on = (cv2.inRange(polar[:, RING[0]:], *color) > 0).mean(1) > 0.5
    if on.all() or not on.any():
        return []
    # roll so we start on an empty angle, then find each run of dot-colored angles
    start = np.argmin(on)
    edges = np.flatnonzero(np.diff(np.r_[0, np.roll(on, -start).astype(int), 0]))
    # (center angle, width) of runs wide enough to be a dot, 1 dot is ~26 deg
    return [(((a + b - 1) / 2 + start) % 360, b - a) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 10]


def stick_x(dots):
    # stick x in [-1, 1] is the cos of the dots' angle (0 deg = right, 90 = down)
    cos = [np.cos(np.radians(angle)) for angle, _ in dots]
    # usual case: 2 dots mirrored above/below the middle
    if len(dots) == 2 and abs(cos[0] - cos[1]) < 0.1 and max(w for _, w in dots) < 45:
        return (cos[0] + cos[1]) / 2
    # at full tilt the 2 dots merge into 1 blob on the side
    if len(dots) == 1 and dots[0][1] < 65 and abs(np.sin(np.radians(dots[0][0]))) < 0.25:
        return cos[0]
    return np.nan


def load_templates():
    # cut the +, a and r glyphs out of a frame where all 3 are showing (mario kart stadium, 10s in)
    cap = cv2.VideoCapture("data/raw/-VtsHNKG9FU.webm")
    cap.set(cv2.CAP_PROP_POS_MSEC, 10000)
    frame = cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY)
    return {name: frame[y:y + h, x:x + w] for name, (x, y, w, h) in {"plus": PLUS, **ICONS}.items()}


def match(frame, box, template, pad=4):
    # best normalized correlation of a glyph template around where it should be
    x, y, w, h = box
    patch = cv2.cvtColor(frame[y - pad:y + h + pad, x - pad:x + w + pad], cv2.COLOR_BGR2GRAY)
    return cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED).max()


def extract(path):
    templates = load_templates()
    cap = cv2.VideoCapture(str(path))
    rows = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(frame[ROI[1]:ROI[3], ROI[0]:ROI[2]], cv2.COLOR_BGR2HSV)
        rows.append({
            "frame_index": len(rows),
            "pts_s": cap.get(cv2.CAP_PROP_POS_MSEC) / 1000,  # container timestamp, not index / fps
            "orange_x": stick_x(find_dots(hsv, ORANGE)),
            "cyan_x": stick_x(find_dots(hsv, CYAN)),
            "plus_score": match(frame, PLUS, templates["plus"]),
            "A_score": match(frame, ICONS["A"], templates["A"]),
            "R_score": match(frame, ICONS["R"], templates["R"]),
        })
    labels = pd.DataFrame(rows)
    # x is only known if exactly 1 color gave a clean reading, otherwise it stays nan (unknown)
    orange, cyan = labels.orange_x, labels.cyan_x
    labels["x"] = orange.fillna(cyan).where(orange.isna() | cyan.isna())
    labels.loc[labels.plus_score > 0.6, "x"] = 0.0  # the + means centered for sure
    # steer: -1 unknown, 0 left, 1 neutral (|x| < 0.3), 2 right
    labels["steer"] = np.select([labels.x.isna(), labels.x < -0.3, labels.x > 0.3], [-1, 0, 2], 1)
    labels["R"] = (labels.R_score > 0.6).astype(int)
    labels["A"] = (labels.A_score > 0.6).astype(int)
    labels.to_parquet(f"data/labels/{path.stem}.parquet")
    return path.stem


if __name__ == "__main__":
    Path("data/labels").mkdir(parents=True, exist_ok=True)
    videos = [p for p in sorted(Path("data/raw").glob("*.webm")) if p.stem not in SKIP]
    # 1 process per vid, each one takes a min or 2
    with ProcessPoolExecutor(len(videos)) as pool:
        for name in pool.map(extract, videos):
            print("done", name)
