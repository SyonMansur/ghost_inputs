# split a long stream vod into 1 video per race, found from the checkered flag next to the lap counter
# set VOD below, then run python races.py -> data/own/<vod>_NN.mp4 (needs ffmpeg)

import subprocess
from pathlib import Path

import cv2
import numpy as np


VOD = "data/vods/my_vod.mp4"
LAP_BOX = (50, 955, 380, 90)  # where the lap counter sits, x y w h (1080p px)
FLAG = cv2.imread("templates/flag.png", cv2.IMREAD_GRAYSCALE)  # the checkered flag icon in it


def flag_scores(path, fps=2):
    # how much the lap counter area looks like it has the flag, 2x a second. ffmpeg does the decoding + cropping,
    # way faster than reading every frame of a 3h vod w/ opencv
    x, y, w, h = LAP_BOX
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf",
                          f"fps={fps},scale=1920:1080,crop={w}:{h}:{x}:{y}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    boxes = np.frombuffer(out, np.uint8).reshape(-1, h, w)
    return np.array([cv2.matchTemplate(box, FLAG, cv2.TM_CCOEFF_NORMED).max() for box in boxes])


def find_races(scores, fps=2, gap=6, min_len=60):
    # a race = the flag showing, allowing gaps up to `gap` s (explosions/items can cover it for a sec).
    # anything shorter than `min_len` s is a menu flicker or a race we only caught part of
    on = np.flatnonzero(np.diff(np.r_[0, (scores > 0.7).astype(int), 0]))
    runs = []
    for a, b in zip(on[::2], on[1::2]):
        if runs and a - runs[-1][1] <= gap * fps:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    return [(a / fps, b / fps) for a, b in runs if (b - a) / fps >= min_len]


if __name__ == "__main__":
    vod = Path(VOD)
    races = find_races(flag_scores(vod))
    Path("data/own").mkdir(parents=True, exist_ok=True)
    for n, (start, end) in enumerate(races, 1):
        # 3s before the hud shows up (the countdown) and 2s after it goes away (the finish)
        out = f"data/own/{vod.stem}_{n:02d}.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{max(start - 3, 0):.2f}", "-i", str(vod),
                        "-t", f"{end - start + 5:.2f}", "-an", "-c:v", "copy", out], check=True)
        print(f"{out}: {int(start // 60)}:{start % 60:04.1f} - {int(end // 60)}:{end % 60:04.1f}")
    print(len(races), "races")
