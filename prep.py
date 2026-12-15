# cache every vid as masked ~30fps frames + kart close-ups + matching labels, so training is fast

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from extract import SKIP


W, H = 384, 216  # full frame size the model sees
# kart close-up in 1080p px, centered on the screen so a flipped crop = crop of the flipped frame
CROP = (640, 400, 1280, 880)
CW, CH = 320, 240  # half res, arms + lean are readable and it's about what a 480p capture has anyway

# hud boxes we black out in every frame (x0, y0, x1, y1 in 1080p px), they'd give the answer away
MASKS = [
    (0, 880, 1920, 1080),  # bottom strip: input display, coins/lap/speed, extra telemetry
    (1500, 0, 1920, 110),  # race timer
    (0, 0, 280, 230),  # item box
    (1560, 640, 1920, 1080),  # corner where some captures have the minimap
]
# extra hud in normal (non time trial) races, only hidden at inference + as an augmentation
RACE_MASKS = [
    (1400, 260, 1920, 900),  # big minimap
    (0, 0, 400, 300),  # 2-slot item box
]


def load_frames(path, extra_masks=()):
    # read at ~30fps (every 2nd frame of a 60fps vid), black out the hud,
    # and keep a small full frame + the kart crop
    cap = cv2.VideoCapture(str(path))
    step = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 30))
    frames, crops, index = [], [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            # bring switch captures (480p/720p) up to 1080p so all the px coords line up
            frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
            for x0, y0, x1, y1 in MASKS + list(extra_masks):
                frame[y0:y1, x0:x1] = 0
            crop = cv2.resize(frame[CROP[1]:CROP[3], CROP[0]:CROP[2]], (CW, CH), interpolation=cv2.INTER_AREA)
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            frames.append(cv2.cvtColor(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            index.append(i)
        i += 1
    return np.stack(frames), np.stack(crops), np.array(index)


def labels_30fps(labels, index):
    # grab the 60fps labels at the frames we kept; r counts as held if it's held in either source frame
    labels = labels.set_index("frame_index")
    after = np.minimum(index + 1, labels.index.max())
    out = pd.DataFrame({
        "pts_s": labels.loc[index, "pts_s"].values,
        "steer": labels.loc[index, "steer"].values,
        "x": labels.loc[index, "x"].values,
        "R": np.maximum(labels.loc[index, "R"].values, labels.loc[after, "R"].values),
    })
    # race = first to last frame w/ a held, so we skip the intro and results screens
    held = np.flatnonzero(labels.loc[index, "A"].values == 1)
    out["race"] = False
    out.loc[held[0]:held[-1], "race"] = True
    return out


def cache(path):
    folder = Path("data/frames") / path.stem
    folder.mkdir(parents=True, exist_ok=True)
    frames, crops, index = load_frames(path)
    np.save(folder / "frames.npy", frames)
    np.save(folder / "crops.npy", crops)
    labels_30fps(pd.read_parquet(f"data/labels/{path.stem}.parquet"), index).to_parquet(folder / "labels.parquet")
    return path.stem


def cache_own(path):
    # 1 of your own races (no input display), hand labeled in a csv next to it w/ the same name:
    # button,start,end per row (s). only r is used for training, there are no stick labels so steer = -1 (unknown)
    labels = pd.read_csv(path.with_suffix(".csv"))
    frames, crops, index = load_frames(path, RACE_MASKS)  # normal races, so hide the minimap etc. too
    times = index / cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS)
    R = np.zeros(len(times), int)
    for start, end in labels.loc[labels.button == "R", ["start", "end"]].values:
        R[(times >= start) & (times < end)] = 1
    folder = Path("data/frames_own") / path.stem
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "frames.npy", frames)
    np.save(folder / "crops.npy", crops)
    pd.DataFrame({
        "pts_s": times, "steer": -1, "x": np.nan, "R": R,
        # race = first to last labeled press, so the countdown and results screen are skipped
        "race": (times >= labels.start.min()) & (times <= labels.end.max()),
    }).to_parquet(folder / "labels.parquet")
    return path.stem


if __name__ == "__main__":
    videos = [p for p in sorted(Path("data/raw").glob("*.webm")) if p.stem not in SKIP]
    with ProcessPoolExecutor(len(videos)) as pool:
        for name in pool.map(cache, videos):
            print("done", name)
    # your own labeled races, if there are any (data/own/<race>.mp4 + data/own/<race>.csv)
    own = sorted(Path("data/own").glob("*.mp4"))
    if own:
        with ProcessPoolExecutor(len(own)) as pool:
            for name in pool.map(cache_own, own):
                print("done", name)
