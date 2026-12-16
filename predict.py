# run a trained model on a gameplay clip, saves per-frame probs + smoothed inputs to outputs/<clip>_pred.csv

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from model import GhostNet
from prep import RACE_MASKS, load_frames


CLIP = "data/syon/my_clip.mov"
# which model:
#  final_own = final_crop fine-tuned on my own labeled races (train.py w/ init + own_races), best on my gameplay
#  final_crop for characters in the creator runs (baby daisy, waluigi, roy, ...), final_full for anyone else
RUN = "runs/final_own"
RACE = True  # True for normal races (also hides the minimap + big item box), False for time trials
# nvidia gpu, else apple silicon (a mac), else the cpu (works, just slower)
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# main item slot (1080p px): a disc of radius 70 around (255, 180), read from inside this box
SLOT = (155, 80, 355, 280)
yy, xx = np.mgrid[SLOT[1]:SLOT[3], SLOT[0]:SLOT[2]]
SLOT_DISC = (xx - 255) ** 2 + (yy - 180) ** 2 < 70 ** 2


def load_model(run):
    crop = json.load(open(Path(run) / "config.json"))["crop"]
    model = GhostNet(bool(crop)).to(DEVICE).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(Path(run) / "model.pt", map_location=DEVICE))  # trained on a cuda gpu
    return model.eval()


@torch.no_grad()
def predict(model, frames, crops, length=32):
    # slide ~1s windows along the clip w/ 50% overlap and avg each frame's probs over the windows that cover it
    n = len(frames)
    frames, crops = torch.from_numpy(frames), torch.from_numpy(crops)
    sums, counts = torch.zeros(n, 4), torch.zeros(n, 1)
    for s in list(range(1, n - length, length // 2)) + [n - length]:
        window_crops = crops[s - 1:s + length][None].to(DEVICE) if model.enc_crop is not None else None
        # half precision only on nvidia, the mac + cpu run in full precision
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            steer, _, R = model(frames[s - 1:s + length][None].to(DEVICE), window_crops)
        sums[s:s + length] += torch.cat([steer[0].float().softmax(-1), R[0].float().sigmoid()[:, None]], 1).cpu()
        counts[s:s + length] += 1
    probs = (sums / counts.clamp(min=1)).numpy()
    probs[0] = probs[1]  # the 1st frame has no previous frame for the diff
    return pd.DataFrame(probs, columns=["p_left", "p_neutral", "p_right", "p_R"])


def smooth(values, width):
    # centered moving avg over time, edges padded
    padded = np.pad(values, [(width // 2, width // 2)] + [(0, 0)] * (values.ndim - 1), mode="edge")
    return np.mean([padded[i:i + len(values)] for i in range(width)], 0)


def steer_class(pred):
    # smooth the probs over ~0.25s and only switch when the new class wins by 0.15.
    # raw argmax switches ~1.6x as often as real inputs do, this keeps acc the same w/o the flicker
    probs = smooth(pred[["p_left", "p_neutral", "p_right"]].values, 7)
    out, current = [], probs[0].argmax()
    for p in probs:
        if p.max() > p[current] + 0.15:
            current = p.argmax()
        out.append(current)
    return np.array(out)


def r_held(pred):
    # same idea for r: smooth a bit, then press above 0.6 and release below 0.4
    probs = smooth(pred.p_R.values, 5)
    out, held = [], probs[0] > 0.5
    for p in probs:
        held = p > 0.4 if held else p > 0.6
        out.append(held)
    return np.array(out)


def item_uses(path):
    # l pressed or not for each frame we predict on (same ~30fps sampling as load_frames).
    # not from the model: the item slot gives it away directly. when an item gets used its icon flashes white
    # for 1-3 frames (a bright track behind an empty slot ramps up slowly or stays white instead)
    cap = cv2.VideoCapture(str(path))
    step = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 30))
    white, thumbs, i = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            slot = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)[SLOT[1]:SLOT[3], SLOT[0]:SLOT[2]]
            hsv = cv2.cvtColor(slot, cv2.COLOR_BGR2HSV)
            white.append(((hsv[..., 2] > 215) & (hsv[..., 1] < 50))[SLOT_DISC].mean())
            thumbs.append(cv2.resize(slot, (40, 40), interpolation=cv2.INTER_AREA).astype(np.float32))
        i += 1
    white = np.array(white)
    change = np.r_[0, np.abs(np.diff(np.stack(thumbs), axis=0)).mean((1, 2, 3))]
    calm = white < 0.45  # the use flashes themselves don't count as the slot cycling
    pressed = np.zeros(len(white), int)
    last = -99
    for k in range(1, len(white) - 5):
        # the roulette after an item box also flashes when it lands, so skip flashes right after the slot was cycling
        spinning = ((change[max(k - 12, 1):k] > 20) & calm[max(k - 12, 1):k] & calm[max(k - 13, 0):k - 1]).sum() >= 3
        if white[k] > 0.7 and white[k - 1] < 0.45 and white[k + 1:k + 6].min() < 0.7 and not spinning and k - last > 9:
            pressed[k:k + 5] = 1  # mark it as a ~0.15s tap
            last = k
    return pressed


def back_cam(path):
    # x held or not for each frame we predict on (same ~30fps sampling as load_frames).
    # the back cam is a hard cut to the front of the kart, then a cut back to almost the same view
    cap = cv2.VideoCapture(str(path))
    step = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 30))
    views, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            # small grayscale view of the track, hud cropped out
            frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)[120:900, 300:1620]
            views.append(cv2.cvtColor(cv2.resize(frame, (132, 78), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
        i += 1
    views = np.stack(views).astype(np.float32)
    cut = np.r_[0, np.abs(np.diff(views, axis=0)).mean((1, 2))]
    # a cut = a jump much bigger than the usual frame to frame change around it
    # (captures repeat some frames, those 0 diffs are left out of the baseline)
    spikes = []
    for k in range(1, len(cut)):
        window = cut[max(k - 15, 0):k + 16]
        if cut[k] > 1.6 * np.median(window[window > 0]) + 8:
            spikes.append(k)
    # pair a cut in w/ a cut out, shortest pairs first so a stray cut (like an item box flash) can't stretch a
    # quick tap into a long hold. at most 1s apart (longer "pairs" were tunnels), similar size, and the view
    # after the cut out has to be closer to the view before the cut in than the frames in between are
    diff = lambda a, b: np.abs(views[a] - views[b]).mean()
    taps = []
    for _, a, b in sorted((b - a, a, b) for j, a in enumerate(spikes) for b in spikes[j + 1:] if 1 < b - a <= 30):
        if any(a <= y and b >= x for x, y in taps):
            continue
        if 0.5 < cut[a] / cut[b] < 2 and diff(a - 1, b) < 0.9 * diff(a - 1, (a + b) // 2):
            taps.append((a, b))
    held = np.zeros(len(views), int)
    for a, b in taps:
        held[a:b] = 1
    return held


if __name__ == "__main__":
    frames, crops, _ = load_frames(CLIP, RACE_MASKS if RACE else ())
    pred = predict(load_model(RUN), frames, crops)
    # readable columns next to the raw probs: which way the stick is held, and whether r is held
    pred["steer"] = np.array(["left", "neutral", "right"])[steer_class(pred)]
    pred["R_held"] = r_held(pred).astype(int)
    pred["L_pressed"] = item_uses(CLIP)
    pred["X_held"] = back_cam(CLIP)
    Path("outputs").mkdir(exist_ok=True)
    pred.to_csv(f"outputs/{Path(CLIP).stem}_pred.csv", index=False)
    print("saved", len(pred), "frames")
