# run a trained model on a gameplay clip, saves per-frame probs to outputs/<clip>_pred.csv

import json
from pathlib import Path

import pandas as pd
import torch

from model import GhostNet
from prep import RACE_MASKS, load_frames


CLIP = "data/syon/my_clip.mov"
# final_crop for characters in the training data (baby daisy, waluigi, roy, ...), final_full for others
RUN = "runs/final_crop"
RACE = False  # True for normal races (also hides the minimap + big item box), False for time trials


def load_model(run):
    crop = json.load(open(Path(run) / "config.json"))["crop"]
    model = GhostNet(bool(crop)).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(Path(run) / "model.pt"))
    return model.eval()


@torch.no_grad()
def predict(model, frames, crops, length=32):
    # slide ~1s windows along the clip w/ 50% overlap and avg each frame's probs over the windows that cover it
    n = len(frames)
    frames, crops = torch.from_numpy(frames), torch.from_numpy(crops)
    sums, counts = torch.zeros(n, 4), torch.zeros(n, 1)
    for s in list(range(1, n - length, length // 2)) + [n - length]:
        window_crops = crops[s - 1:s + length][None].cuda() if model.enc_crop is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            steer, _, R = model(frames[s - 1:s + length][None].cuda(), window_crops)
        sums[s:s + length] += torch.cat([steer[0].float().softmax(-1), R[0].float().sigmoid()[:, None]], 1).cpu()
        counts[s:s + length] += 1
    probs = (sums / counts.clamp(min=1)).numpy()
    probs[0] = probs[1]  # the 1st frame has no previous frame for the diff
    return pd.DataFrame(probs, columns=["p_left", "p_neutral", "p_right", "p_R"])


if __name__ == "__main__":
    frames, crops, _ = load_frames(CLIP, RACE_MASKS if RACE else ())
    pred = predict(load_model(RUN), frames, crops)
    Path("outputs").mkdir(exist_ok=True)
    pred.to_csv(f"outputs/{Path(CLIP).stem}_pred.csv", index=False)
    print("saved", len(pred), "frames")
