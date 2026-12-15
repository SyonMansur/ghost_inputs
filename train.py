# set SETTINGS below, then run python train.py (needs the cache from prep.py)

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model import GhostNet
from prep import H, RACE_MASKS, W


SETTINGS = {
    "name": "final_crop",  # saves to runs/<name>/
    "crop": True,  # add the kart close-up stream (helps a lot for characters it has seen)
    "all_tracks": True,  # True = train on everything (demo model), False = hold out VAL and report accuracy
    "steps": 4000,
    "batch_size": 16,
    "window": 32,  # frames per window, ~1s at 30fps
    "lr": 3e-4,
    "eval_every": 500,  # steps between held-out checks (VAL when all_tracks is False, and own_test)
    # fine-tuning on your own gameplay: start from a trained model + mix in your hand labeled races (see prep.py).
    # they only have r labels, the stick still comes from the creator runs. use a lower lr for this, like 1e-4
    "init": None,  # e.g. "runs/final_crop/model.pt"
    "own_races": [],  # e.g. ["race_02", "race_05"], from data/frames_own/
    "own_test": [],  # your own races held out, to report r acc on your gameplay
    "own_fraction": 0.5,  # share of each batch from your own races
}

# held-out tracks (video id: track (character)). dry bowser never shows up in the training runs
VAL = {
    "-VtsHNKG9FU": "mario kart stadium (dry bowser)",
    "Nk5b1l35JjI": "mute city (waluigi)",
    "QBh79h-v1N8": "gba cheese land (baby daisy)",
}


def load(videos, crop, root="data/frames"):
    # everything fits in ram (~40gb for all 25 tracks w/ crops)
    data = []
    for video in videos:
        folder = Path(root) / video
        labels = pd.read_parquet(folder / "labels.parquet")
        frames = torch.from_numpy(np.load(folder / "frames.npy"))
        crops = torch.from_numpy(np.load(folder / "crops.npy")) if crop else None
        data.append((frames, crops, labels))
    return data


def windows(data, length, stride):
    # (video, start) for every window inside the race. start >= 1 so there's a frame before it for the diff
    out = []
    for v, (_, _, labels) in enumerate(data):
        race = np.flatnonzero(labels.race.values)
        out += [(v, s) for s in range(max(race[0], 1), race[-1] - length + 1, stride)]
    return out


def get_batch(data, wins, length):
    frames, crops, targets = [], [], []
    for v, s in wins:
        video_frames, video_crops, labels = data[v]
        frames.append(video_frames[s - 1:s + length])
        if video_crops is not None:
            crops.append(video_crops[s - 1:s + length])
        targets.append(labels.iloc[s:s + length])
    frames = torch.stack(frames).cuda(non_blocking=True)
    crops = torch.stack(crops).cuda(non_blocking=True) if crops else None
    steer = torch.tensor(np.stack([t.steer.values for t in targets])).cuda()
    x = torch.tensor(np.stack([t.x.fillna(0).values for t in targets]), dtype=torch.float32).cuda()
    R = torch.tensor(np.stack([t.R.values for t in targets]), dtype=torch.float32).cuda()
    return frames, crops, steer, x, R


def race_boxes():
    # 1 = keep, 0 = where the minimap/big item box go in normal races (at model res)
    keep = torch.ones(H, W, 1, dtype=torch.uint8)
    for x0, y0, x1, y1 in RACE_MASKS:
        keep[int(y0 * H / 1080):round(y1 * H / 1080), int(x0 * W / 1920):round(x1 * W / 1920)] = 0
    return keep


RACE = race_boxes()


def jitter(images, scale):
    # random crop + resize back, 1 per window (same for all its frames)
    batch, _, h, w = images.shape[:4]
    out = []
    for b in range(batch):
        s = np.random.uniform(scale, 1)
        ch, cw = int(h * s), int(w * s)
        y, x = np.random.randint(0, h - ch + 1), np.random.randint(0, w - cw + 1)
        crop = images[b, :, y:y + ch, x:x + cw].permute(0, 3, 1, 2)
        out.append(F.interpolate(crop, (h, w), mode="bilinear", align_corners=False).permute(0, 2, 3, 1))
    return torch.stack(out)


def augment(frames, crops, steer, x):
    batch = len(frames)
    # mirror half the windows left/right and swap left <-> right in the labels to match
    flip = (torch.rand(batch, device="cuda") < 0.5).view(-1, 1, 1, 1, 1)
    frames = torch.where(flip, frames.flip(3), frames)
    if crops is not None:
        crops = torch.where(flip, crops.flip(3), crops)
    steer = torch.where(flip.view(-1, 1) & (steer >= 0), 2 - steer, steer)
    x = torch.where(flip.view(-1, 1), -x, x)
    # black out the race hud on half the windows (after the flip, so it's on the right like in real races)
    race = (torch.rand(batch, device="cuda") < 0.5).view(-1, 1, 1, 1, 1)
    frames = torch.where(race, frames * RACE.cuda(), frames)
    # small random crops + brightness/contrast, same gain/offset for a frame and its kart crop
    gain = 1 + 0.25 * (torch.rand(batch, 1, 1, 1, 1, device="cuda") - 0.5)
    offset = 20 * (torch.rand(batch, 1, 1, 1, 1, device="cuda") - 0.5)
    frames = (jitter(frames.float(), 0.85) * gain + offset).clamp(0, 255).to(torch.uint8)
    if crops is not None:
        crops = (jitter(crops.float(), 0.9) * gain + offset).clamp(0, 255).to(torch.uint8)
    return frames, crops, steer, x


def loss_fn(outputs, steer, x, R):
    steer_logits, x_pred, R_logits = outputs
    known = steer >= 0  # frames where the display couldn't be read don't count for steering
    return (F.cross_entropy(steer_logits[known], steer[known])
            + F.smooth_l1_loss(x_pred[known], x[known])
            + F.binary_cross_entropy_with_logits(R_logits, R))


@torch.no_grad()
def evaluate(model, data, length, names=()):
    model.eval()
    steer_pred, steer_true, R_pred, R_true = [], [], [], []
    wins = windows(data, length, length)  # non-overlapping windows over every val race
    track = np.repeat([v for v, _ in wins], length)  # which val video each frame is from
    for k in range(0, len(wins), 16):
        frames, crops, steer, x, R = get_batch(data, wins[k:k + 16], length)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            steer_logits, _, R_logits = model(frames, crops)
        steer_pred.append(steer_logits.argmax(-1).flatten().cpu().numpy())
        steer_true.append(steer.flatten().cpu().numpy())
        R_pred.append((R_logits > 0).flatten().cpu().numpy())
        R_true.append(R.flatten().cpu().numpy() > 0.5)
    model.train()
    steer_pred, steer_true = np.concatenate(steer_pred), np.concatenate(steer_true)
    R_pred, R_true = np.concatenate(R_pred), np.concatenate(R_true)
    known = steer_true >= 0  # your own races have no stick labels, so those only get r scores
    results = {"R_acc": (R_pred == R_true).mean(), "R_majority": max(R_true.mean(), 1 - R_true.mean())}
    if known.any():
        results["steer_acc"] = (steer_pred == steer_true)[known].mean()
        results["steer_majority"] = np.bincount(steer_true[known]).max() / known.sum()  # always guess the most common
    # same per held-out track, the overall number hides a lot (it depends on the track + character)
    for v, name in enumerate(names):
        here = track == v
        results[f"R_acc {name}"] = (R_pred == R_true)[here].mean()
        if (here & known).any():
            results[f"steer_acc {name}"] = (steer_pred == steer_true)[here & known].mean()
    return {k: round(float(v), 4) for k, v in results.items()}


def main():
    s = SETTINGS
    torch.manual_seed(0)
    np.random.seed(0)
    videos = sorted(p.name for p in Path("data/frames").iterdir())
    train = load(videos if s["all_tracks"] else [v for v in videos if v not in VAL], s["crop"])
    val = [] if s["all_tracks"] else load(list(VAL), s["crop"])
    own = load(s["own_races"], s["crop"], "data/frames_own")
    own_test = load(s["own_test"], s["crop"], "data/frames_own")
    wins = windows(train, s["window"], 4)  # a window starting every 4 frames
    # your own races go after the creator runs in 1 list, so their windows point past the creator vids
    own_wins = [(v + len(train), start) for v, start in windows(own, s["window"], 2)]
    train += own
    n_own = int(s["batch_size"] * s["own_fraction"]) if own else 0
    print(f"{len(train)} train vids, {len(wins)} + {len(own_wins)} own windows, {len(val) + len(own_test)} held-out vids")

    model = GhostNet(s["crop"]).cuda().to(memory_format=torch.channels_last)
    if s["init"]:
        model.load_state_dict(torch.load(s["init"]))
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, s["lr"], total_steps=s["steps"], pct_start=0.05)
    run = Path("runs") / s["name"]
    run.mkdir(parents=True, exist_ok=True)
    json.dump(s, open(run / "config.json", "w"), indent=1)

    log, best, start = [], -1, time.time()
    for step in range(1, s["steps"] + 1):
        batch = [wins[i] for i in np.random.randint(len(wins), size=s["batch_size"] - n_own)]
        batch += [own_wins[i] for i in np.random.randint(len(own_wins), size=n_own)] if n_own else []
        frames, crops, steer, x, R = get_batch(train, batch, s["window"])
        frames, crops, steer, x = augment(frames, crops, steer, x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(frames, crops), steer, x, R)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.3f} ({time.time() - start:.0f}s)", flush=True)
        if (val or own_test) and (step % s["eval_every"] == 0 or step == s["steps"]):
            log.append({"step": step})
            if val:
                log[-1].update(evaluate(model, val, s["window"], list(VAL.values())))
            if own_test:
                log[-1].update({f"own {k}": v for k, v in evaluate(model, own_test, s["window"], s["own_test"]).items()})
            print(log[-1], flush=True)
            json.dump(log, open(run / "metrics.json", "w"), indent=1)
            # held-out acc jumps around a few % between checks, so keep the best checkpoint instead of the last one
            score = np.mean([log[-1][k] for k in ("steer_acc", "R_acc", "own R_acc") if k in log[-1]])
            if score > best:
                best = score
                torch.save(model.state_dict(), run / "model.pt")
                print(f"saved best so far (step {step})", flush=True)
    if not (val or own_test):
        torch.save(model.state_dict(), run / "model.pt")


if __name__ == "__main__":
    main()
