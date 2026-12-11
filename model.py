# the model: resnet-18 on every frame (+ optionally the kart close-up), then a gru over time

import torch
import torchvision
from torch import nn

from prep import H, MASKS, W


def hud_mask():
    # 1 = keep, 0 = black. each hud box gets blacked out along w/ its mirror image,
    # so flipping a frame left/right (augmentation) never moves a black box
    mask = torch.ones(H, W)
    for x0, y0, x1, y1 in MASKS:
        a, b, c, d = int(x0 * W / 1920), int(y0 * H / 1080), round(x1 * W / 1920), round(y1 * H / 1080)
        mask[b:d, a:c] = 0
        mask[b:d, W - c:W - a] = 0
    return mask


def resnet18():
    # imagenet resnet-18 that takes 6 channels: the frame + its diff from the previous frame (motion)
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    weight = net.conv1.weight.data
    net.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
    net.conv1.weight.data = torch.cat([weight, weight * 0.5], 1)  # reuse the rgb filters for the diff
    net.fc = nn.Identity()  # we just want the 512-d features
    return net


class GhostNet(nn.Module):
    def __init__(self, crop=False, hidden=256):
        super().__init__()
        self.enc = resnet18()
        self.enc_crop = resnet18() if crop else None
        # bidirectional so each frame's guess can also use what happens right after it
        self.gru = nn.GRU(512 * (2 if crop else 1), hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.2)
        # 1 head per target: stick class (l/n/r), analog stick x (extra signal), r held
        self.steer = nn.Linear(2 * hidden, 3)
        self.x = nn.Linear(2 * hidden, 1)
        self.R = nn.Linear(2 * hidden, 1)
        self.register_buffer("mask", hud_mask().view(1, 1, H, W))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def encode(self, net, frames, mask=None):
        # frames: uint8 (batch, steps + 1, h, w, 3), the extra 1st frame is only there for the diff
        batch, steps = frames.shape[:2]
        frames = frames.permute(0, 1, 4, 2, 3).float() / 255
        if mask is not None:
            frames = frames * mask
        now = frames[:, 1:].flatten(0, 1)
        diff = (frames[:, 1:] - frames[:, :-1]).flatten(0, 1)
        # imagenet normalization for the frame, and scale the diff up a bit since it's mostly ~0
        x = torch.cat([(now - self.mean) / self.std, diff * 4], 1).contiguous(memory_format=torch.channels_last)
        return net(x).view(batch, steps - 1, -1)

    def forward(self, frames, crops=None):
        feats = self.encode(self.enc, frames, self.mask.unsqueeze(1))
        if self.enc_crop is not None:
            feats = torch.cat([feats, self.encode(self.enc_crop, crops)], -1)
        h, _ = self.gru(feats)
        return self.steer(h), self.x(h).squeeze(-1), self.R(h).squeeze(-1)
