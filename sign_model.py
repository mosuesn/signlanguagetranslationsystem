"""
sign_model.py - shared by train.py and the live translator.

Turns raw clips (frames x 177 numbers, from record.py / extract_video.py) into the
numbers the network sees, and defines the network itself. Training and translating
must use this same file, otherwise the model gets different numbers than it learned from.

Raw frame layout (177 numbers = 59 points x (x, y, z)):
    points  0-20  left hand      (all zeros if not seen)
    points 21-41  right hand     (all zeros if not seen)
    points 42-58  pose 0-16      (nose, eyes, ears, mouth, shoulders, elbows, wrists)

Per frame the model gets 306 numbers:
    177  every point relative to YOUR BODY: centred between the shoulders and measured
         in shoulder widths, so it doesn't matter where you stand or how far away you are
    126  the SHAPE of each hand: points relative to its wrist, measured in hand sizes,
         so the hand shape is recognised wherever the hand is
      3  1/0 flags: left hand seen, right hand seen, body seen
"""

import numpy as np
import torch
from torch import nn

FRAMES = 60                 # must match FRAMES_PER_CLIP in record.py
N_HAND, N_POSE = 21, 17
N_POINTS = 2 * N_HAND + N_POSE          # 59
RAW_SIZE = N_POINTS * 3                 # 177
LEFT, RIGHT, POSE = slice(0, 21), slice(21, 42), slice(42, 59)
ASPECT = 640 / 480          # MediaPipe x is in picture widths, y in heights; this makes them equal units
L_SHOULDER, R_SHOULDER = 42 + 11, 42 + 12   # pose landmarks 11 and 12
WRIST, MIDDLE_KNUCKLE = 0, 9                # hand landmarks
N_FEATURES = RAW_SIZE + 2 * N_HAND * 3 + 3  # 306


# ---------------------------------------------------------------- preprocessing

def fit_length(clip, frames=FRAMES):
    """Make a clip exactly `frames` long: centre it and repeat the first/last frame
    (like holding still), or cut equally from both ends if it is too long."""
    t = len(clip)
    if t > frames:
        start = (t - frames) // 2
        return clip[start:start + frames]
    if t < frames:
        before = (frames - t) // 2
        after = frames - t - before
        return np.concatenate([np.repeat(clip[:1], before, 0), clip, np.repeat(clip[-1:], after, 0)])
    return clip


def split_points(clip):
    """(T, 177) raw numbers -> points (T, 59, 3) with x and y in the same unit,
    and present (T, 3) booleans: left hand, right hand, body seen in that frame."""
    pts = np.asarray(clip, np.float32).reshape(len(clip), N_POINTS, 3).copy()
    present = np.stack([np.abs(pts[:, part]).sum(axis=(1, 2)) > 0 for part in (LEFT, RIGHT, POSE)], axis=1)
    pts[..., 0] *= ASPECT
    return pts, present


def zero_missing(pts, present):
    """Parts that weren't seen stay exactly zero (the flags tell the model they're missing)."""
    for k, part in enumerate((LEFT, RIGHT, POSE)):
        pts[~present[:, k], part] = 0
    return pts


def body_frame(pts, present):
    """Centre (between the shoulders) and size (shoulder width) of the body for the clip.
    Uses the median over frames so one bad detection doesn't move everything."""
    seen = present[:, 2]
    if seen.any():
        left, right = pts[seen, L_SHOULDER], pts[seen, R_SHOULDER]
        centre = np.median((left + right) / 2, axis=0)
        width = float(np.median(np.linalg.norm((left - right)[:, :2], axis=1)))
        if width > 1e-3:
            return np.array([centre[0], centre[1], 0], np.float32), width
    # body never seen: assume the person is in the middle of the picture
    return np.array([0.5 * ASPECT, 0.5, 0], np.float32), 0.4


def normalize_points(pts, present):
    """Express every point relative to the body (centre = between shoulders, 1 = shoulder width)."""
    centre, width = body_frame(pts, present)
    return zero_missing((pts - centre) / width, present)


def make_features(pts, present):
    """Normalised points (T, 59, 3) + present (T, 3) -> model input (T, 306)."""
    t = len(pts)
    parts = [pts.reshape(t, -1)]
    for part, k in ((LEFT, 0), (RIGHT, 1)):
        hand = pts[:, part]
        rel = hand - hand[:, WRIST:WRIST + 1]
        size = np.linalg.norm(rel[:, MIDDLE_KNUCKLE, :2], axis=1)[:, None, None]
        shape = np.where(size > 1e-6, rel / np.maximum(size, 1e-6), 0)
        shape[~present[:, k]] = 0
        parts.append(shape.reshape(t, -1))
    parts.append(present.astype(np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)


def prepare_points(clip):
    """Raw clip -> (normalised points, present), fitted to FRAMES. Augmentation works on these."""
    pts, present = split_points(fit_length(np.asarray(clip, np.float32)))
    return normalize_points(pts, present), present


def preprocess(clip):
    """Raw clip (any number of frames x 177) -> model input (FRAMES, 306)."""
    return make_features(*prepare_points(clip))


# ---------------------------------------------------------------- the network

class SignModel(nn.Module):
    """Small sequence classifier: per-frame layer -> temporal convolutions -> bidirectional GRU
    -> average + max over time -> one score per word."""

    def __init__(self, n_features=N_FEATURES, n_classes=2, hidden=128, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(n_features), nn.Linear(n_features, hidden), nn.GELU(),
                                 nn.Dropout(dropout))
        self.conv = nn.Sequential(
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.GELU(),
        )
        self.gru = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):                       # x: (batch, frames, features)
        h = self.inp(x)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        return self.head(torch.cat([h.mean(1), h.max(1).values], dim=1))


def save_model(path, model, labels, uses_body, info):
    torch.save({
        "state_dict": model.state_dict(),
        "labels": labels,
        "uses_body": uses_body,
        "frames": FRAMES,
        "n_features": N_FEATURES,
        "hidden": model.head[1].in_features // 2,
        "info": info,
    }, path)


def load_model(path, device="cpu"):
    """Returns (model ready to use, checkpoint dict with 'labels', 'uses_body', ...)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SignModel(ckpt["n_features"], len(ckpt["labels"]), hidden=ckpt["hidden"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict(model, clip):
    """Raw clip (frames x 177) -> probability of each label, as a numpy array."""
    device = next(model.parameters()).device
    x = torch.from_numpy(preprocess(clip))[None].to(device)
    return torch.softmax(model(x), dim=1)[0].cpu().numpy()
