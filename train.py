"""
train.py - train the sign recogniser on the clips in data/.

    python train.py               train, keeping ~20% of each word's clips aside to test accuracy
    python train.py --all         final model: train on every clip (no accuracy test)
    python train.py --epochs 300  train longer (default 200)

Needs PyTorch (CPU is fine):   python -m pip install torch

Reads   data/<word>/*.npy + info.json   (from record.py and extract_video.py)
Saves   models/sign_model.pt            the model, for the live translator
        models/labels.json              the words, clip counts and accuracy (readable)
        models/confusion_matrix.csv     which words get mixed up (opens in Excel)

Because there are only a few clips per word, every training clip is randomly changed
each time the model sees it (speed, timing, size, rotation, small jitter, a hand missing
for a frame). For words marked HANDS ONLY, the body is swapped with another clip's body
and the hands are moved around, so the model learns to ignore the body for those signs.
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sign_model import (
    FRAMES, LEFT, POSE, RAW_SIZE, RIGHT, SignModel, make_features, prepare_points,
    save_model, zero_missing,
)

MIN_CLIPS_FOR_TEST = 3     # words with fewer clips are only trained on, never tested
RECOMMENDED_CLIPS = 20


# ---------------------------------------------------------------- data

def load_dataset(data_dir):
    """Returns a list of words and a list of clip dicts."""
    words, clips = [], []
    for folder in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        files = sorted(folder.glob("*.npy"))
        if not files:
            continue
        word, uses_body = folder.name, True  # no info.json: don't assume the body can be ignored
        info_file = folder / "info.json"
        if info_file.exists():
            try:
                info = json.loads(info_file.read_text(encoding="utf-8"))
                word, uses_body = info.get("word", word), bool(info.get("uses_body", True))
            except (OSError, ValueError) as e:
                print(f"  ! could not read {info_file} ({e}); treating '{word}' as HANDS + BODY")
        label = len(words)
        loaded = 0
        for f in files:
            try:
                raw = np.load(f)
            except (OSError, ValueError) as e:
                print(f"  ! skipped {f.name}: {e}")
                continue
            if raw.ndim != 2 or raw.shape[1] != RAW_SIZE:
                print(f"  ! skipped {f.name}: shape {raw.shape}, expected (frames, {RAW_SIZE})")
                continue
            pts, present = prepare_points(raw)
            clips.append({"label": label, "file": f, "pts": pts, "present": present,
                          "video": "_video_" in f.name, "frames": len(raw)})
            loaded += 1
        if loaded:
            words.append({"word": word, "folder": folder.name, "uses_body": uses_body})
        # (a folder whose files were all skipped gets no label; nothing points at it)
    return words, clips


def split_clips(clips, n_classes, test_all, rng):
    """Keep ~20% of each word's clips (at least 1 if it has 3+) aside for testing."""
    if test_all:
        return list(range(len(clips))), []
    train, test = [], []
    for label in range(n_classes):
        idx = [i for i, c in enumerate(clips) if c["label"] == label]
        rng.shuffle(idx)
        n_test = max(1, round(len(idx) * 0.2)) if len(idx) >= MIN_CLIPS_FOR_TEST else 0
        test += idx[:n_test]
        train += idx[n_test:]
    return train, test


# ---------------------------------------------------------------- augmentation

def augment(pts, present, uses_body, rng, pose_pool):
    """A randomly changed copy of one clip (normalised points + present flags)."""
    t = len(pts)
    # timing: a bit faster/slower and earlier/later (frames past the ends repeat the edge frame)
    speed, shift = rng.uniform(0.85, 1.2), rng.uniform(-6, 6)
    idx = np.clip(np.round(t / 2 + (np.arange(t) - t / 2) * speed + shift), 0, t - 1).astype(int)
    pts, present = pts[idx].copy(), present[idx].copy()

    if not uses_body:
        # hand-only sign: give it someone else's body and move the hands, so the body can't matter
        if pose_pool and rng.random() < 0.8:
            other_pts, other_present = pose_pool[rng.integers(len(pose_pool))]
            pts[:, POSE], present[:, 2] = other_pts, other_present
        offset = rng.uniform(-0.3, 0.3, 2).astype(np.float32)
        pts[:, LEFT, :2] += offset
        pts[:, RIGHT, :2] += offset

    # the whole person a little rotated, bigger/smaller, wider/narrower, shifted
    angle = np.deg2rad(rng.uniform(-10, 10))
    c, s = np.cos(angle), np.sin(angle)
    sx = rng.uniform(0.9, 1.1)
    sy = sx * rng.uniform(0.95, 1.05)
    x, y = pts[..., 0].copy(), pts[..., 1].copy()
    pts[..., 0] = (c * x - s * y) * sx + rng.uniform(-0.05, 0.05)
    pts[..., 1] = (s * x + c * y) * sy + rng.uniform(-0.05, 0.05)
    pts[..., 2] *= sx
    pts += rng.normal(0, 0.01, pts.shape).astype(np.float32)   # detection jitter

    # now and then a hand isn't detected for a frame
    for k in (0, 1):
        present[:, k] &= rng.random(t) > 0.03
    return zero_missing(pts, present), present


def make_batch(clips, indices, words, rng, pose_pool, train):
    xs, ys = [], []
    for i in indices:
        c = clips[i]
        if train:
            pts, present = augment(c["pts"], c["present"], words[c["label"]]["uses_body"], rng, pose_pool)
        else:
            pts, present = c["pts"], c["present"]
        xs.append(make_features(pts, present))
        ys.append(c["label"])
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys)


# ---------------------------------------------------------------- training

@torch.no_grad()
def evaluate(model, x, y, loss_fn):
    model.eval()
    logits = model(x)
    return loss_fn(logits, y).item(), (logits.argmax(1) == y).float().mean().item(), logits.argmax(1)


def print_summary(words, clips, train_idx, test_idx):
    counts = Counter(c["label"] for c in clips)
    video = Counter(c["label"] for c in clips if c["video"])
    n_test = Counter(clips[i]["label"] for i in test_idx)
    lengths = Counter(c["frames"] for c in clips)
    print(f"\n{len(words)} words, {len(clips)} clips "
          f"(clip lengths: {', '.join(f'{n} x {f} frames' for f, n in sorted(lengths.items()))}; "
          f"all fitted to {FRAMES})\n")
    print(f"  {'word':<18}{'clips':>6}{'video':>7}{'test':>6}   type")
    for label, w in enumerate(words):
        flag = "" if counts[label] >= RECOMMENDED_CLIPS else "   <- few clips"
        print(f"  {w['word']:<18}{counts[label]:>6}{video[label]:>7}{n_test[label]:>6}   "
              f"{'hands + body' if w['uses_body'] else 'hands only'}{flag}")
    print(f"\n  training on {len(train_idx)} clips, testing on {len(test_idx)}")
    few = sum(counts[i] < RECOMMENDED_CLIPS for i in range(len(words)))
    if few:
        print(f"  Note: {few} words have fewer than {RECOMMENDED_CLIPS} clips. The model will learn them, but\n"
              f"  will be unreliable on new people/lighting until you record more (aim for 20-50 each).")
    if not any(w["folder"].startswith("nothing") for w in words):
        print("  Note: no 'nothing' word yet. The live translator needs one (hands down, scratching your\n"
              "  head, moving between signs...) or it will always guess some sign.")


def main():
    parser = argparse.ArgumentParser(description="Train the sign recogniser.")
    parser.add_argument("--data", default="data", help="folder with the recorded clips (default: data)")
    parser.add_argument("--out", default="models", help="where to save the model (default: models)")
    parser.add_argument("--epochs", type=int, default=200, help="training rounds (default: 200)")
    parser.add_argument("--all", action="store_true", help="train on every clip, no test set (final model)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # never crash on a Thai word in an odd terminal

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not Path(args.data).is_dir():
        print(f"No '{args.data}' folder. Record some clips with record.py first.")
        return
    words, clips = load_dataset(args.data)
    if len(words) < 2:
        print(f"Found {len(words)} word(s) with clips. You need at least 2 words to train.")
        return
    train_idx, test_idx = split_clips(clips, len(words), args.all, rng)
    print_summary(words, clips, train_idx, test_idx)

    # bodies of training clips, used to replace the body in hand-only signs
    pose_pool = [(clips[i]["pts"][:, POSE].copy(), clips[i]["present"][:, 2].copy()) for i in train_idx]

    # rarer words count more, so the model doesn't just learn the common ones
    counts = np.bincount([clips[i]["label"] for i in train_idx], minlength=len(words)).astype(np.float32)
    weights = torch.tensor(len(train_idx) / (len(words) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.1)
    plain_loss = nn.CrossEntropyLoss()

    model = SignModel(n_classes=len(words)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    steps_per_epoch = max(1, int(np.ceil(len(train_idx) / args.batch)))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, epochs=args.epochs,
                                                    steps_per_epoch=steps_per_epoch)

    if test_idx:
        x_test, y_test = make_batch(clips, test_idx, words, rng, pose_pool, train=False)
        x_test, y_test = x_test.to(device), y_test.to(device)

    print(f"\nTraining for up to {args.epochs} epochs on {device}...")
    best_score, best_state, best_epoch = None, None, 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        total_loss = correct = seen = 0
        for b in range(0, len(order), args.batch):
            batch = order[b:b + args.batch]
            if len(batch) < 2:  # BatchNorm needs at least 2 clips
                continue
            x, y = make_batch(clips, batch, words, rng, pose_pool, train=True)
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler.last_epoch < scheduler.total_steps - 1:
                scheduler.step()
            total_loss += loss.item() * len(batch)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(batch)

        line = f"  epoch {epoch:>4}  train loss {total_loss / max(seen, 1):.3f}  acc {correct / max(seen, 1):6.1%}"
        if test_idx:
            test_loss, test_acc, _ = evaluate(model, x_test, y_test, plain_loss)
            line += f"   test loss {test_loss:.3f}  acc {test_acc:6.1%}"
            score = (test_acc, -test_loss)
            if best_score is None or score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(line)
    print(f"Finished in {time.time() - started:.0f} s.")

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Keeping the model from epoch {best_epoch} (best on the test clips).")

    # ---- results on the test clips ----
    labels = [w["word"] for w in words]
    info = {
        "trained": datetime.now().isoformat(timespec="seconds"),
        "epochs": args.epochs,
        "train_clips": len(train_idx),
        "test_clips": len(test_idx),
        "clips_per_word": {w["word"]: int((np.array([c["label"] for c in clips]) == i).sum())
                           for i, w in enumerate(words)},
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if test_idx:
        _, test_acc, pred = evaluate(model, x_test, y_test, plain_loss)
        pred, truth = pred.cpu().numpy(), y_test.cpu().numpy()
        info["test_accuracy"] = round(test_acc, 4)
        matrix = np.zeros((len(words), len(words)), int)
        for t, p in zip(truth, pred):
            matrix[t, p] += 1
        print(f"\nTest accuracy: {test_acc:.1%} ({(pred == truth).sum()}/{len(truth)} clips)")
        mistakes = [(matrix[t, p], labels[t], labels[p]) for t in range(len(words))
                    for p in range(len(words)) if t != p and matrix[t, p]]
        if mistakes:
            print("Mixed up (real word -> model's guess):")
            for n, t, p in sorted(mistakes, reverse=True):
                print(f"  {t} -> {p}  ({n}x)")
        else:
            print("No test clip was mixed up.")
        untested = [labels[i] for i in range(len(words)) if matrix[i].sum() == 0]
        if untested:
            print(f"Not tested (fewer than {MIN_CLIPS_FOR_TEST} clips): {', '.join(untested)}")
        with open(out / "confusion_matrix.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["real \\ guessed"] + labels)
            for i, row in enumerate(matrix):
                writer.writerow([labels[i]] + row.tolist())
        print("Small test sets from the same recording sessions give optimistic numbers; "
              "the real test is the live translator.")

    model_path = out / "sign_model.pt"
    save_model(model_path, model.cpu(), labels, [w["uses_body"] for w in words], info)
    (out / "labels.json").write_text(json.dumps(
        {"labels": labels, "uses_body": {w["word"]: w["uses_body"] for w in words}, **info},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {model_path}, {out / 'labels.json'}" + (", confusion_matrix.csv" if test_idx else ""))
    if not args.all:
        print("When you're happy with the accuracy, run 'python train.py --all' to train the final model on every clip.")


if __name__ == "__main__":
    main()
