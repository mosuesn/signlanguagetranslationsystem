"""
augment_video.py - turn each real-signer video clip into many "scenario" versions.

train.py already changes the landmark POINTS of every clip a little each time it trains
(speed, rotation, size, jitter, a missing hand). This script changes the VIDEO instead,
before MediaPipe sees it, so the model also learns from what MediaPipe really does when the
signer is far away, the room is dark, the webcam is blurry or laggy, or the signing is fast.

For each version it picks a random scenario, for example:
    "1.4x speed, 12 fps camera, 8% frames lost, far away (0.70x), dark, motion blur"
then plays the marked part of the video through that scenario, runs MediaPipe on it with a
fresh tracker (like a new webcam session) and saves the points as a normal clip.

Run:
    python augment_video.py
        Makes versions of every clip that extract_video.py saved. extract_video.py now
        remembers which video and which part each clip came from. Clips that already have
        versions are skipped, so you can run this again after extracting more signs.

    python augment_video.py "C:\\path\\sign.mp4" --word สวัสดี
        The whole video is one sign: saves it as a normal clip in data/ first (exactly
        like extract_video.py), then makes the versions.

    python augment_video.py "C:\\path\\signs.mp4" --word สวัสดี --start 1:02.5 --end 1:04
        The same, for only that part of the video (times as seconds or minutes:seconds).

    python augment_video.py "C:\\path\\signs.mp4" --start 62.5 --end 64 --clip "data\\สวัสดี\\สวัสดี_video_001.npy"
        For a clip you extracted BEFORE this update: links it to its video and makes the
        versions. No new clip is saved.

Options:
    --variants 20     versions per clip (default 20)
    --redo            delete and remake the versions of clips that already have them
    --preview         also save an .mp4 of every version with the points drawn, to check them
    --mirror-copies   also make left-handed (mirrored) versions. Off by default: ask a signer
                      whether any of your signs mean something else when mirrored first
    --no-mirror       new clips only: don't mirror the video (like pressing F in extract_video.py)
    --hands-only / --body   new word only: answer "does it need the body?" in advance
    --workers 2       work on several clips at once (faster if your laptop has many cores)
    --seed 0          same seed = the same versions again

Saves:
    data_aug/<word>/<clip>__aug_001.npy ...   same format as data/ (60 frames x 177 numbers)
    data_aug/<word>/<clip>__aug.json          the scenario of every version (for your report)
    data_aug/<word>/previews/                 only with --preview

The versions live in data_aug/, not data/, so record_all.py and update_vocab.py still count
only your real clips. train.py reads both. To start over, just delete the data_aug folder.
"""

import argparse
import json
import re
import shutil
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from extract_video import (
    CAMERA_SIZE, TARGET_FPS, VideoReader, extract_segment, make_clip, save_source, source_path,
    to_camera_shape,
)
from record import (
    DATA_DIR, FRAMES_PER_CLIP, MIN_HAND_RATIO, ask_uses_body, extract_features, is_transition_class,
    load_uses_body, mp_draw, mp_holistic, put_text, resample_clip, save_clip, slug,
)

# ---------------- settings you can change ----------------
AUG_DIR = Path("data_aug")
VARIANTS = 20                   # versions per clip
TRIES = 4                       # a version is re-rolled if hands are lost in too many frames

SPEED_FAST = (1.0, 1.6)         # real signers are fast, so most versions are faster...
SPEED_SLOW = (0.7, 1.0)         # ...and some are slower
FAST_SHARE = 0.65
CAMERA_FPS = (10, 12, 15, 20, 25, 30)          # frames the "webcam + laptop" manages per second
CAMERA_FPS_WEIGHTS = (0.10, 0.15, 0.25, 0.20, 0.10, 0.20)
LAG_CHANCE, LAG_LOST = 0.4, (0.03, 0.15)       # lag spikes: share of frames that never arrive
ZOOM = (0.6, 1.2)               # < 1 = signer further away (smaller), > 1 = closer
SHIFT = 0.08                    # signer off-centre, as a share of the picture
TILT = 5                        # camera tilt in degrees (train.py adds its own rotation too)
CONTRAST = (0.6, 1.3)
BRIGHTNESS = (-50, 40)
COLOUR_CHANCE, COLOUR = 0.3, 0.15              # warm/cool light
LOW_RES_CHANCE, LOW_RES = 0.3, (0.35, 0.7)     # cheap webcam: picture made smaller and back
FOCUS_CHANCE, FOCUS = 0.25, (1.0, 2.5)         # out of focus
MOTION_CHANCE = 0.4                            # motion blur: 2-3 video frames blended
NOISE_CHANCE, NOISE = 0.35, (4, 14)            # grainy, dark-room webcam
JPEG_CHANCE, JPEG = 0.35, (20, 60)             # heavy compression
AUG_TAG = "__aug_"              # train.py uses this to find which real clip a version came from
# ---------------------------------------------------------


# ---------------------------------------------------------------- scenarios

def pick_scenario(rng, mirror_copies=False):
    """A random scenario: a dict of settings and a short description of it."""
    s = {
        "speed": rng.uniform(*SPEED_FAST) if rng.random() < FAST_SHARE else rng.uniform(*SPEED_SLOW),
        "camera_fps": int(rng.choice(CAMERA_FPS, p=CAMERA_FPS_WEIGHTS)),
        "lost": rng.uniform(*LAG_LOST) if rng.random() < LAG_CHANCE else 0.0,
        "zoom": rng.uniform(*ZOOM),
        "shift": rng.uniform(-SHIFT, SHIFT, 2).tolist(),
        "tilt": rng.uniform(-TILT, TILT),
        "contrast": rng.uniform(*CONTRAST),
        "brightness": rng.uniform(*BRIGHTNESS),
        "colour": rng.uniform(-COLOUR, COLOUR) if rng.random() < COLOUR_CHANCE else 0.0,
        "low_res": rng.uniform(*LOW_RES) if rng.random() < LOW_RES_CHANCE else 1.0,
        "focus_blur": rng.uniform(*FOCUS) if rng.random() < FOCUS_CHANCE else 0.0,
        "motion_blur": int(rng.choice([2, 3])) if rng.random() < MOTION_CHANCE else 1,
        "noise": rng.uniform(*NOISE) if rng.random() < NOISE_CHANCE else 0.0,
        "jpeg": int(rng.uniform(*JPEG)) if rng.random() < JPEG_CHANCE else 0,
        "mirror": bool(mirror_copies and rng.random() < 0.5),
    }
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}


def describe(s):
    parts = [f"{s['speed']:.2f}x speed", f"{s['camera_fps']} fps camera"]
    if s["lost"]:
        parts.append(f"{s['lost']:.0%} frames lost")
    if s["zoom"] < 0.85:
        parts.append(f"far away ({s['zoom']:.2f}x)")
    elif s["zoom"] > 1.05:
        parts.append(f"close up ({s['zoom']:.2f}x)")
    light = 128 * s["contrast"] + s["brightness"]
    if light < 105:
        parts.append("dark")
    elif light > 155:
        parts.append("bright")
    if s["colour"]:
        parts.append("warm light" if s["colour"] > 0 else "cool light")
    if s["low_res"] < 1:
        parts.append("low-res webcam")
    if s["focus_blur"]:
        parts.append("out of focus")
    if s["motion_blur"] > 1:
        parts.append("motion blur")
    if s["noise"]:
        parts.append("grainy")
    if s["jpeg"]:
        parts.append("compressed")
    if s["mirror"]:
        parts.append("mirrored (left-handed)")
    return ", ".join(parts)


def light_table(s):
    """One lookup table for contrast, brightness and warm/cool light (B, G, R)."""
    x = np.arange(256, dtype=np.float32)
    gains = (1 - s["colour"], 1.0, 1 + s["colour"])        # warm = more red, less blue
    cols = [np.clip(x * s["contrast"] * g + s["brightness"], 0, 255) for g in gains]
    return np.stack(cols, axis=1).astype(np.uint8).reshape(256, 1, 3)


def render(frames, i, s, lut, rng):
    """Frame i of the marked part, as the scenario's camera would see it."""
    img = frames[i]
    if s["motion_blur"] > 1:                       # exposure blends the last 2-3 video frames
        a, b = frames[max(0, i - 1)], frames[max(0, i - 2)]
        img = cv2.addWeighted(img, 0.5, a, 0.5, 0)
        if s["motion_blur"] == 3:
            img = cv2.addWeighted(img, 2 / 3, b, 1 / 3, 0)
    w, h = CAMERA_SIZE
    m = cv2.getRotationMatrix2D((w / 2, h / 2), s["tilt"], s["zoom"])
    m[:, 2] += (s["shift"][0] * w, s["shift"][1] * h)
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if s["mirror"]:
        img = cv2.flip(img, 1)
    if s["low_res"] < 1:
        small = cv2.resize(img, None, fx=s["low_res"], fy=s["low_res"], interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if s["focus_blur"]:
        img = cv2.GaussianBlur(img, (0, 0), s["focus_blur"])
    img = cv2.LUT(img, lut)
    if s["noise"]:
        noise = rng.normal(0, s["noise"], img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if s["jpeg"]:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, s["jpeg"]])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def camera_times(n_frames, video_fps, s, rng):
    """When the scenario's camera grabs a frame (seconds since the sign started, at the new
    speed) and which video frame it sees then. Lost frames (lag) are left out."""
    shown = n_frames / video_fps / s["speed"]       # how long the sign takes at this speed
    step = 1 / s["camera_fps"]
    times = np.arange(rng.uniform(0, step), shown, step)
    if len(times) == 0:
        times = np.array([0.0])
    keep = rng.random(len(times)) >= s["lost"]
    keep[0] = keep[-1] = True
    times = times[keep]
    index = np.clip(np.round(times * s["speed"] * video_fps), 0, n_frames - 1).astype(int)
    return times, index, shown


def build_clip(feats, times, shown):
    """Spread the captured frames over the sign's length at 30 fps (blending between them,
    like the live translator does), then centre it in the clip like make_clip()."""
    wanted = max(1, round(shown * TARGET_FPS))
    n = min(wanted, FRAMES_PER_CLIP)                 # longer than the clip: sped up to fit
    frames = resample_clip(feats, times, seconds=shown, n=n)
    before = (FRAMES_PER_CLIP - n) // 2
    after = FRAMES_PER_CLIP - n - before
    return np.concatenate([np.repeat(frames[:1], before, 0), frames, np.repeat(frames[-1:], after, 0)])


def hands_seen(clip):
    return float(np.mean(np.abs(clip[:, :126]).sum(axis=1) > 0))


# ---------------------------------------------------------------- one clip

def read_part(video, start, end, mirror):
    """The marked frames (plus 2 before, for motion blur) in the webcam's shape."""
    reader = VideoReader(video)
    first = max(0, start - 2)
    frames = []
    for i in range(first, end + 1):
        frame = reader.get(i)
        if frame is None:
            break
        frames.append(to_camera_shape(frame, mirror))
    reader.release()
    return frames, start - first


def write_preview(path, images, results_list, text, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = CAMERA_SIZE
    lines, line = [], ""
    for word in text.split(", "):                  # wrap the scenario text to fit the picture
        if line and len(line) + len(word) > 60:
            lines.append(line + ",")
            line = word
        else:
            line = f"{line}, {word}" if line else word
    lines.append(line)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for img, res in zip(images, results_list):
        img = img.copy()
        mp_draw.draw_landmarks(img, res[0], mp_holistic.POSE_CONNECTIONS)
        mp_draw.draw_landmarks(img, res[1], mp_holistic.HAND_CONNECTIONS)
        mp_draw.draw_landmarks(img, res[2], mp_holistic.HAND_CONNECTIONS)
        for n, line in enumerate(lines):
            put_text(img, line, (10, h - 12 - 22 * (len(lines) - 1 - n)), 0.5, (0, 255, 255))
        out.write(img)
    out.release()


def make_versions(job):
    """Make every version of one clip. Runs in a worker process when --workers > 1."""
    clip, src, opts = job["clip"], job["source"], job["opts"]
    started = time.time()
    word = src["word"]
    folder = AUG_DIR / clip.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([opts["seed"], zlib.crc32(clip.stem.encode("utf-8"))])

    frames, offset = read_part(src["video"], src["start_frame"], src["end_frame"], src["mirror"])
    part = frames[offset:]
    if not part:
        return clip, 0, 0, f"could not read frames {src['start_frame']}-{src['end_frame']} of {src['video']}"
    min_ratio = 0 if is_transition_class(word) else MIN_HAND_RATIO

    log, rerolled, failed = [], 0, 0
    for k in range(1, opts["variants"] + 1):
        for attempt in range(TRIES):
            s = pick_scenario(rng, opts["mirror_copies"])
            times, index, shown = camera_times(len(part), src["fps"], s, rng)
            lut = light_table(s)
            feats, images, drawn = [], [], []
            with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
                for i in index:
                    img = render(frames, offset + i, s, lut, rng)
                    res = holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    feats.append(extract_features(res)[0])
                    if opts["preview"]:
                        images.append(img)
                        drawn.append((res.pose_landmarks, res.left_hand_landmarks, res.right_hand_landmarks))
            out = build_clip(feats, times, shown)
            ratio = hands_seen(out)
            if ratio >= min_ratio:
                break
            rerolled += 1
        else:
            failed += 1                       # hands lost too often in every try: skip this one
            continue
        name = f"{clip.stem}{AUG_TAG}{k:03d}"
        np.save(folder / f"{name}.npy", out.astype(np.float32))
        text = describe(s)
        log.append({"file": f"{name}.npy", "scenario": text, "hands_seen": round(ratio, 3),
                    "camera_frames": len(index), "settings": s})
        if opts["preview"]:
            write_preview(folder / "previews" / f"{name}.mp4", images, drawn, text, s["camera_fps"])

    if log:   # no log when every version failed, so the clip is tried again next time
        log_path(clip).write_text(json.dumps(
            {"word": word, "source_clip": str(clip), "source": src, "versions": log},
            indent=2, ensure_ascii=False), encoding="utf-8")
    note = f"{len(log)} versions in {time.time() - started:.0f} s"
    if rerolled or failed:
        note += f" ({rerolled} re-rolled, {failed} skipped: hands lost too often)"
    return clip, len(log), failed, note


# ---------------------------------------------------------------- finding work

def log_path(clip):
    return AUG_DIR / clip.parent.name / f"{clip.stem}{AUG_TAG[:-1]}.json"


def remove_versions(clip):
    folder = AUG_DIR / clip.parent.name
    for f in folder.glob(f"{clip.stem}{AUG_TAG}*.npy"):
        f.unlink()
    for f in (folder / "previews").glob(f"{clip.stem}{AUG_TAG}*.mp4"):
        f.unlink()
    log_path(clip).unlink(missing_ok=True)


def read_source(clip):
    try:
        return json.loads(source_path(clip).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def parse_time(text):
    """'62.5', '1:02.5' or '0:01:02.5' -> seconds."""
    seconds = 0.0
    for part in str(text).strip().split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def open_video(path):
    reader = VideoReader(path)
    fps = reader.cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    total = int(reader.cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok = reader.cap.isOpened() and total > 0 and reader.get(0) is not None
    reader.release()
    return ok, fps, total


def clip_from_video(args):
    """Command-line video: save it as a real clip (or link it to --clip). Returns the clip path."""
    video = Path(args.video.strip().strip('"'))
    ok, fps, total = open_video(video) if video.is_file() else (False, 0, 0)
    if not ok:
        sys.exit(f"Could not read the video: {video}")
    start = round(parse_time(args.start) * fps) if args.start else 0
    end = min(total - 1, round(parse_time(args.end) * fps)) if args.end else total - 1
    if end < start:
        sys.exit("--end is before --start.")
    mirror = not args.no_mirror

    if args.clip:                                   # link an existing clip to its video
        clip = Path(args.clip.strip().strip('"'))
        if not clip.is_file():
            sys.exit(f"Clip not found: {clip}")
        info = clip.parent / "info.json"
        try:
            meta = json.loads(info.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        word = args.word or meta.get("word") or clip.parent.name
        uses_body = bool(meta.get("uses_body", True))
        save_source(clip, video, start, end, fps, mirror, word, uses_body)
        print(f"Linked {clip.name} to {video.name} ({start / fps:.1f}-{end / fps:.1f} s).")
        return clip

    if not args.word or not slug(args.word):
        sys.exit("Give the word, e.g.  --word สวัสดี")
    word = args.word.strip().lower()
    if args.hands_only or args.body:
        uses_body = bool(args.body)
    else:
        saved = load_uses_body(word)
        uses_body = saved if saved is not None else ask_uses_body(word)
    print(f"Extracting '{word}' from {video.name} ({start / fps:.1f}-{end / fps:.1f} s)...")
    feats, hands = extract_segment(video, start, end, mirror)
    if not feats:
        sys.exit("Could not read those frames from the video.")
    frames, hand_frames, note = make_clip(feats, hands, fps)
    saved, msg = save_clip(word, uses_body, "video", frames, hand_frames)
    if not saved:
        sys.exit(f"{msg}  (Is the right part marked? Try --no-mirror if the hands look swapped.)")
    save_source(saved, video, start, end, fps, mirror, word, uses_body)
    print(f"{msg} ({note}).")
    return saved


def main():
    parser = argparse.ArgumentParser(description="Make scenario versions of real-signer video clips.")
    parser.add_argument("video", nargs="?", help="a video to extract one sign from (optional)")
    parser.add_argument("--word", help="the word signed in the video")
    parser.add_argument("--start", help="start of the sign: seconds or m:ss (default: start of video)")
    parser.add_argument("--end", help="end of the sign: seconds or m:ss (default: end of video)")
    parser.add_argument("--clip", help="an existing clip in data/ to link to the video instead of saving a new one")
    parser.add_argument("--variants", type=int, default=VARIANTS, help=f"versions per clip (default {VARIANTS})")
    parser.add_argument("--redo", action="store_true", help="remake versions that already exist")
    parser.add_argument("--preview", action="store_true", help="also save an .mp4 of every version")
    parser.add_argument("--mirror-copies", action="store_true", help="also make left-handed (mirrored) versions")
    parser.add_argument("--no-mirror", action="store_true", help="new clip: don't mirror the video")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--hands-only", action="store_true", help="new word: only the hands matter")
    group.add_argument("--body", action="store_true", help="new word: the body/face matters too")
    parser.add_argument("--workers", type=int, default=1, help="clips worked on at once (default 1)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # never crash on a Thai word in an odd terminal

    only = None
    if args.video:
        only = clip_from_video(args)
    elif args.clip or args.word or args.start or args.end:
        sys.exit("--word, --start, --end and --clip go with a video path, e.g.\n"
                 '  python augment_video.py "C:\\path\\sign.mp4" --word สวัสดี')

    clips = [only] if only else sorted(DATA_DIR.glob("*/*.npy")) if DATA_DIR.is_dir() else []
    jobs, done, unlinked, missing = [], 0, [], []
    for clip in clips:
        src = read_source(clip)
        if src is None:
            if "_video_" in clip.name:
                unlinked.append(clip)
            continue
        if not Path(src["video"]).is_file():
            missing.append((clip, src["video"]))
            continue
        if log_path(clip).exists():
            if not args.redo:
                done += 1
                continue
            remove_versions(clip)
        opts = {"variants": args.variants, "preview": args.preview,
                "mirror_copies": args.mirror_copies, "seed": args.seed}
        jobs.append({"clip": clip, "source": src, "opts": opts})

    if done:
        print(f"{done} clips already have versions (use --redo to remake them).")
    if missing:
        print(f"{len(missing)} clips skipped because their video has moved or been deleted:")
        for clip, video in missing[:10]:
            print(f"  {clip.name}: {video}")
        print("  Put the videos back, or re-link a clip with --clip.")
    if unlinked:
        print(f"{len(unlinked)} video clips were extracted before this update, so it isn't known which "
              f"video they came from (e.g. {unlinked[0].name}).\n"
              '  Link one with:  python augment_video.py "video.mp4" --start 1:02.5 --end 1:04 '
              f'--clip "{unlinked[0]}"')
    if not jobs:
        if not (done or missing or unlinked):
            print("No video clips found. Mark signs with extract_video.py first, or give a video:\n"
                  '  python augment_video.py "C:\\path\\sign.mp4" --word สวัสดี')
        return

    print(f"\nMaking {args.variants} versions of {len(jobs)} clip(s)"
          f"{f' with {args.workers} workers' if args.workers > 1 else ''}...")
    started, total_made, total_failed = time.time(), 0, 0

    def report(n, result):
        nonlocal total_made, total_failed
        clip, made, failed, note = result
        total_made += made
        total_failed += failed
        print(f"  [{n}/{len(jobs)}] {clip.parent.name}/{clip.stem}: {note}")

    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(make_versions, job) for job in jobs]
            for n, future in enumerate(as_completed(futures), 1):
                report(n, future.result())
    else:
        for n, job in enumerate(jobs, 1):
            report(n, make_versions(job))

    minutes = (time.time() - started) / 60
    print(f"\nDone: {total_made} versions in {minutes:.1f} min, saved in {AUG_DIR.resolve()}")
    if total_failed:
        print(f"{total_failed} versions were skipped because MediaPipe lost the hands too often in them.")
    if args.preview:
        print(f"Check a few in {AUG_DIR / '<word>' / 'previews'} to see what the scenarios look like.")
    print("Next: python train.py   (it uses data/ and data_aug/ together)")


if __name__ == "__main__":
    main()