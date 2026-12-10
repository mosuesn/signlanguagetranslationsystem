"""
view_clips.py - play back recorded clips as stick figures, to check them.

Reads data/<word>/*.npy (the landmark points saved by record.py, record_all.py and
extract_video.py) and draws the hands and body exactly where the camera saw them.

X deletes a bad clip (after you confirm with Y). It is not erased: it is moved to
deleted_clips/<word>/, which training ignores. U puts it back. To really free the
space, delete the deleted_clips folder yourself once you are sure.

Run:
    python view_clips.py                 pick a word from the list in the terminal
    python view_clips.py สวัสดี          start on that word
    python view_clips.py สวัสดี 5        start on clip 5 of that word

In the terminal you can type a word, its number in the list, and optionally a clip
number after it (e.g. "12 3" = word 12, clip 3).

Controls (click the window first):
    SPACE  play / pause            , .  one frame back / forward (pauses)
    A D    previous / next clip    N P  next / previous word
    W      choose a word in the terminal
    + -    faster / slower         T    show / hide the wrist paths
    B      show / hide the body    Q    quit (or close the window)
    X      delete this clip (asks Y to confirm)
    U      undo the last delete (put the clip back)
"""

import json
import shutil
import sys
import time

import cv2
import numpy as np

from record import DATA_DIR, put_text, slug

# ---------------- settings you can change ----------------
PLAY_FPS = 30               # clips are 30 frames per second (60 frames = 2 s)
END_PAUSE = 0.6             # seconds to hold the last frame before the clip repeats
SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0]
W, H = 640, 480             # same size as the camera picture in record.py
TRASH_DIR = DATA_DIR.parent / "deleted_clips"   # deleted clips go here (training ignores it)
# ---------------------------------------------------------

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
                    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
LEFT_COLOR, RIGHT_COLOR, BODY_COLOR = (0, 170, 255), (80, 230, 80), (200, 200, 200)
WINDOW = "Clip viewer"


# ---------------- reading the data ----------------
def load_words():
    """All words that have clips, in the order they were first recorded."""
    words = []
    if not DATA_DIR.exists():
        return words
    for folder in DATA_DIR.iterdir():
        if not folder.is_dir():
            continue
        clips = sorted(folder.glob("*.npy"), key=lambda p: (p.stat().st_mtime, p.name))
        if not clips:
            continue
        try:
            info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}
        words.append({"word": info.get("word", folder.name), "uses_body": info.get("uses_body"),
                      "clips": clips, "first": clips[0].stat().st_mtime})
    words.sort(key=lambda w: w["first"])
    return words


def load_clip(path):
    clip = np.load(path).astype(np.float32)
    if clip.ndim != 2 or clip.shape[1] != 177:
        raise ValueError(f"{path.name} has shape {clip.shape}, expected (frames, 177)")
    return clip


def parts(row):
    """Split one frame into (left hand 21x3, right hand 21x3, pose 17x3)."""
    return row[0:63].reshape(21, 3), row[63:126].reshape(21, 3), row[126:177].reshape(17, 3)


def free_path(path):
    """path itself if nothing is there, otherwise the same name with _2, _3... added."""
    n = 2
    candidate = path
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        n += 1
    return candidate


def delete_clip(path):
    """Move a clip into TRASH_DIR/<word folder>/. Returns where it went."""
    target = free_path(TRASH_DIR / path.parent.name / path.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(target))
    return target


def restore_clip(trashed, original):
    """Move a deleted clip back. If a new clip took its name meanwhile, use a free name."""
    target = free_path(original)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(trashed), str(target))
    return target


def clip_mode(path):
    for mode in ("move", "static", "video"):
        if f"_{mode}_" in path.name:
            return mode
    return "?"


# ---------------- choosing a word ----------------
def print_word_list(words):
    print(f"\n{len(words)} words (number. word (clips)):")
    cells = [f"{i + 1:3d}. {w['word']} ({len(w['clips'])})" for i, w in enumerate(words)]
    for start in range(0, len(cells), 4):
        print("   ".join(c.ljust(24) for c in cells[start:start + 4]))


def find_word(words, text):
    """Index of a word typed as its number or as the word itself, or None."""
    if text.isdigit() and 1 <= int(text) <= len(words):
        return int(text) - 1
    for i, w in enumerate(words):
        if w["word"] == text.lower() or slug(w["word"]) == slug(text):
            return i
    return None


def choose(words, parts_typed=None):
    """Ask for '<word or number> [clip number]'. Returns (word index, clip index) or None to quit."""
    if parts_typed is None:
        print_word_list(words)
    while True:
        if parts_typed is None:
            text = input("\nWord (or its number), optionally a clip number after it, q = quit: ").strip()
            if text.lower() == "q":
                return None
            parts_typed = text.split()
        if not parts_typed:
            parts_typed = None
            continue
        clip_text = parts_typed[-1] if len(parts_typed) > 1 and parts_typed[-1].isdigit() else None
        word_text = " ".join(parts_typed[:-1] if clip_text else parts_typed)
        parts_typed = None
        wi = find_word(words, word_text)
        if wi is None:
            print(f"No clips found for '{word_text}'.")
            continue
        n = len(words[wi]["clips"])
        ci = int(clip_text) - 1 if clip_text else 0
        if not 0 <= ci < n:
            print(f"'{words[wi]['word']}' has clips 1-{n}; showing clip 1.")
            ci = 0
        return wi, ci


# ---------------- drawing ----------------
def to_px(points):
    return np.round(points[:, :2] * [W, H]).astype(int)


def draw_skeleton(img, points, connections, color, radius):
    xy = to_px(points)
    for a, b in connections:
        cv2.line(img, tuple(xy[a]), tuple(xy[b]), color, 2, cv2.LINE_AA)
    for p in xy:
        cv2.circle(img, tuple(p), radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(p), radius, (0, 0, 0), 1, cv2.LINE_AA)


def draw_trails(img, clip):
    """Faint path of each wrist over the whole clip, so you can see the movement."""
    for start, color in ((0, LEFT_COLOR), (63, RIGHT_COLOR)):
        wrists = clip[:, start:start + 3]
        seen = clip[:, start:start + 63].any(axis=1)
        faint = tuple(int(c * 0.45) for c in color)
        prev = None
        for f in range(len(clip)):
            if not seen[f]:
                prev = None
                continue
            p = tuple(to_px(wrists[f:f + 1])[0])
            if prev is not None:
                cv2.line(img, prev, p, faint, 2, cv2.LINE_AA)
            prev = p


def draw_timeline(img, clip, f):
    """Bar at the bottom: white = current frame, red = frames with no hand seen."""
    x0, x1, y0, y1 = 10, W - 10, H - 62, H - 52
    n = len(clip)
    cv2.rectangle(img, (x0, y0), (x1, y1), (90, 90, 90), -1)
    no_hand = ~clip[:, :126].any(axis=1)
    for k in np.flatnonzero(no_hand):
        a = x0 + (x1 - x0) * k // n
        b = x0 + (x1 - x0) * (k + 1) // n
        cv2.rectangle(img, (a, y0), (max(a + 1, b), y1), (0, 0, 200), -1)
    a = x0 + (x1 - x0) * f // n
    b = x0 + (x1 - x0) * (f + 1) // n
    cv2.rectangle(img, (a, y0 - 3), (max(a + 2, b), y1 + 3), (255, 255, 255), -1)


def render(word_info, ci, clip, f, playing, speed, show_body, show_trail):
    img = np.full((H, W, 3), 35, np.uint8)
    left, right, pose = parts(clip[f])
    if show_trail:
        draw_trails(img, clip)
    if show_body and pose.any():
        draw_skeleton(img, pose[:17], POSE_CONNECTIONS, BODY_COLOR, 3)
    for name, pts, color in (("L", left, LEFT_COLOR), ("R", right, RIGHT_COLOR)):
        if pts.any():
            draw_skeleton(img, pts, HAND_CONNECTIONS, color, 3)
            x, y = to_px(pts[:1])[0]
            put_text(img, name, (int(x) - 6, int(y) + 22), 0.6, color)

    path = word_info["clips"][ci]
    uses_body = word_info["uses_body"]
    body_label = "HANDS + BODY" if uses_body else ("HANDS ONLY" if uses_body is not None else "no info.json")
    seen = clip[:, :126].any(axis=1).mean()
    lines = [
        (f"{word_info['word']}  [{body_label}]", 0.9, (0, 255, 255)),
        (f"Clip {ci + 1}/{len(word_info['clips'])}: {path.name}", 0.55, (255, 255, 255)),
        (f"{clip_mode(path)} | {len(clip)} frames = {len(clip) / PLAY_FPS:.1f} s | hands seen {seen:.0%}",
         0.5, (255, 255, 255) if seen >= 0.7 else (0, 120, 255)),
        (f"Frame {f + 1}/{len(clip)}  {'PLAYING' if playing else 'PAUSED'}  speed x{speed:g}",
         0.5, (200, 200, 200)),
    ]
    for k, (text, scale, color) in enumerate(lines):
        put_text(img, text, (10, 30 + 26 * k), scale, color)
    status = [("L hand", left.any(), LEFT_COLOR), ("R hand", right.any(), RIGHT_COLOR),
              ("body", pose.any(), BODY_COLOR)]
    x = W - 120
    for k, (label, ok, color) in enumerate(status):
        put_text(img, f"{label}: {'yes' if ok else 'NO'}", (x, 30 + 22 * k), 0.5,
                 color if ok else (0, 0, 255))

    draw_timeline(img, clip, f)
    put_text(img, "SPACE play/pause | , . frame | A D clip | N P word | W choose", (10, H - 30), 0.45)
    put_text(img, "+ - speed | T paths | B body | X delete clip | U undo delete | Q quit", (10, H - 10), 0.45)
    return img


# ---------------- main loop ----------------
def main():
    words = load_words()
    if not words:
        print(f"No clips found in {DATA_DIR.resolve()}. Run this from the project folder.")
        return
    typed = sys.argv[1:] or None
    picked = choose(words, typed)
    if picked is None:
        return
    wi, ci = picked

    playing, speed_i, show_body, show_trail = True, SPEEDS.index(1.0), True, True
    clip, pos, last = None, 0.0, time.time()
    deleted = []            # (where it went, where it was, word) deleted this session, for undo
    message, message_until = "", 0.0

    def reload(word_name, path=None):
        """Re-read the clip list after a delete/undo and stay on the same word (and clip)."""
        nonlocal words, wi, ci
        words = load_words()
        if not words:
            return
        names = [w["word"] for w in words]
        if word_name in names:
            wi = names.index(word_name)
            clips = words[wi]["clips"]
            ci = clips.index(path) if path in clips else min(ci, len(clips) - 1)
        else:  # that word has no clips left: show the word that took its place
            wi, ci = min(wi, len(words) - 1), 0

    def open_clip():
        nonlocal clip, pos
        info = words[wi]
        try:
            clip = load_clip(info["clips"][ci])
        except (OSError, ValueError) as e:
            print(f"Could not read {info['clips'][ci].name}: {e}")
            clip = np.zeros((1, 177), np.float32)
        pos = 0.0
        print(f"{info['word']}: clip {ci + 1}/{len(info['clips'])}  {info['clips'][ci].name}")

    open_clip()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)  # you can drag the window bigger
    cv2.resizeWindow(WINDOW, W, H)
    print("Click the video window to use the keys. W picks another word, Q quits.")

    while True:
        now = time.time()
        if playing:
            pos += (now - last) * PLAY_FPS * SPEEDS[speed_i]
            if pos >= len(clip) + END_PAUSE * PLAY_FPS:  # hold the last frame a moment, then repeat
                pos = 0.0
        last = now
        f = min(int(pos), len(clip) - 1)
        img = render(words[wi], ci, clip, f, playing, SPEEDS[speed_i], show_body, show_trail)
        if now < message_until:
            put_text(img, message, (10, H - 74), 0.6, (0, 255, 0))
        cv2.imshow(WINDOW, img)

        key = cv2.waitKey(15) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break  # window closed with the X
        if key == 255:
            continue
        ch = chr(key).lower()
        n_clips = len(words[wi]["clips"])
        if ch == "q" or key == 27:
            break
        elif ch == " ":
            playing = not playing
            if playing and f >= len(clip) - 1:
                pos = 0.0
        elif ch in ",.":
            playing = False
            pos = float(min(max(f + (1 if ch == "." else -1), 0), len(clip) - 1))
        elif ch in "ad":
            ci = (ci + (1 if ch == "d" else -1)) % n_clips
            open_clip()
        elif ch in "np":
            wi = (wi + (1 if ch == "n" else -1)) % len(words)
            ci = 0
            open_clip()
        elif ch in "+=":
            speed_i = min(speed_i + 1, len(SPEEDS) - 1)
        elif ch in "-_":
            speed_i = max(speed_i - 1, 0)
        elif ch == "b":
            show_body = not show_body
        elif ch == "t":
            show_trail = not show_trail
        elif ch == "x":
            path, word_name = words[wi]["clips"][ci], words[wi]["word"]
            img = render(words[wi], ci, clip, f, False, SPEEDS[speed_i], show_body, show_trail)
            cv2.rectangle(img, (30, 175), (W - 30, 305), (0, 0, 0), -1)
            cv2.rectangle(img, (30, 175), (W - 30, 305), (0, 0, 255), 2)
            put_text(img, f"Delete {path.name}?", (50, 225), 0.7, (0, 0, 255))
            put_text(img, "Y = yes, delete it      any other key = keep it", (50, 275), 0.55)
            cv2.imshow(WINDOW, img)
            answer = cv2.waitKey(0) & 0xFF
            if chr(answer).lower() == "y":
                trashed = delete_clip(path)
                deleted.append((trashed, path, word_name))
                print(f"Deleted {path.name}  (moved to {trashed}; U puts it back)")
                reload(word_name)
                if not words:
                    print("No clips left.")
                    break
                message = f"Deleted {path.name}. U = undo"
                open_clip()
            else:
                message = "Kept the clip."
            message_until = time.time() + 3
        elif ch == "u":
            if deleted:
                trashed, original, word_name = deleted.pop()
                back = restore_clip(trashed, original)
                print(f"Restored {back.name}")
                reload(word_name, back)
                message = f"Restored {back.name}"
                open_clip()
            else:
                message = "Nothing to undo."
            message_until = time.time() + 3
        elif ch == "w":
            img = render(words[wi], ci, clip, f, False, SPEEDS[speed_i], show_body, show_trail)
            put_text(img, "Type the word in the terminal...", (10, H // 2), 0.8, (0, 200, 255))
            cv2.imshow(WINDOW, img)
            cv2.waitKey(1)
            picked = choose(words)
            if picked is None:
                break
            wi, ci = picked
            open_clip()
        last = time.time()  # don't jump ahead after a pause for typing

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
