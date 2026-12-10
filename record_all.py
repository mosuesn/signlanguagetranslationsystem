"""
record_all.py - guided recording: walks you through EVERY word, in the order you first
recorded them, until each one has enough clips.

    python record_all.py              rounds of 10: every word to 10 clips, then 20, then 30
    python record_all.py --step 30    go straight to 30 clips per word in one pass
    python record_all.py --target 50  aim for 50 clips per word instead of 30

Rounds: 30 clips recorded in one sitting all look alike (same clothes, light, position).
Taking every word to 10, then coming back another day for the next 10, gives the model
the variety it needs. Stop any time with Q: the next run continues where you left off,
because it counts the clips already in data/.

The word list is every word folder in data/ (ordered by when its first clip was recorded),
plus EXTRA_WORDS below ("nothing", which the live translator needs, at 3x the clips).

Same window and keys as record.py, plus:
    SPACE  record this word the way you usually do (M or S, worked out from its clips)
    N / P  next / previous word in the list (skip one for now, or go back)
A word moves on to the next one by itself when it reaches this round's goal.
"""

import argparse
import json

import record
from record import DATA_DIR, clip_count, is_transition_class, load_uses_body, usual_mode

# ---------------- settings you can change ----------------
TARGET = 30                 # clips per word in the end
STEP = 10                   # clips added per word in each round
EXTRA_WORDS = {"nothing": 3}  # words to add even if not recorded yet: how many times TARGET
SECONDS_PER_CLIP = 5        # rough time per clip (2 s recording + countdown + reset), for the time estimate
# ---------------------------------------------------------


def words_in_recording_order():
    """Every word in data/, ordered by when its first clip was saved."""
    found = []
    for folder in DATA_DIR.iterdir() if DATA_DIR.exists() else []:
        files = list(folder.glob("*.npy")) if folder.is_dir() else []
        if not files:
            continue
        word = folder.name
        try:
            word = json.loads((folder / "info.json").read_text(encoding="utf-8")).get("word", word)
        except (OSError, ValueError):
            pass
        found.append((min(f.stat().st_mtime for f in files), word))
    return [word for _, word in sorted(found)]


class Guide:
    """Keeps track of which word is next and how many clips each one still needs."""

    def __init__(self, words, multipliers, target, step):
        self.words = words
        self.mult = multipliers
        self.target = target
        self.uses_body = [load_uses_body(w) is not False for w in words]  # unknown -> hands + body
        self.counts = [clip_count(w) for w in words]
        lowest = min(c / m for c, m in zip(self.counts, self.mult))
        self.level = min(target, (int(lowest // step) + 1) * step)     # this round's goal
        self.goals = [self.level * m for m in self.mult]
        self.index = self._next_needed(0) or 0

    # ---- progress ----
    @property
    def finished(self):
        return all(c >= g for c, g in zip(self.counts, self.goals))

    def _next_needed(self, start):
        n = len(self.words)
        for k in range(n):
            i = (start + k) % n
            if self.counts[i] < self.goals[i]:
                return i
        return None

    def clips_left(self):
        return sum(max(0, g - c) for c, g in zip(self.counts, self.goals))

    def words_left(self):
        return sum(c < g for c, g in zip(self.counts, self.goals))

    # ---- called by record.main ----
    def current(self):
        return self.words[self.index], self.uses_body[self.index]

    def saved(self, word):
        """A clip was saved. Returns True if this word is done and we moved on (or all finished)."""
        i = self.words.index(word)
        self.counts[i] = clip_count(word)
        if i != self.index or self.counts[i] < self.goals[i]:
            return False
        nxt = self._next_needed(i + 1)
        if nxt is not None:
            self.index = nxt
        return True

    def removed(self, word):
        """A clip was undone: recount it and go back to that word."""
        self.index = self.words.index(word)
        self.counts[self.index] = clip_count(word)

    def move(self, step):
        self.index = (self.index + step) % len(self.words)

    def status(self):
        i, word = self.index, self.words[self.index]
        c, g = self.counts[i], self.goals[i]
        lines = [
            (f"Word {i + 1}/{len(self.words)}: {word}  [{'HANDS + BODY' if self.uses_body[i] else 'HANDS ONLY'}]",
             0.8, (0, 255, 255)),
            (f"{c}/{g} clips" + ("  - done, press N for the next word" if c >= g else ""),
             0.7, (0, 255, 0) if c >= g else (255, 255, 255)),
            (f"Round to {self.level}: {self.clips_left()} clips left in {self.words_left()} words", 0.5, (255, 255, 255)),
        ]
        if is_transition_class(word):
            lines.append(("Do anything that is NOT a sign: rest, scratch, fidget, start/stop moving",
                          0.5, (0, 200, 255)))
        return lines

    def announce(self):
        i, word = self.index, self.words[self.index]
        c, g = self.counts[i], self.goals[i]
        how = "MOVE (countdown)" if usual_mode(word) == "move" else "STATIC"
        text = f"\n[{i + 1}/{len(self.words)}] {word}: {c}/{g} clips"
        text += f" ({g - c} to go). SPACE records {how}." if c < g else " (already done)."
        if is_transition_class(word):
            text += ("\n  'nothing' = everything that is NOT a sign: hands resting, scratching your face,"
                     "\n  fixing hair, hands half raised, moving between signs. Vary it as much as you can.")
        return text

    def summary(self):
        left = [(w, c, g) for w, c, g in zip(self.words, self.counts, self.goals) if c < g]
        if not left:
            if self.level >= self.target:
                return (f"\nEvery word has {self.target}+ clips. Now train: python train.py")
            return (f"\nRound complete: every word has {self.level}+ clips.\n"
                    f"Next round (to {min(self.target, self.level + STEP)}): run record_all.py again, "
                    f"ideally another day / other clothes / other light.")
        lines = [f"\nStopped. {len(left)} words still need clips for the round to {self.level}:"]
        lines += [f"  {w}: {c}/{g}" for w, c, g in left]
        lines.append("Run record_all.py again to continue where you left off.")
        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Record every word until each has enough clips.")
    parser.add_argument("--target", type=int, default=TARGET, help=f"clips per word in the end (default {TARGET})")
    parser.add_argument("--step", type=int, default=STEP, help=f"clips per word per round (default {STEP})")
    args = parser.parse_args()
    if args.target < 1 or args.step < 1:
        parser.error("--target and --step must be at least 1")

    words = words_in_recording_order()
    for extra in EXTRA_WORDS:
        if extra not in words:
            words.append(extra)
    if not words:
        print("No words yet. Record some with record.py first.")
        return
    multipliers = [EXTRA_WORDS.get(w, 1) for w in words]
    guide = Guide(words, multipliers, args.target, args.step)

    if guide.finished:
        print(guide.summary())
        return
    minutes = guide.clips_left() * SECONDS_PER_CLIP / 60
    print(f"{len(words)} words, in the order you first recorded them.")
    print(f"This round: every word to {guide.level} clips (final target {args.target}).")
    print(f"{guide.clips_left()} clips to record in {guide.words_left()} words, about {minutes:.0f} minutes.")
    print("Click the video window, then press SPACE to record. Q stops (progress is kept).")
    record.main(guide=guide)


if __name__ == "__main__":
    main()
