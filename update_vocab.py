"""
update_vocab.py - rebuild vocabulary.xlsx from what is actually recorded and trained.

    python update_vocab.py

Run it after recording or training. One row per word folder in data/, filled in from the files:
    Sign type        Static / Movement (from the clip names; clips recorded the other way are flagged)
    Uses             Hands only / Hands + body (data/<word>/info.json)
    Clips recorded   clips in data/<word>/
    Target clips     TARGET from record_all.py (x3 for "nothing")
    Status           Not started / In progress / Done (Excel works it out)
    Clips in model   clips the current model was trained with (models/labels.json); 0 = not in it yet
The yellow columns (English, Category, Notes) are yours: they are kept from the existing
sheet, matched by the word, so type in them freely and run this again.
Close vocabulary.xlsx in Excel first, or it cannot be saved.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

try:
    from openpyxl import Workbook, load_workbook
    from openpyxl.formatting.rule import CellIsRule, FormulaRule
    from openpyxl.styles import Font, PatternFill
except ModuleNotFoundError:
    sys.exit("openpyxl is missing:  pip install openpyxl")

from record import DATA_DIR, clip_count, is_transition_class, load_uses_body, slug
from record_all import EXTRA_WORDS, TARGET, words_in_recording_order

VOCAB_PATH = Path("vocabulary.xlsx")
LABELS_PATH = Path("models/labels.json")
SHEET = "Vocabulary"
KEPT = ["English", "Category", "Notes"]     # typed by you, kept between runs
COLUMNS = ["#", "Word", "English", "Category", "Sign type", "Uses", "Clips recorded", "Target clips",
           "Status", "Clips in model", "Notes"]
WIDTHS = [5, 16, 30, 20, 26, 14, 15, 13, 13, 15, 60]
HEADER = PatternFill("solid", fgColor="1F3864")
YOURS = PatternFill("solid", fgColor="FFF2CC")


def sign_type(word):
    names = [p.name for p in (DATA_DIR / slug(word)).glob("*.npy")]
    static = sum("_static_" in n for n in names)
    move = sum("_move_" in n for n in names)
    if not names:
        return ""
    kind, other, other_name = ("Static", move, "movement") if static > move else ("Movement", static, "static")
    return kind + (f" ({other} {other_name} clip{'s' * (other > 1)})" if other else "")


def kept_values():
    """{word: {column: value}} for the columns you type in, from the existing sheet."""
    try:
        ws = load_workbook(VOCAB_PATH)[SHEET]
    except (OSError, KeyError):
        return {}
    header = [c.value for c in ws[1]]
    if "Word" not in header:
        return {}
    word_col = header.index("Word")
    cols = {name: header.index(name) for name in KEPT if name in header}
    kept = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[word_col] is not None:
            kept[str(row[word_col])] = {name: row[i] for name, i in cols.items() if row[i] is not None}
    return kept


def order(row):
    """Grouped by category (blank last, "nothing" at the very end); numbers in number order."""
    word, category = row["word"], row.get("Category") or ""
    return (is_transition_class(word), category == "", category,
            (0, int(word), "") if word.isdigit() else (1, 0, word))


def main():
    model = json.loads(LABELS_PATH.read_text(encoding="utf-8")) if LABELS_PATH.exists() else {}
    in_model = model.get("clips_per_word", {})
    kept = kept_values()

    words = words_in_recording_order()
    words += [w for w in EXTRA_WORDS if w not in words]
    rows = []
    for word in words:
        uses_body = load_uses_body(word)
        rows.append({
            "word": word,
            "type": sign_type(word),
            "uses": "" if uses_body is None else ("Hands + body" if uses_body else "Hands only"),
            "clips": clip_count(word),
            "target": TARGET * EXTRA_WORDS.get(word, 1),
            "in_model": in_model.get(word, 0),
            **{name: "" for name in KEPT},
            **kept.get(word, {}),
        })
    rows.sort(key=order)

    wb = Workbook()
    ws = wb.active
    ws.title = SHEET
    ws.append(COLUMNS)
    for r, row in enumerate(rows, start=2):
        ws.append([r - 1, row["word"], row["English"], row["Category"], row["type"], row["uses"], row["clips"],
                   row["target"], f'=IF(G{r}=0,"Not started",IF(G{r}>=H{r},"Done","In progress"))',
                   row["in_model"], row["Notes"]])
        for col in "CDK":
            ws[f"{col}{r}"].fill = YOURS
    last = len(rows) + 1
    for cell in ws[1]:
        cell.fill, cell.font = HEADER, Font(bold=True, color="FFFFFF")
    for k, width in enumerate(WIDTHS):
        ws.column_dimensions[chr(ord("A") + k)].width = width
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:K{last}"
    status = f"I2:I{last}"
    for text, color in (("Done", "C6EFCE"), ("In progress", "FFEB9C"), ("Not started", "F2F2F2")):
        ws.conditional_formatting.add(status, CellIsRule(operator="equal", formula=[f'"{text}"'],
                                                         fill=PatternFill("solid", fgColor=color)))
    ws.conditional_formatting.add(f"J2:J{last}", FormulaRule(formula=["J2<G2"],
                                                             fill=PatternFill("solid", fgColor="F8CBAD")))

    s = wb.create_sheet("Summary")
    v = lambda col: f"Vocabulary!{col}2:{col}{last}"  # noqa: E731
    s.append(["Progress summary"])
    s.append([])
    s.append(["Metric", "Value"])
    for metric, value in [
        ("Words (incl. nothing)", f"=COUNTA({v('B')})"),
        ("Words done", f'=COUNTIF({v("I")},"Done")'),
        ("Words in progress", f'=COUNTIF({v("I")},"In progress")'),
        ("Words not started", f'=COUNTIF({v("I")},"Not started")'),
        ("Static signs", f'=COUNTIF({v("E")},"Static*")'),
        ("Movement signs", f'=COUNTIF({v("E")},"Movement*")'),
        ("Hands-only signs", f'=COUNTIF({v("F")},"Hands only")'),
        ("Total clips recorded", f"=SUM({v('G')})"),
        ("Total clips targeted", f"=SUM({v('H')})"),
        ("Overall recording progress", "=IF(B12=0,0,B11/B12)"),
        ("Words in the model", f'=COUNTIF({v("J")},">0")'),
        ("Words with new clips since training", f"=SUMPRODUCT(--({v('J')}<{v('G')}))"),
        ("Model trained", model.get("trained", "no model yet")),
        ("Model test accuracy", model.get("test_accuracy", "")),
        ("Sheet updated", datetime.now().strftime("%Y-%m-%d %H:%M")),
    ]:
        s.append([metric, value])
    s["A1"].font = Font(bold=True, size=14)
    for cell in s[3]:
        cell.fill, cell.font = HEADER, Font(bold=True, color="FFFFFF")
    s["B13"].number_format = s["B17"].number_format = "0%"
    s.column_dimensions["A"].width, s.column_dimensions["B"].width = 38, 22

    g = wb.create_sheet("Guide")
    for line in [
        "How to use this sheet",
        "Rebuild it with:  python update_vocab.py   (after recording or training; close it in Excel first).",
        "Yellow cells (English, Category, Notes) are yours: they are kept when the sheet is rebuilt.",
        "Every other column comes from data/ and models/labels.json, so edits there are overwritten.",
        "Sign type: from how the clips were recorded (M = Movement, S = Static). "
        "'(2 static clips)' means a few clips were recorded the other way: check them with view_clips.py.",
        f"Target clips: {TARGET} per word (TARGET in record_all.py), 3x for 'nothing'.",
        "Clips in model: clips the current model learned from. Orange = more clips recorded since: "
        "run python train.py.",
        "New words appear at the bottom with blank yellow cells: fill them in and rebuild to sort them.",
    ]:
        g.append([line])
    g["A1"].font = Font(bold=True, size=14)
    g.column_dimensions["A"].width = 120

    try:
        wb.save(VOCAB_PATH)
    except PermissionError:
        sys.exit(f"Could not save {VOCAB_PATH}: close it in Excel and run this again.")
    done = sum(r["clips"] >= r["target"] for r in rows)
    clips, target = sum(r["clips"] for r in rows), sum(r["target"] for r in rows)
    stale = sum(r["in_model"] < r["clips"] for r in rows)
    print(f"Updated {VOCAB_PATH}: {len(rows)} words, {done} done, {clips}/{target} clips ({clips / target:.0%}).")
    if stale:
        print(f"{stale} words have new clips since the model was trained: run python train.py")


if __name__ == "__main__":
    main()
