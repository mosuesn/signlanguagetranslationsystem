# Sign Language Translation System

Translates signs into Thai words and numbers, live from a webcam.

[MediaPipe](https://github.com/google-ai-edge/mediapipe) finds the points of your hands and body in each frame, and a small PyTorch model looks at the last 2 seconds of those points to recognise the sign. Recognised words build up into a sentence at the bottom of the video.

The included model knows 92 signs, plus a "nothing" class for when you are not signing. A trained model is in the repository, so you can try the translator without recording anything.

## Install

You need a webcam and Python 3.11. The project is developed on Windows, and Thai text on the video uses Windows fonts.

```
git clone https://github.com/mosuesn/signlanguagetranslationsystem.git
cd signlanguagetranslationsystem
python -m pip install mediapipe==0.10.21 torch pillow openpyxl
```

Run it on your own computer, not in a GitHub Codespace: a codespace runs in the cloud and cannot use your webcam.

## Translate

```
python translate_fast.py
```

If the wrong camera opens, or none does, change `CAMERA_INDEX` at the top of `record.py` (0 = first camera, 1 = second).

`translate.py` is the simpler version. It recognises the same signs, but its video is less smooth because every frame waits for MediaPipe.

Click the video window, then use these keys:

| Key | Action |
| --- | --- |
| `Backspace` or `X` | Remove the last word |
| `C` | Clear the sentence |
| `S` | Switch between sentence and single word |
| `T` | Show or hide the top guesses |
| `+` / `-` | Raise or lower the confidence needed |
| `Space` | Pause or resume |
| `Q` | Quit and print the sentence |

### Special rules

- **Large numbers:** 100, 1,000, 10,000 and 1,000,000 only count right after another number, and the two are combined (3 then 100 gives 300).
- **100,000 and 10** look alike, so 100,000 only counts right after a digit from 1 to 9. Otherwise it is read as 10.
- **Hello and sorry** look alike, so when the model finds both likely, it picks hello.

These rules, the confidence level and the speed settings are at the top of `translate.py`. `translate_fast.py` uses the same settings.

## Add signs or train your own model

The recorded clips are not in this repository. Training uses only the clips in your own `data/` folder and replaces the included model, so record every sign you want it to know.

1. **Record clips.** `python record.py` asks for a word and records 2-second clips of it. Also record a word called `nothing` (resting, fidgeting, moving between signs), so the translator can tell when you are not signing.
2. **Record more of every word.** `python record_all.py` walks you through all your words until each has 30 clips. Spread this over several days, with different clothes and lighting.
3. **Check the clips.** `python view_clips.py` plays them back as stick figures and lets you remove bad ones.
4. **Train.** `python train.py` saves the new model in `models/`. A CPU is enough.
5. **Update the word list.** `python update_vocab.py` refreshes `vocabulary.xlsx` with clip counts and progress.

To make clips from a video instead of a webcam, use `python extract_video.py "path\to\video.mp4"`.

Clips hold only hand and body coordinates, not pictures. Git ignores the `data/` folder, so keep your own backup of it.

## Accuracy

The included model got all 194 test clips right. Those clips were set aside from the same recordings it was trained on, so expect more mistakes in live use, especially with a different person, camera or lighting. Most words have only about 10 clips so far.

## Vocabulary

| Category | Signs |
| --- | --- |
| Numbers | 0–9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 1,000, 10,000, 100,000, 1,000,000 |
| Greetings and answers | สวัสดี (hello), ขอโทษ (sorry), สบายดี (fine), โชคดี (good luck), ใช่ (yes), ไม่ใช่ (no) |
| Pronouns | ฉัน (I), เธอ (you), เขา (he / she), พวกเรา (we), พวกเขา (they) |
| Family | พ่อ (father), แม่ (mother), ลูก (son / daughter), พี่ชาย (older brother), พี่สาว (older sister), น้องชาย (younger brother), น้องสาว (younger sister), ปู (father's father), ย่า (father's mother), ตา (mother's father), ยาย (mother's mother), ลุง (parent's older brother), ป้า (parent's older sister), น้าชาย (mother's younger brother), น้าหญิง (mother's younger sister), อาชาย (father's younger brother), อาหญิง (father's younger sister), หลาน (grandchild / niece / nephew) |
| People | ผู้ชาย (man), ผู้หญิง (woman), ผู้ใหญ่ (adult), เด็ก (child), วัยรุ่น (teenager), คนชรา (elderly person), คนหูหนวก (deaf person), คนหูตึง (hard-of-hearing person) |
| Names and language | ชื่อ (name), ชื่อสกุล (surname), ชื่อภาษามือ (sign name), ภาษามือ (sign language) |
| Feelings | กลัว (afraid), ความรัก (love), ความสุข (happiness), คิดถึง (miss someone), ดีใจ (glad), เสียใจ (sad), โกรธ (angry), สงสัย (wonder / doubt), ไม่สบายใจ (upset) |
| Describing | ขยัน (hard-working), ขี้เกียจ (lazy), ง่าย (easy), ยาก (difficult), ป่วย (sick), หิว (hungry), อิ่ม (full) |
| Verbs | จำ (remember), ลืม (forget), ชอบ (like), ไม่ชอบ (dislike), อยาก (want), พบ (meet), เรียน (study), ยิ้ม (smile), หัวเราะ (laugh), ร้องไห้ (cry) |
| Things | เสื้อ (shirt) |

## Files

| File | Purpose |
| --- | --- |
| `translate_fast.py`, `translate.py` | Live translator |
| `record.py`, `record_all.py` | Record clips from the webcam |
| `extract_video.py` | Make clips from a video |
| `view_clips.py` | Play back and delete clips |
| `train.py` | Train the model |
| `sign_model.py` | The model and its input processing, shared by training and translating |
| `update_vocab.py` | Rebuild `vocabulary.xlsx` |
| `start.py` | Small test that shows hand tracking from the camera |
| `models/` | Trained model, word list and confusion matrix |
| `notes.txt` | Notes on signs that are easy to mix up |


# Sign Language Translation System

Translates signs into Thai words and numbers, live from a webcam.

[MediaPipe](https://github.com/google-ai-edge/mediapipe) finds the points of your hands and body in each frame, and a small PyTorch model looks at the last 2 seconds of those points to recognise the sign. Recognised words build up into a sentence at the bottom of the video.

The included model knows 92 signs, plus a "nothing" class for when you are not signing. A trained model is in the repository, so you can try the translator without recording anything.

## Install

You need a webcam and Python 3.11. The project is developed on Windows, and Thai text on the video uses Windows fonts.

```
git clone https://github.com/mosuesn/signlanguagetranslationsystem.git
cd signlanguagetranslationsystem
python -m pip install mediapipe==0.10.21 torch pillow openpyxl
```

Run it on your own computer, not in a GitHub Codespace: a codespace runs in the cloud and cannot use your webcam.

## Translate

```
python translate_fast.py
```

If the wrong camera opens, or none does, change `CAMERA_INDEX` at the top of `record.py` (0 = first camera, 1 = second).

`translate.py` is the simpler version. It recognises the same signs, but its video is less smooth because every frame waits for MediaPipe.

Click the video window, then use these keys:

| Key | Action |
| --- | --- |
| `Backspace` or `X` | Remove the last word |
| `C` | Clear the sentence |
| `S` | Switch between sentence and single word |
| `T` | Show or hide the top guesses |
| `+` / `-` | Raise or lower the confidence needed |
| `Space` | Pause or resume |
| `Q` | Quit and print the sentence |

### Special rules

- **Large numbers:** 100, 1,000, 10,000 and 1,000,000 only count right after another number, and the two are combined (3 then 100 gives 300).
- **100,000 and 10** look alike, so 100,000 only counts right after a digit from 1 to 9. Otherwise it is read as 10.
- **Hello and sorry** look alike, so when the model finds both likely, it picks hello.

These rules, the confidence level and the speed settings are at the top of `translate.py`. `translate_fast.py` uses the same settings.

## Add signs or train your own model

The recorded clips are not in this repository. Training uses only the clips in your own `data/` folder and replaces the included model, so record every sign you want it to know.

1. **Record clips.** `python record.py` asks for a word and records 2-second clips of it. Also record a word called `nothing` (resting, fidgeting, moving between signs), so the translator can tell when you are not signing.
2. **Record more of every word.** `python record_all.py` walks you through all your words until each has 30 clips. Spread this over several days, with different clothes and lighting.
3. **Check the clips.** `python view_clips.py` plays them back as stick figures and lets you remove bad ones.
4. **Train.** `python train.py` saves the new model in `models/`. A CPU is enough.
5. **Update the word list.** `python update_vocab.py` refreshes `vocabulary.xlsx` with clip counts and progress.

To make clips from a video instead of a webcam, use `python extract_video.py "path\to\video.mp4"`.

### Make more training data from one real video

When you only have one video of a real signer per sign, `augment_video.py` turns each video clip into many versions, each with a random scenario: faster or slower signing, a 10–30 FPS camera, lag, signer further away or closer, tilt, dark or bright room, warm or cool light, low-res, blur, grain and compression. MediaPipe runs again on every version, so the model also learns from MediaPipe's real mistakes in bad conditions.

```
python augment_video.py              versions of every clip extract_video.py saved (20 each)
python augment_video.py --preview    also save an .mp4 of each version to check them
python augment_video.py "path\to\sign.mp4" --word สวัสดี    one video that is just one sign
```

Versions go in `data_aug/`, so `record_all.py` and `update_vocab.py` still count only real clips. `train.py` uses them automatically (`--no-aug` to leave them out and compare). They are never used as test clips, and versions of a test clip are left out of training, so the test accuracy stays fair. Each word's `<clip>__aug.json` lists the scenario of every version. `python augment_video.py --help` shows every option, including how to link clips extracted before this script existed.

Versions are still the same person signing, so they don't replace clips of other people.

Clips hold only hand and body coordinates, not pictures. Git ignores the `data/` folder, so keep your own backup of it.

## Accuracy

The included model got all 194 test clips right. Those clips were set aside from the same recordings it was trained on, so expect more mistakes in live use, especially with a different person, camera or lighting. Most words have only about 10 clips so far.

## Vocabulary

| Category | Signs |
| --- | --- |
| Numbers | 0–9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 1,000, 10,000, 100,000, 1,000,000 |
| Greetings and answers | สวัสดี (hello), ขอโทษ (sorry), สบายดี (fine), โชคดี (good luck), ใช่ (yes), ไม่ใช่ (no) |
| Pronouns | ฉัน (I), เธอ (you), เขา (he / she), พวกเรา (we), พวกเขา (they) |
| Family | พ่อ (father), แม่ (mother), ลูก (son / daughter), พี่ชาย (older brother), พี่สาว (older sister), น้องชาย (younger brother), น้องสาว (younger sister), ปู (father's father), ย่า (father's mother), ตา (mother's father), ยาย (mother's mother), ลุง (parent's older brother), ป้า (parent's older sister), น้าชาย (mother's younger brother), น้าหญิง (mother's younger sister), อาชาย (father's younger brother), อาหญิง (father's younger sister), หลาน (grandchild / niece / nephew) |
| People | ผู้ชาย (man), ผู้หญิง (woman), ผู้ใหญ่ (adult), เด็ก (child), วัยรุ่น (teenager), คนชรา (elderly person), คนหูหนวก (deaf person), คนหูตึง (hard-of-hearing person) |
| Names and language | ชื่อ (name), ชื่อสกุล (surname), ชื่อภาษามือ (sign name), ภาษามือ (sign language) |
| Feelings | กลัว (afraid), ความรัก (love), ความสุข (happiness), คิดถึง (miss someone), ดีใจ (glad), เสียใจ (sad), โกรธ (angry), สงสัย (wonder / doubt), ไม่สบายใจ (upset) |
| Describing | ขยัน (hard-working), ขี้เกียจ (lazy), ง่าย (easy), ยาก (difficult), ป่วย (sick), หิว (hungry), อิ่ม (full) |
| Verbs | จำ (remember), ลืม (forget), ชอบ (like), ไม่ชอบ (dislike), อยาก (want), พบ (meet), เรียน (study), ยิ้ม (smile), หัวเราะ (laugh), ร้องไห้ (cry) |
| Things | เสื้อ (shirt) |

## Files

| File | Purpose |
| --- | --- |
| `translate_fast.py`, `translate.py` | Live translator |
| `record.py`, `record_all.py` | Record clips from the webcam |
| `extract_video.py` | Make clips from a video |
| `view_clips.py` | Play back and delete clips |
| `train.py` | Train the model |
| `sign_model.py` | The model and its input processing, shared by training and translating |
| `update_vocab.py` | Rebuild `vocabulary.xlsx` |
| `start.py` | Small test that shows hand tracking from the camera |
| `models/` | Trained model, word list and confusion matrix |
| `notes.txt` | Notes on signs that are easy to mix up |