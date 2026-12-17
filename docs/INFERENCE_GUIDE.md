# RaabtaAI-PSL: guide for the backend team

This guide shows how to run the sign language model in your backend. Read it from top to bottom once. Each step is short.

## 1. What the model does

- The app records one sentence in Pakistani Sign Language.
- MediaPipe Holistic (a free Google tool that finds body, hand and face points in each video frame) turns every frame into 1662 numbers.
- You send those numbers to the model.
- The model answers with one of its 65 known Urdu sentences, or with "no match" when it is not sure.

It does not translate free signing. It only picks from the 65 sentences in `sentence_bank.jsonl`.

## 2. What you get

Download `RaabtaAI-PSL-handshape-model.zip` from the GitHub release `model-handshape-v1`:
https://github.com/hudanoor-a/RaabtaAI-PSL/releases/tag/model-handshape-v1

Inside the zip is one folder, `RaabtaAI-PSL-handshape-model/`:

| File | What it is |
| --- | --- |
| `best.pt` | The trained model (20.6 MB). It also holds every setting the code needs. |
| `model_package.json` | The label of the package: version, default settings and file checksums (a checksum is a fingerprint that shows a file is not broken). |
| `rejection_calibration_stable.json` | The "no match" rule. |
| `sentence_bank.jsonl` | The 65 sentences: number, Urdu text and sign words (glosses). |
| `vocabulary.json` | The 133 sign words the model knows. |
| `normalization_statistics.json`, `feature_schema.json`, `resolved_config.yaml` | Copies of settings inside `best.pt`, for people to read. |
| `README.md` | A one-page summary. |

You do not need any training data.

**Version 1.1.** `RaabtaAI-PSL-handshape-model-v1.1.zip` holds the same model with two fixes turned on (section 5.6). It has one more file, `rejection_calibration_stable_fixes.json`: the "no match" rule used while the fixes are on. Use it the same way as the first zip.

## 3. What to install

Tested with Python 3.12, torch 2.16 (CPU), numpy 2.5 and pyyaml 6.0.

1. Install Python 3.10 or newer.
2. Make a clean environment and turn it on.
3. Install the CPU version of PyTorch (no graphics card needed).
4. Install the two small helpers, numpy and pyyaml.
5. Only for the HTTP server in section 8: install fastapi and uvicorn.
6. Get the code from GitHub.

```bash
python3 -m venv raabta-env                                           # step 2
source raabta-env/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # step 3
pip install numpy pyyaml                                             # step 4
pip install fastapi uvicorn                                          # step 5 (only for HTTP)
git clone https://github.com/hudanoor-a/RaabtaAI-PSL                 # step 6
```

You do not need MediaPipe on the server if the app sends the 1662 numbers.

## 4. Load the model

1. Put the zip (or the unzipped folder) next to your code.
2. Load it once when your server starts. Loading takes about 1.5 seconds.

```python
import sys
sys.path.insert(0, "RaabtaAI-PSL/src")          # the folder you cloned in step 3

from raabta_mvs.model_package import SignLanguageTranslator

translator = SignLanguageTranslator("RaabtaAI-PSL-handshape-model.zip")   # or the unzipped folder
```

The package turns on the right settings by itself:

- The stable "no match" rule is on.
- The hand-shape matcher (an older add-on) is off. The "no match" rule was chosen and tested without it.

If `best.pt` is broken or changed, loading stops with `ModelPackageError`. Download the zip again.

## 5. The input

### 5.1 One row of 1662 numbers per frame

Each frame is one list of 1662 numbers, in this exact order:

| Part | Points | Numbers per point | Positions in the row |
| --- | --- | --- | --- |
| Body (pose) | 33 | 4: x, y, z, visibility | 0 to 131 |
| Left hand | 21 | 3: x, y, z | 132 to 194 |
| Right hand | 21 | 3: x, y, z | 195 to 257 |
| Face | 468 | 3: x, y, z | 258 to 1661 |

- x and y are MediaPipe's normal values: a fraction of the image width and height (0 to 1).
- Use the values exactly as MediaPipe gives them. Do not scale, centre or smooth them.
- **Order matters.** Many online examples put the face before the hands. That order gives wrong answers with no error message. Use body, left hand, right hand, face.
- If the face has 478 points (the "refine face" option), keep only the first 468.
- "Left hand" means the signer's own left hand, as MediaPipe Holistic reports it on a normal (not mirrored) image.

A clip is a list of these rows: `frames[frame_number][value_number]`, shape (frames, 1662).

### 5.2 Missing parts

- If MediaPipe does not find a hand in a frame, send 63 zeros for that hand.
- The same for the body (132 zeros) and the face (1404 zeros).
- Do not guess or copy points from other frames. The model learned with zeros.

Quick check of the order: record a clip with your left hand down out of view. Positions 132 to 194 must be all zeros in those frames.

### 5.3 Frame rate

- The training videos ran at about 30 frames per second. The model was trained on the frames as they were, without changing the speed.
- Send about 30 frames per second if you can.
- Also send the real frame rate (`frames_per_second`), or better the time of each frame (`frame_timestamps`). With version 1.1, a clip with fewer frames is filled back to 30 frames per second (section 5.6). A clip with many more frames (for example 60 per second) is changed to 30 frames per second with a note in `quality_warnings`. That case is not tested, so 30 is safest.

### 5.4 Clip length

- One sentence per clip.
- It is fine to start and end with the hands down. The code cuts the still parts at the start and end.
- After that cut, the clip must have at least 8 frames and at most 600 frames (20 seconds at 30 frames per second). Outside that range the answer is "no match" with the reason `unsupported_sequence_length`.
- Training clips were 23 to 691 frames long, usually about 166 frames (about 5.5 seconds).

### 5.5 Camera

- The signer faces the camera. Both shoulders and both hands must be in the picture.
- Do not flip the image before MediaPipe. If the app shows a mirror image to the user, flip only the preview on screen, not the frames sent to MediaPipe. (In MediaPipe for the web, keep `selfieMode` off.)
- If the frames really are mirrored, or the signer is left-handed, use the mirror switch below.

### 5.6 Two fixes for phone clips (version 1.1)

Version 1.1 turns on two fixes. They change the clip just before the model reads it.

- **Frame fill.** Some phones give fewer than 30 frames per second, or skip frames. The code fills each gap by blending the frames on both sides. It does this only when it knows the timing and frames are missing. Otherwise it changes nothing.
- **Shoulder leveling.** The code turns each frame so the line between the shoulders is flat. This helps when the phone is held at a tilt.

**The app should send the frame timing.** Best: `frame_timestamps`, one time in seconds per frame (this also shows single skipped frames). Or at least `frames_per_second`. Without either, frame fill does nothing for that clip.

```python
answer = translator.translate_landmarks(frames, frame_timestamps=times)  # seconds
answer = translator.translate_landmarks(frames, frames_per_second=15)    # or the rate
```

Over HTTP, add `"frame_timestamps": [...]` or `"frames_per_second": 15` to the request body.

What it changed in our tests (6 test signers, word error): normal clips stayed about the same (2.40% to 2.42%). With 2 of every 3 frames missing: 7.33% to 2.77%. With the phone tilted 15 degrees: about 4.8% to 2.6%.

**How to turn them off:**

- Python: `SignLanguageTranslator(path, frame_fill=False, shoulder_leveling=False)`, or the same two settings in one `translate_landmarks` call.
- HTTP: `"frame_fill": false, "shoulder_leveling": false` in the request body, or start the server with `--no-frame-fill --no-shoulder-leveling`.
- Command line and demo: `--no-frame-fill --no-shoulder-leveling`.

With both off, the model gives exactly the answers of version 1. While leveling is on, the "no match" cut-off comes from `rejection_calibration_stable_fixes.json`. With leveling off, it comes from the old file. The answer has a field `input_fixes` that shows which fixes were on and whether frames were filled.

## 6. The mirror switch

- `mirror_input` flips the clip from left to right before the model reads it. It swaps the left and right hands and mirrors the points.
- Use it for a left-handed signer, or for a camera that gives a mirror image.
- It is off by default. The code never turns it on by itself. Your app decides, for example with a setting the user picks once.
- We checked it on flipped copies of real clips: with the switch on, the answer was the same as for the normal clip (8 of 8 clips). It is not yet tested on real left-handed signers.
- Without the switch, a mirrored clip often gives "no match" or a wrong sentence.

```python
answer = translator.translate_landmarks(frames, frames_per_second=30, mirror_input=True)
```

## 7. Call it from Python

```python
import numpy as np

frames = np.load("clip.npy")          # shape (frames, 1662); a list of lists works too
answer = translator.translate_landmarks(frames, frames_per_second=30)

if answer["no_match"]:
    print("No match:", answer["no_match_reason"])
    print(answer["message_urdu"])     # a ready Urdu message for the user
else:
    print(answer["sentence_id"], answer["urdu_text"], answer["confidence"])
```

Other useful calls:

- `translator.sentences()` gives the list of the 65 sentences (id, Urdu text, glosses).
- `translator.translate_pose_file("clip.npy")` reads a saved clip file.
- `translator.translate_landmarks(frames, include_details=True)` adds a `details` field with every internal score. This helps when you report a problem.

Use one translator per worker process. Do not load the model again for every request.

From the command line (same result, useful for testing):

```bash
python RaabtaAI-PSL/scripts/run_inference.py --model-package RaabtaAI-PSL-handshape-model.zip --pose-file clip.npy
```

## 8. Call it over HTTP

The repo has a small server: `scripts/serve_api.py`. It loads the model once and answers each request.

1. Start the server (command 1 below).
2. Check that it runs (command 2). It answers `{"status":"ok","model_version":"handshape-v1","sentences":65}`.
3. Send one clip with `POST /translate` (the request body and the JavaScript example below).
4. `GET /sentences` lists the 65 sentences.

```bash
# 1. start
python RaabtaAI-PSL/scripts/serve_api.py --model-package RaabtaAI-PSL-handshape-model.zip --host 0.0.0.0 --port 8000
# 2. check
curl http://localhost:8000/health
```

Request body of `POST /translate`:

```json
{
  "frames": [[0.51, 0.32, -0.41, 0.99, "... 1662 numbers ..."], ["... next frame ..."]],
  "frames_per_second": 30,
  "mirror_input": false
}
```

From JavaScript:

```javascript
const response = await fetch("http://SERVER:8000/translate", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ frames: frames, frames_per_second: 30, mirror_input: false }),
});
const answer = await response.json();
```

Notes:

- Round each number to 4 decimal places before sending. On 100 test clips this gave exactly the same answers. It makes a 200-frame request about 2.7 MB instead of 6.9 MB.
- At most 1800 frames per request (answer 413). An empty `frames` list gives answer 422.
- This server has no login and no HTTPS. Put it behind your own backend. Do not open it to the internet as it is.

If you write your own server, copy the idea: load `SignLanguageTranslator` once at start-up, then call `translate_landmarks` for each request.

## 9. The answer

Every call returns the same fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `status` | text | `accepted` (a sentence is shown) or `rejected` (no match). |
| `no_match` | true/false | True when the model gives no sentence. |
| `sentence_id` | text or null | Sentence number in `sentence_bank.jsonl`, for example `"9"`. Null when `no_match` is true. |
| `urdu_text` | text or null | The Urdu sentence to show. Null when `no_match` is true. |
| `glosses` | list of text | The sign words the model read, in order. Shown even with "no match", to help with checking. |
| `confidence` | number or null | From 0 to 1. Higher means more sure. Below 0.94 the answer is "no match". It is a model score, not a true chance. |
| `no_match_reason` | text or null | Why there is no match (see below). |
| `message_urdu` | text or null | A ready Urdu message asking the user to try again. |
| `quality_warnings` | list of text | Notes about the input. |
| `seconds` | number | Time the model took for this clip. |
| `mirror_input` | true/false | Whether the mirror switch was on. |
| `input_fixes` | object | `frame_fill` and `shoulder_leveling`: whether each fix was on. `frames_filled`: true when missing frames were filled (section 5.6). |
| `model_version` | text | `handshape-v1` or `handshape-v1.1`. |

Example:

```json
{"status": "accepted", "no_match": false, "sentence_id": "9", "urdu_text": "آپ کے والد کا نام کیا ہے؟",
 "glosses": ["آپ", "ابو", "نام", "کیا"], "confidence": 0.9999, "no_match_reason": null, "message_urdu": null,
 "quality_warnings": ["hand_source inferred: non-zero hand blocks assumed to be Holistic detections",
                      "frame size unknown: x and y used as normalised (square assumption)"],
 "seconds": 0.125, "mirror_input": false,
 "input_fixes": {"frame_fill": false, "frames_filled": false, "shoulder_leveling": false}, "model_version": "handshape-v1"}
```

The two warnings in this example appear for every clip sent as numbers. They are normal. You can hide them from users.

Reasons for "no match":

| `no_match_reason` | What it means | What the app can do |
| --- | --- | --- |
| `insufficient_confidence` | The model is not sure enough (confidence below 0.94). | Ask the user to sign again. |
| `insufficient_input_quality` | The body was found in less than 70% of frames, or a hand in less than 30%. | Ask the user to step back so hands and shoulders are in view. |
| `unreliable_normalization` | The shoulders were not seen in enough frames. | Same as above. |
| `unsupported_sequence_length` | Fewer than 8 or more than 600 frames after cutting the still parts. | Record one sentence, under 20 seconds. |
| `invalid_input` | The data is not a list of rows with 1662 numbers. | Fix the app code (see section 11). |
| `no_feasible_candidate` | No known sentence fits at all. Rare. | Ask the user to sign again. |

## 10. Speed and memory (CPU only)

Measured on a small cloud server: 2 ARM cores (Neoverse-N1), 11 GB of memory, no graphics card. Real test clips of signers 5 and 7, 40 clips, median 155 frames.

| What | 2 threads (default) | 1 thread |
| --- | --- | --- |
| Load the model once | 1.4 s | 1.4 s |
| One clip, typical (median) | 0.09 s | 0.12 s |
| One clip, slow (95 of 100 are faster) | 0.26 s | 0.16 s |
| Slowest clip seen | 0.40 s | 0.19 s |
| Memory of the whole Python process | about 450 MB | about 430 MB |

- Over HTTP, a 200-frame clip took 0.3 s from request to answer, and a 600-frame clip took 1.0 s. Most of the extra time is reading the large JSON.
- Memory: about 300 MB right after loading (mostly PyTorch itself). Each extra worker process needs the same again.
- To limit CPU use, pass `threads=1`: `SignLanguageTranslator(path, threads=1)` or `--threads 1` for the server.
- A normal laptop or server CPU is enough. A graphics card is not needed.

## 11. Common errors

| What you see | Likely cause | Fix |
| --- | --- | --- |
| `no_match_reason` is `invalid_input`, warning says shape `(N, 1629)` or similar | A row does not have 1662 numbers (often the face has 478 points, or visibility is missing for the body). | Body 33 x 4, hands 21 x 3, face 468 x 3. |
| Sentences are often wrong or "no match", no error | The order is wrong (face before hands), or the left and right hands are swapped, or the image is mirrored. | Use the order in section 5.1. Do the left hand check in 5.2. Use the mirror switch only if the image is really mirrored. |
| Many `insufficient_input_quality` answers | Hands or shoulders leave the picture. | Move the camera back. The whole upper body must be in view. |
| Many `unsupported_sequence_length` answers | Clips are too short, or several sentences in one clip. | Send one full sentence per clip. |
| Worse results with a new phone | A different frame rate. | Record at 30 frames per second, and send `frames_per_second`. |
| `ModelPackageError: ... checksum differs` | The download is broken. | Download the zip again. |
| `ModuleNotFoundError: raabta_mvs` | Python cannot find the code. | Add `RaabtaAI-PSL/src` to `sys.path` (section 4). |
| `ModuleNotFoundError: torch` or `yaml` | Missing installs. | Section 3, steps 3 and 4. |
| HTTP answer 413 | More than 1800 frames in one request. | Send one sentence per request. |
| HTTP answer 422 | The body is not `{"frames": [...]}`, or `frames` is empty. | Check the request body. |

## 12. Limits

- Only the 65 sentences in `sentence_bank.jsonl`. Other signing should give "no match", but this was only simulated (by taking a sentence out of the list). Real new sentences were not tested.
- All 12 signers were filmed with the same kind of recording setup. Other phones, rooms, light or camera angles are not tested.
- Not tested on live phone recordings through the app yet. The first real phone clips should be checked by a person.
- Left-handed signers: only with the mirror switch, and not tested on real left-handed signers.
- One full clip at a time. It is not live and does not split a long video into sentences.
- Frame fill and shoulder leveling were tested on changed copies of real clips (frames taken out, picture turned), not on real phone clips. Clips with many more than 30 frames per second are not tested.

## 13. How good it is, and how we checked the package

- Model: fold 1, seed 1 of the hand-shape model. Trained on signers 1, 3, 4, 6, 9, 10, 11 and 12. Settings picked on signers 2 and 8. Scored once on signers 5 and 7, which it never saw.
- Word error (out of 100 sign words, how many are wrong): 0.94% on signers 2 and 8, 1.29% on signers 5 and 7.
- What a user would see on signers 5 and 7 (1,379 clips): 1,364 correct sentences, 2 wrong sentences, 13 "no match".
- Over all 12 signers (each held out once), this kind of model has 2.7% word error. The old model had 13.7%. Full results: `results/handshape_v1/README.md`.
- Package check: on a separate server we unzipped the package into an empty folder and ran 13 real clips with only the zip and this code. All 13 gave the same sign words, the same best sentence and the same "no match" decision as the saved results.
