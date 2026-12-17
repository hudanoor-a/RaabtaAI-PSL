# RaabtaAI-PSL hand-shape model (handshape-v1.1)

This folder is the trained sign language model, ready to use. It turns one clip of Pakistani Sign Language into one of 65 known Urdu sentences, or says "no match".

The full guide for backend developers is `docs/INFERENCE_GUIDE.md` in the GitHub repo hudanoor-a/RaabtaAI-PSL.

## What is in this folder

| File | What it is |
| --- | --- |
| `best.pt` | The trained model. It also holds every setting the code needs. |
| `model_package.json` | The label for this folder: model version, defaults and file checksums (a checksum is a fingerprint that shows a file is not broken). |
| `rejection_calibration_stable_fixes.json` | The "no match" rule used by default (with the two fixes on). If the model's score is below the cutoff, the answer is "no match". |
| `rejection_calibration_stable.json` | The older "no match" rule. It is used only when shoulder leveling is turned off. |
| `sentence_bank.jsonl` | The 65 sentences the model knows: sentence number, Urdu text and sign words (glosses). |
| `vocabulary.json` | The 133 sign words (glosses) the model can output. |
| `normalization_statistics.json` | Numbers used to scale the input. Copied from `best.pt`, for reading only. |
| `feature_schema.json` | How the 1662 input numbers are turned into the 391 numbers the model reads. For reading only. |
| `resolved_config.yaml` | The full training settings, for reading only. |

The code reads only `best.pt`, `model_package.json` and the "no match" rules. The other files are copies for people to read.

## How to use it (short)

1. Get the code: `git clone https://github.com/hudanoor-a/RaabtaAI-PSL`.
2. Install Python 3.10 or newer, then `pip install torch numpy pyyaml` (the CPU version of torch is enough).
3. In Python:

```python
import sys; sys.path.insert(0, "RaabtaAI-PSL/src")
from raabta_mvs.model_package import SignLanguageTranslator

translator = SignLanguageTranslator("RaabtaAI-PSL-handshape-model-v1.1")   # this folder, or the .zip
answer = translator.translate_landmarks(frames, frames_per_second=30)  # frames: one row of 1662 numbers per video frame
print(answer["no_match"], answer["sentence_id"], answer["urdu_text"])
```

## The input in one line

One row of 1662 numbers per frame from MediaPipe Holistic, in this order: body (values 0 to 131), left hand (132 to 194), right hand (195 to 257), face (258 to 1661). A hand that was not seen is all zeros. About 30 frames per second. One sentence per clip.

## Two fixes, on by default (new in v1.1)

- **Frame fill.** If the phone gives fewer frames than 30 per second, or drops some frames, the code fills the gaps by blending the frames on each side. It needs to know the timing, so send `frames_per_second` or `frame_timestamps` (one time in seconds per frame). Without timing, or with no missing frames, it does nothing.
- **Shoulder leveling.** Each frame is turned so the line between the shoulders is flat. This helps when the phone is tilted.
- To turn them off: `frame_fill=False` and `shoulder_leveling=False` (in `SignLanguageTranslator(...)` or in one call). With both off the model works exactly like v1.
- On normal clips the results stay about the same. With 2 of every 3 frames missing, correct answers rose from 82-85% to 96% in our tests. With a 15 degree tilt they rose from about 94% to about 96-97%.

## How good it is

- Trained on signers 1, 3, 4, 6, 9, 10, 11 and 12. Settings picked on signers 2 and 8. Scored once on signers 5 and 7.
- Word error (out of 100 sign words, how many are wrong): 0.94% on signers 2 and 8, 1.29% on signers 5 and 7.
- What the app shows on signers 5 and 7 (1,379 clips): 1,364 correct, 2 wrong, 13 "no match" without the fixes; 1,363 correct, 3 wrong, 13 "no match" with them.
- Over all 12 signers (3 folds, every signer held out once), this kind of model has 2.7% word error. The old model had 13.7%.

## Limits

- It only knows the 65 sentences in `sentence_bank.jsonl`. Anything else should give "no match", but this was only simulated.
- All training videos come from one recording setup. New phones, rooms or light are not tested.
- Left-handed signing, or a camera that gives a mirror image, needs the "mirror input" switch (`mirror_input=True`). It is off by default and is never turned on by itself. It was checked on flipped copies of normal clips, not on real left-handed signers.
- One full clip at a time. It is not live and does not split long videos into sentences.
