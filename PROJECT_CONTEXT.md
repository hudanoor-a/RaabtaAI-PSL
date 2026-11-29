# Project context — Raabta AI (RaabtaAI-PSL)

Final-year project: continuous Pakistani Sign Language (PSL) recognition with closed-set Urdu sentence retrieval.

## Scope of the current milestone (Minimum Viable System)

- Input: a complete PSL signing clip (video, or poses already extracted).
- MediaPipe Holistic landmarks (1,662 values per frame) → compact global pose representation → single-stream
  TCN-BiLSTM-CTC recogniser → gloss sequence → CTC-likelihood matching against a verified sentence bank → Urdu
  sentence, or an explicit rejection. Optional Urdu speech.
- This is **vocabulary-constrained recognition + closed-set retrieval**, not open translation. Offline
  complete-clip inference, not streaming.
- Out of scope now: multi-stream encoders, GCNs (CTR-GCN is planned next: the spatial encoder is modular),
  Conformers, auxiliary CTC, self-distillation, mBART/mT5/LLM translation, mobile deployment, ArSL training.

## Data

| Dataset | Role | Notes |
| --- | --- | --- |
| PSL | target | professionally verified recordings; planning estimate ~12 signers, ~65 sentences, ~7,200 clips (real counts come from the manifests) |
| Isharah-1000 | cross-lingual pretraining (Saudi SL) | own vocabulary and head; frame folders with unknown frame rate |
| ArabSign (arsl) | extraction validation only | no ArSL training in the MVS |

All three were extracted on Kaggle before. The improved extraction was merged into `main` (PR #2, commit `ad5771e`: hand gate
over the signing span, no hand retry, reuse of earlier extractions); the three team members extract in parallel. Extraction + validation deadline: Tuesday evening; full training starts Tuesday night.

## Repository architecture

| Package / folder | Job |
| --- | --- |
| `src/raabta_pose_extraction/` | MediaPipe extraction, hand recovery, quality gates, Kaggle chain — version `ad5771e` from `main`; not modified by the MVS work |
| `src/raabta_mvs/` | everything downstream (no MediaPipe import): pose reading, extraction validation, manifests, annotations, splits, preprocessing, features, model, training, transfer, decoding, sentence matching, evaluation, inference, preflight |
| `scripts/` | command-line entry points (one per workflow step) |
| `configs/` | `pose_extraction.yaml` (frozen), `mvs_*.yaml` training configurations |
| `notebooks/` | Kaggle notebooks (thin: settings cell + calls into the packages) |
| `proposals/` | extraction improvements drafted but NOT applied (awaiting review of the running extraction) |
| `docs/` | detailed documentation |

## Constraints

- Kaggle: Save & Run All must work; 12-hour sessions; `/kaggle/input` read-only; outputs only survive in a saved
  version; GPU PyTorch preinstalled (never reinstalled). MediaPipe 0.10.21 needs Python 3.12 in its own venv.
- Signer-independent evaluation; no fitting of statistics, thresholds or hyperparameters on held-out signers.
- No fabricated annotations, metrics or results; synthetic data only in tests and clearly labelled.
- Naming conventions: `naming_conventions.md` (full words, units in names, no utils.py).
