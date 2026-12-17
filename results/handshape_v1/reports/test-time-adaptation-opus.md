# Per-signer test-time adaptation (transductive, a separate number)

Date: 2026-12-16. Code: branch `helm/test-time-adaptation` (from `helm/full-handshape` 8f47a2f), worktree `/tmp/raabta-tta`. Not pushed.
Kaggle runs used code commit `b19e952` (private dataset `justletmehaveaname/raabta-psl-code-tta`). Later commits only change the kernel builder.

## Result first

This number is TRANSDUCTIVE. The model adapts to each new signer's own unlabelled clips. It must sit next to the normal number, never replace it.

1. **a2 checkpoints (the new hand-shape runs, folds 0, 1, 2): it helps a little in points, a lot in relative terms.** Settings chosen on the 6 validation signers only; the 6 test signers scored once.
   - Validation signers: mean WER 3.1% -> 2.3%. Test signers: mean WER 2.3% -> 1.7%, all 6 better.
   - Largest gains on the hardest signers: signer 10 10.5 -> 8.7, signer 11 6.3 -> 5.2, signer 1 4.7 -> 2.4, signer 7 2.1 -> 1.2.
   - Bank-sentence WER with the no-match rule on test: 8.0% -> 6.4%; clips shown 92.5% -> 94.0%.
2. **v2 checkpoints (folds 0, 1, 2): it helps more, because there is more to fix.** Same protocol.
   - Validation signers: mean WER 15.6% -> 13.3% (all 6 better).
   - Test signers: mean WER 14.5% -> 13.0% (5 of 6 better; signer 5 is 0.3 points worse).
   - Hard signers gain most: signer 1 31.8 -> 25.2, signer 7 29.5 -> 25.9, signer 10 24.5 -> 22.2, signer 11 15.9 -> 13.9.
   - The no-match rule shows more correct sentences after adaptation: the share of clips shown goes 71.5% -> 76.6% on test, and the bank-sentence WER with the rule goes 30.5% -> 25.6%.
3. **Cost: about 3 to 6 CPU minutes per signer** on one VM core (aarch64, 1 thread), all steps included (frozen scoring, two adaptation rounds, new scoring). No GPU.
4. **Chosen setting (frozen before test), the same for both arms, each chosen on its own validation signers:** margin 10, 60 Adam steps, learning rate 0.01, only the LayerNorm gains and biases after the graph encoder (1,536 numbers). Frozen at 22:59 UTC (v2) and 23:36 UTC (a2), before each test run.

**Warning about a2.** a2 (hand shape) gives about 1% to 5% WER on unseen signers (fold 1: validation 0.9%, test 1.3%). a0 in the same fold 1 Kaggle session, same split and same code, gives validation 12.1% and test 15.3% (I checked a0 for fold 1 only). A tenfold drop from one feature change is hard to believe. I read the hand-shape feature code and found nothing that reads a label or a file name. I did not check further. Please check a2 independently before anyone uses its numbers.

## Rules followed

- Validation signers only for every choice. Test signers were scored once, with the frozen settings file. The script refuses a second test run into the same folder.
- Cross-fitting: no clip teaches the model its own answer. Each signer's clips are split by take number (odd takes, even takes). The model adapts on the even takes and scores only the odd takes; then it is reset, adapts on the odd takes and scores only the even takes. The two halves are combined. The split uses file metadata, never a label.
- Weights are restored exactly after each signer (checked after every setting).
- No bank matcher is used, so no templates are involved.
- Bank-sentence WER is reported without and with the fold's no-match rule (thresholds calibrated on validation by the normal evaluation, unchanged). A refused clip counts as an empty answer.
- The "before" numbers reproduce the saved normal evaluation exactly: on all 4,136 test clips of each arm (v2 and a2) the frozen model gives the same words, the same best sentence and the same accept decision as the saved predictions.

## Method

For one unseen signer, with no labels:
1. Score every clip with the frozen model: greedy words and the CTC score of each of the 65 bank sentences.
2. Keep clips whose best sentence beats the second best by at least the margin (log-likelihood units). Clips the normal rule would refuse for input quality (tier C, unreliable normalisation) are never used.
3. The best sentence's glosses become the CTC target of that clip (a pseudo-label).
4. Update only a few numbers for a few Adam steps (batch 16, gradient clip 1.0, dropout off, fixed seed).
5. Score again (cross-fitted, see above). Then restore the weights.

Parameter groups tried:
| Group | What moves | Numbers (v2) |
| --- | --- | --- |
| temporal_norm | LayerNorms after the graph encoder (2 temporal blocks, BiLSTM output) | 1,536 |
| temporal_norm_head | the same plus the output layer | about 40,000 |
| norm | every LayerNorm, graph encoder and hand-shape branch included | 1,920 (v2) |
| norm_head | the same plus the output layer | about 40,000 |

Why these: the gap between signers looks like a shift in feature statistics (body proportions, hand size, tempo, lost hands). LayerNorm gains and biases rescale and shift each channel, which is the classic way to absorb such a shift (Tent). They are too few to memorise wrong labels. The output layer was tested because it can learn signer-specific gloss biases, but it also learns wrong labels fastest. When the graph encoder is frozen, its output is computed once per clip and reused, which makes the cheap groups about 4 to 5 times faster on a CPU.

Validation grid: 26 settings. Cheap groups: margin 40, 20, 10 x (20 steps, lr 0.001), (60, 0.001), (60, 0.003), (60, 0.01). Full-depth groups: margin 20, 30 steps, lr 0.001 (they cost about 8 to 16 CPU minutes per signer each). Choice rule: lowest mean validation greedy WER over the 6 validation signers, each signer equal; ties to the milder setting; no adaptation if nothing beats it.

## v2 results (checkpoints from `raabta-psl-stja-v2-folds-0-1` and `raabta-psl-stja-v2-fold-2`)

WER in %. "Before" is the normal number. "Shown" is the share of clips the app would show a sentence for (no-match rule passed). Pseudo-labels: count (share of the signer's clips, share correct). CPU seconds: one VM core; for validation rows only the adaptation and new scoring (the frozen scoring is shared between settings); for test rows the whole per-signer step.

| Partition | Fold | Signer | Clips | Model words WER | Bank sentence WER | Bank sentence with no-match rule | Shown % | Pseudo-labels | CPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation | 0 | 1 | 655 | 31.8 -> 25.2 | 26.6 -> 22.0 | 54.9 -> 42.6 | 48.9 -> 61.1 | 390 (0.60, 0.88) | 73 |
| validation | 0 | 6 | 705 | 7.5 -> 6.6 | 6.1 -> 5.4 | 18.2 -> 16.5 | 82.3 -> 84.7 | 601 (0.85, 0.98) | 214 |
| validation | 1 | 2 | 686 | 7.8 -> 7.3 | 5.8 -> 5.7 | 16.3 -> 14.0 | 84.3 -> 86.7 | 609 (0.89, 0.98) | 193 |
| validation | 1 | 8 | 788 | 18.1 -> 15.9 | 13.8 -> 11.7 | 40.1 -> 35.4 | 60.0 -> 65.1 | 542 (0.69, 0.96) | 92 |
| validation | 2 | 3 | 716 | 4.0 -> 3.0 | 2.5 -> 2.4 | 10.0 -> 6.5 | 90.8 -> 93.8 | 694 (0.97, 0.98) | 123 |
| validation | 2 | 10 | 647 | 24.5 -> 22.2 | 20.9 -> 19.3 | 43.6 -> 37.5 | 59.7 -> 65.1 | 460 (0.71, 0.93) | 251 |
| **validation mean** | | 6 signers | | **15.6 -> 13.3** | 12.6 -> 11.1 | 30.5 -> 25.4 | 71.0 -> 76.1 | | |
| test | 0 | 9 | 800 | 18.5 -> 17.7 | 14.8 -> 13.8 | 35.3 -> 32.7 | 67.4 -> 69.9 | 586 (0.73, 0.92) | 207 |
| test | 0 | 12 | 650 | 6.0 -> 4.6 | 3.7 -> 3.6 | 17.0 -> 13.1 | 83.4 -> 87.1 | 565 (0.87, 0.98) | 217 |
| test | 1 | 5 | 681 | 8.6 -> 8.9 | 7.0 -> 7.8 | 19.5 -> 16.8 | 82.5 -> 86.3 | 593 (0.87, 0.97) | 222 |
| test | 1 | 7 | 698 | 29.5 -> 25.9 | 23.3 -> 21.4 | 59.9 -> 49.9 | 43.3 -> 51.7 | 409 (0.59, 0.92) | 178 |
| test | 2 | 4 | 654 | 8.4 -> 7.0 | 5.5 -> 5.2 | 22.0 -> 16.8 | 80.4 -> 85.5 | 578 (0.88, 0.96) | 232 |
| test | 2 | 11 | 653 | 15.9 -> 13.9 | 14.1 -> 12.0 | 29.5 -> 24.5 | 72.1 -> 79.0 | 536 (0.82, 0.94) | 312 |
| **test mean** | | 6 signers | | **14.5 -> 13.0** | 11.4 -> 10.6 | 30.5 -> 25.6 | 71.5 -> 76.6 | | |

Verified-only greedy WER on test (label exclusion list): signer 9 18.5 -> 17.6, 12 4.6 -> 3.8, 7 29.4 -> 25.7, 5 8.6 -> 8.9, 4 8.4 -> 7.0, 11 12.5 -> 10.7.
Wall time per test signer: 3.3 to 5.8 minutes (one worker, one thread, two workers side by side on the 2-core VM).

### What the v2 validation grid shows (mean WER over the 6 validation signers; no adaptation 15.6)
| Setting | Mean WER |
| --- | --- |
| margin 10, 60 steps, lr 0.01, temporal norms (chosen) | 13.35 |
| margin 10, 60 steps, lr 0.003, temporal norms + output layer | 13.46 |
| margin 20, 60 steps, lr 0.01, temporal norms | 13.59 |
| margin 20, 30 steps, lr 0.001, all norms (full depth) | 14.35 |
| margin 40, any steps and rates, temporal norms | 15.3 to 15.6 |
| margin 40, 60 steps, lr 0.01, temporal norms + output layer | 29.97 (collapse) |

- More pseudo-labels beat cleaner ones. Margin 10 keeps 60% to 97% of a signer's clips at 88% to 98% correct; margin 40 keeps 12% to 52% at 100% correct and barely helps.
- Confident clips already have near-zero loss, so small learning rates move almost nothing. The gain comes from the shift learned on the confident clips carrying over to the unsure ones.
- The output layer with few labels and a strong rate collapses (30% WER). Norm-only settings never made the validation mean worse than no adaptation, but single signers can get up to 0.9 points worse at margin 40.
- Full-depth norms (graph encoder included) cost about 5 to 8 times more CPU and gave less at the one point tried.

## a2 results (checkpoints from `raabta-v3-handshape-fold-0`, `-fold-1` and the dataset `raabta-v3-handshape-a2-fold-2-colab`)

Same columns as the v2 table.

| Partition | Fold | Signer | Clips | Model words WER | Bank sentence WER | Bank sentence with no-match rule | Shown % | Pseudo-labels | CPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation | 0 | 1 | 655 | 4.7 -> 2.4 | 0.9 -> 0.9 | 9.9 -> 3.8 | 92.2 -> 96.2 | 593 (0.91, 1.00) | 68 |
| validation | 0 | 6 | 705 | 0.9 -> 0.8 | 0.2 -> 0.3 | 0.8 -> 0.8 | 99.2 -> 99.3 | 686 (0.97, 1.00) | 189 |
| validation | 1 | 2 | 686 | 1.0 -> 0.7 | 0.3 -> 0.3 | 3.2 -> 1.3 | 95.9 -> 98.4 | 674 (0.98, 1.00) | 117 |
| validation | 1 | 8 | 788 | 0.9 -> 0.6 | 0.3 -> 0.0 | 3.5 -> 2.7 | 95.7 -> 96.6 | 758 (0.96, 1.00) | 57 |
| validation | 2 | 3 | 716 | 0.6 -> 0.5 | 0.4 -> 0.4 | 2.6 -> 2.1 | 97.5 -> 98.2 | 660 (0.92, 1.00) | 130 |
| validation | 2 | 10 | 647 | 10.5 -> 8.7 | 6.0 -> 4.9 | 37.0 -> 32.0 | 66.8 -> 71.1 | 498 (0.77, 0.99) | 261 |
| **validation mean** | | 6 signers | | **3.1 -> 2.3** | 1.4 -> 1.1 | 9.5 -> 7.1 | 91.2 -> 93.3 | | |
| test | 0 | 9 | 800 | 1.2 -> 0.6 | 0.3 -> 0.3 | 0.9 -> 0.4 | 99.1 -> 99.6 | 784 (0.98, 1.00) | 204 |
| test | 0 | 12 | 650 | 1.1 -> 0.6 | 0.1 -> 0.0 | 1.3 -> 0.4 | 98.6 -> 99.5 | 623 (0.96, 1.00) | 218 |
| test | 1 | 5 | 681 | 0.4 -> 0.3 | 0.1 -> 0.1 | 4.3 -> 4.1 | 95.3 -> 95.6 | 657 (0.96, 1.00) | 227 |
| test | 1 | 7 | 698 | 2.1 -> 1.2 | 0.3 -> 0.8 | 4.6 -> 3.4 | 94.6 -> 96.1 | 668 (0.96, 1.00) | 179 |
| test | 2 | 4 | 654 | 2.9 -> 2.1 | 1.8 -> 1.7 | 12.0 -> 8.9 | 89.9 -> 92.7 | 587 (0.90, 0.99) | 227 |
| test | 2 | 11 | 653 | 6.3 -> 5.2 | 3.9 -> 3.8 | 24.9 -> 21.5 | 77.3 -> 80.5 | 546 (0.84, 0.99) | 308 |
| **test mean** | | 6 signers | | **2.3 -> 1.7** | 1.1 -> 1.1 | 8.0 -> 6.4 | 92.5 -> 94.0 | | |

Verified-only greedy WER on test: signer 9 0.9 -> 0.3, 12 0.7 -> 0.3, 7 2.1 -> 1.2, 5 0.4 -> 0.3, 4 2.9 -> 2.1, 11 3.1 -> 1.8.
Wall time per test signer: 3.4 to 5.7 minutes. One small loss: signer 7's bank-sentence WER rises 0.3 -> 0.8 (the model's own words still improve).

a2 validation grid (mean WER, no adaptation 3.09): chosen 2.29; margin 10 with lr 0.001 or 0.003 and the output layer 2.36 and 2.38; margin 20, lr 0.01 2.42; full-depth norms + output layer 2.61. The same pattern as v2: margin 10 is best, margin 40 barely helps, and the output layer with few labels and lr 0.01 collapses (11% on fold 1).

## How to rerun

VM (CPU venv `/home/ubuntu/raabta-robust/venv`, code `/home/ubuntu/raabta-tta`, environment in `/home/ubuntu/raabta-tta-scratch/tta_vm_env.sh`):
```
python scripts/evaluate_test_time_adaptation.py tune --run 0=<PSL_..._FOLD0> --run 1=... --run 2=... --manifest psl_previous.jsonl \
  --sentence-bank psl_sentence_bank.jsonl --pose-path-remapping '{"/kaggle/input/datasets/hudanahmad/raabtaai-psl-poses-by-sentence": "/home/ubuntu/data/raabta-psl"}' \
  --cache-folder <cache> --output <out> --workers 2 --settings-per-task 6
python scripts/evaluate_test_time_adaptation.py choose --output <out>
python scripts/evaluate_test_time_adaptation.py test --run ... --frozen <out>/frozen_settings.json --output <out> --workers 2
python scripts/evaluate_test_time_adaptation.py summarise --output <out>
```
Kaggle CPU (one kernel per fold, 4 workers, about 45 to 100 minutes per fold for the full grid):
`python scripts/build_tta_kernels.py --slug raabta-tta-a2-tune-fold-0 --experiment-prefix PSL_V3_A2_FOLD --folds 0 --mode tune --code-commit b19e952... --kernel-source justletmehaveaname/raabta-v3-handshape-fold-0 --folder <dir> --extra=--workers --extra=4`, then `kaggle kernels push -p <dir>`. At most 5 CPU sessions run at once.

Outputs on the VM: `/home/ubuntu/raabta-tta-work/{v2,a2}/final/` (`tune_fold*.jsonl`, `frozen_settings.json`, `transductive/test_fold*.json` and `..._predictions.jsonl` with per-clip before and after, `summary.md`). Kaggle kernels: `justletmehaveaname/raabta-tta-{v2,a2}-tune-fold-{0,1,2}`.

## Files (commits f7d0764 to a3f7e13)
- `src/raabta_mvs/test_time_adaptation.py`: settings, parameter groups, pseudo-label rule, cross-fitted adaptation with exact reset, the no-match rule on its scores.
- `src/raabta_mvs/model.py`: `forward` split into the graph part and the rest (`encode_spatial`, `forward_from_spatial`); same results, tested.
- `scripts/evaluate_test_time_adaptation.py`: tune, choose, test, summarise.
- `scripts/kaggle_test_time_adaptation.py`, `scripts/build_tta_kernels.py`: Kaggle CPU runs.
- `tests/mvs/test_test_time_adaptation.py`: 21 tests (only chosen numbers move, exact reset also after an error, cross-fitting never scores a clip with a model taught its own answer, the no-match rule agrees with `match_sentence`, batched scoring equals one-clip scoring, cached and full adaptation agree, the choice rule). Run on the VM: 71 passed with the model, decoding and comparison tests.

## Limits
- One seed, one split per fold, 6 test signers. A 1.5-point mean gain with one signer worse is promising, not proven. A paired signer test needs more folds.
- Cross-fitting halves the clips each round learns from. Without it the gain would look larger, but part of it would be clips confirming their own answers.
- It assumes a repeat user with many recordings. Each a2 adaptation half had 323 to 406 clips. It selected 268 to 397 of them, covering 57 to 65 of the 65 sentences. For 3,999 of 4,136 scored clips, the same signer had another selected take of the same sentence. So this result does not show a gain after a short setup session.
- Wrong answers shown, with the no-match rule on (test signers): a2 9 of 3,836 shown before, 8 of 3,898 after. v2 94 of 2,942 before, 116 of 3,149 after. Without the rule, a2 sentence errors rose from 53 to 55. Keep the rule on.
