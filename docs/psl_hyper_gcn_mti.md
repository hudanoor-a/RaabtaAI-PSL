# Raabta Hyper-GCN–MTI PSL recognition

The `psl_hyper_gcn_mti.yaml` experiment decodes ordered PSL glosses from offline pose clips. It preserves one CTC output step per resampled pose frame. WER is edits per reference gloss. Greedy CTC is the validation monitor and primary test decoder. Prefix beam search uses width 10 and frame-level top-k 20 for a secondary result.

## Module connections and paper alignment

The encoder keeps the same 89 physical joint slots through the embedding, two Hyper-GCN blocks, and two MTI blocks. Each spatial block adds four of its own learned virtual joints for that frame and removes them from its output. The anatomical graph includes the body-to-hand wrist bridges and face connections. The adaptive branch can pass messages between other joints in the same frame, including through virtual joints. MTI samples across time at a fixed physical joint index. Masked body, left hand, right hand and face pooling then produces one 260-value regional vector per frame, which projects to 128 values and feeds the linear gloss classifier and CTC.

**Hyper-GCN.** The default `vertex_topk_v2` follows Adaptive Non-uniform Hyper-graph construction in Figure 3 and Eq. (8). Each eligible vertex selects up to five eligible edge centers, including itself, and softmaxes its memberships over those centers. Because the selections need not be reciprocal, matrix orientation matters. The vertex-by-edge incidence is used in both directions. The block first divides each edge's weighted feature sum by the edge degree, then divides each vertex's weighted sum of edge features by the vertex degree. This implements Eq. (6) with unit edge weights, as in the Raabta handover. Raabta constructs four projected head spaces per frame, row-normalizes the masked physical branch, and blends it with the adaptive branch using one learned sigmoid coefficient per head. The published M-HGC splits the input channels, constructs incidence from temporally pooled features, learns edge weights and adds a scaled hypergraph term to its normalized physical topology. Raabta trains its virtual joints through the downstream CTC loss. [Hyper-GCN, Figures 2–3 and equations 6–11](https://arxiv.org/html/2411.14796)

**MTI.** Each width 1, 3 and 5 branch shifts each input channel along time at that same joint, then projects the gathered channels. The three projections are summed with the residual, followed by Raabta's dropout and channel normalization. Eq. (3) prints `(c mod K) - 1` and illustrates width 3. The Raabta handover centers each width using `(c mod K) - floor(K / 2)`, so width 1 samples the current frame and width 5 uses offsets −2 through +2. Sampling across padding, clip boundaries or an unusable source joint contributes zero to the linear projection. The destination is masked after the residual block. Two MTI blocks give up to nine frames of direct temporal context. Raabta connects MTI directly to regional fusion and CTC. [TSkel-Mamba, Figure 3 and equations 3–4](https://arxiv.org/html/2512.11503v1)

Earlier Hyper-GCN–MTI checkpoints used edge-center top-k, where each center selected its contributing joints. Inference and evaluation select that earlier behavior when the checkpoint lacks an incidence setting. To resume one of those exact runs, add `--override model.hyper_gcn_incidence=edge_center_topk_v1`. Start fresh for `vertex_topk_v2` benchmark runs.

## Kaggle notebook workflow

Import the local notebooks from [`notebooks/psl_hyper_gcn_mti/`](../notebooks/psl_hyper_gcn_mti/) in the order below. Keep each notebook private and enable Internet in Kaggle Settings. Each notebook clones `hudanoor-a/RaabtaAI-PSL` from `psl-hyper-gcn-mti-cslr`. For an authenticated clone, enable the same `github_token1` Kaggle Secret used by the old PSL notebooks. If the repo is readable anonymously, set `GITHUB_TOKEN_SECRET_NAME = None`. Pin the printed `REPOSITORY_COMMIT` in the stage-02 and stage-03 settings and reuse it for the benchmark runs and any resumes.

| Stage | Kaggle inputs | Run and save |
| --- | --- | --- |
| [01 · Prepare six folds](../notebooks/psl_hyper_gcn_mti/01_data/01_prepare_psl_six_folds.ipynb) | Saved **old PSL prep output** containing `raabta_mvs_data/psl/psl_previous.jsonl` and the matching **PSL pose package** | CPU. Run all cells, review the printed signer roles and counts, then save `psl_hyper_gcn_mti/01_folds/`. It contains the verified inventory and `psl_six_fold.json`. |
| [02 · Train one fold](../notebooks/psl_hyper_gcn_mti/02_training/02_train_psl_hyper_gcn_mti_fold.ipynb) | Saved **stage 01** output and the same **PSL pose package** | GPU. Start with `FOLD = 0`; run the built-in data checks and train. Save `psl_hyper_gcn_mti/02_training/fold_0/`. Make separate runs with `FOLD = 1` through `5`, using the same inputs and training settings. |
| [03 · Evaluate and pool folds](../notebooks/psl_hyper_gcn_mti/03_evaluation/03_evaluate_psl_hyper_gcn_mti_six_folds.ipynb) | Saved **stage 01**, same **PSL pose package**, and **six completed stage-02 outputs** | Run with `FOLDS = list(range(6))`. It reads each validation-selected `best.pt`, scores that fold's test signers, and saves `psl_hyper_gcn_mti/03_evaluation/out_of_fold_metrics.json` and per-fold predictions. |

Use **Save Version → Save & Run All** to make outputs available to later stages. Attach them via **Add Input → Notebook Output**, or publish a private dataset version from the output. If the attached pose mount moved, use the `POSE_PATH_REMAPPING` settings. Keep the same pose and annotation versions across all folds. A prior CTR-GCN–STJA checkpoint, its old split, and its sentence-bank file are outside the new training inputs.

### Where the original inputs came from

1. **Verified clip and gloss manifest.** The old [`prepare_psl_training_data.ipynb`](../notebooks/validation_before_mvs/prepare_psl_training_data.ipynb) produced `raabta_mvs_data/psl/psl_previous.jsonl`. Reuse the saved output used by the old PSL training notebooks. If that output is missing, rerun the old prep notebook with the two inputs below and save its output. The new stage 01 freezes assignments separately.
2. **Raw pose package.** Use the saved MSKA **mska-psl-dataset-restructuring** output or the matching published dataset. Look for `psl_pose_release/psl/` and `pose_sources.csv`, or the published `psl.zip`. The repo counterpart is [`restructure_psl_pose_dataset.ipynb`](../notebooks/pose_extraction/restructure_psl_pose_dataset.ipynb). Its upstream original pose attachment came from [`combine_psl_pose_datasets.ipynb`](../notebooks/pose_extraction/combine_psl_pose_datasets.ipynb), which published `quratulainazhar2003/raabtaai-psl-poses-original`.
3. **Reviewed take/gloss CSV, only to regenerate the old manifest.** The old prep documented the CoSign **cosign_psl_01_input_audit** output containing `cosign_psl_inputs/psl_manifest.csv`. The [old Kaggle guide](kaggle_workflow.md#data-preparation-and-psl-qualification) also records compatible Conformer/MSLR manifest names. Use one reviewed manifest matching the pose release.

### Resume a fold

If stage 02 prints `stopped_for_session_deadline`, attach that saved fold output to another stage-02 notebook alongside the same pose and stage-01 inputs. Set `RESUME_RUN_FOLDER` to the attached `fold_N` directory containing `checkpoints/last.pt`, `checkpoints/best.pt` and `logs/`. Keep `FOLD` and the total epoch cap. For a normal continuation use the same commit. To pick up the training speedups, use the newer notebook or pin its revision. The notebook copies the run into writable storage and resumes from `last.pt`. The default notebook budget is 240 minutes from setup, with five minutes reserved for finalizing outputs. `MAX_EPOCHS = 60` counts total fold epochs across sessions. Early stopping is disabled for this run. The last saved epoch can be below 60 if another epoch would exceed the budget.

Auto precision uses native BF16 where available and FP16 with gradient scaling otherwise. A saved BF16 run can resume with a fresh scaler if the new session uses FP16. Scheduler, early-stopping state and optimizer state still resume from the checkpoint. The notebook defaults to batch size 32 for both training and validation. This changes the number of optimizer updates per epoch compared with the earlier batch-size-16 run. It keeps the training data and full validation set, skips the optional training-subset WER pass and final validation re-score, and runs the extended diagnostic preflight only if requested. The float32 graph still selects the hyperedges. Under CUDA autocast the normalized graph messages use mixed-precision matrix multiplication, and the three MTI projections use a fused temporal convolution with the same channel offsets.

Read the ETA after epochs 1 and 3. The 235-minute usable budget allows less than 3 minutes 55 seconds per epoch once setup time is accounted for. If the measured ETA exceeds the time remaining, that GPU and batch configuration cannot be assumed to finish the 60-epoch run in the session. The notebook prints both the saved epoch count and the stop status.

### Archive a saved checkpoint pair

Use [04 · Archive PSL checkpoints](../notebooks/psl_hyper_gcn_mti/04_checkpoint_archive/04_archive_psl_checkpoints.ipynb) as an optional CPU notebook after a saved stage-02 run. Attach the training output and set `RUN_FOLDER` to its `fold_N` directory. Use a stable `RUN_ID` for the same experiment across folds and resumed sessions. The archive is saved under `04_checkpoint_archive/checkpoints/psl/hyper_gcn_mti/<run-id>/fold_N/epoch_NNN/`. The folder epoch comes from `last.pt`. The exact epoch of each file and its SHA-256 are recorded in `archive.json`.

For GitHub, enable a Kaggle Secret named `github_checkpoint_token` with Contents read/write permission on the destination repo, then set `PUBLISH_TO_GITHUB = True`. The notebook pushes the snapshot to the separate `psl-hyper-gcn-mti-checkpoints` branch. Set `ARCHIVE_REPOSITORY` to a private repo you control if checkpoints must stay private. The full checkpoint embeds the gloss vocabulary and training metadata as well as the weights. The artifact branch is created on the first successful push. Re-exporting an identical snapshot is safe. Use a new run ID for independent retraining.

To resume from a downloaded or mounted archive, set stage 02's `RESUME_RUN_FOLDER` to the archive's `epoch_NNN` folder. Attach the normal pose and stage-01 inputs alongside it. To evaluate a completed archived run, point stage 03's `RUN_FOLDERS[fold]` at that same epoch folder.

## Train and score folds 0–5

On Kaggle, enable a GPU, attach the verified PSL poses and annotations or the existing PSL preparation output, and check out the implementation branch in the notebook's repository setup. Run the following cells from the repository root. Set the paths to match the attached data. The same cells work in a local Python notebook with PyTorch and `requirements-training.txt` installed. Use `device = "cpu"` for a local smoke run.

If you already have the verified manifest from the existing PSL preparation workflow, point `manifest` at that file. Otherwise fill in `pose_roots` and `annotations` below. Include the verified clip-level override table, when applicable, as a second annotation file. Include extraction reports with the poses to retain acquisition failures in the inventory. The six-fold manifest needs to be generated once for the verified inventory.

```python
import subprocess
import sys
from pathlib import Path

def run(script, *arguments):
    subprocess.run([sys.executable, f"scripts/{script}.py", *map(str, arguments)], check=True)

root = Path("/kaggle/working/raabta_hyper_gcn_mti")
manifest = root / "psl.jsonl"  # or point to the existing verified manifest
split = root / "psl_six_fold.json"
config = "configs/psl_hyper_gcn_mti.yaml"
device = "cuda"

pose_roots = ["/kaggle/input/YOUR-PSL-POSE-MOUNT"]
annotations = ["/kaggle/input/YOUR-ANNOTATION-MOUNT/psl_sentences.csv"]
if not manifest.is_file():
    run("build_dataset_manifest", "--dataset-name", "psl", "--extraction-label", "improved",
        *(arg for path in pose_roots for arg in ("--pose-root", path)),
        *(arg for path in annotations for arg in ("--annotations", path)), "--output", manifest)

run("create_dataset_splits", "--dataset-name", "psl", "--manifest", manifest,
    "--protocol", "psl_six_fold", "--output", split)
```

Run the next cell with `folds = range(6)` when the session can accommodate all runs. Use `folds = [0]` through `folds = [5]` to distribute the folds across Kaggle sessions. Each run gets its own folder. The per-fold test command reads the fold ID saved in the checkpoint and runs after a completed training session.

```python
import json

folds = range(6)
for fold in folds:
    name = f"fold_{fold}"
    folder = root / name
    common = ["--config", config, "--override", f"data.manifest_path={json.dumps(str(manifest))}",
              "--override", f"data.split_manifest_path={json.dumps(str(split))}",
              "--override", f"experiment.output_root={json.dumps(str(root))}",
              "--override", f"data.cache_folder={json.dumps(str(root / 'cache'))}",
              "--override", f"experiment.name={name}", "--override", f"data.fold_index={fold}",
              "--override", f"training.device={device}"]
    # For moved Kaggle mounts, append --override data.pose_path_remapping=<JSON old-to-new map>.
    last = folder / "checkpoints" / "last.pt"
    if not last.is_file():
        run("prepare_mvs_features", *common)
        run("preflight_training", *common, "--output-folder", root / "preflight" / name)
    resume = ["--resume-checkpoint", last] if last.is_file() else []
    run("train_mvs", *common, *resume)
    metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
    if metadata["summary"]["status"] == "completed":
        run("evaluate_mvs", "--checkpoint", folder / "checkpoints" / "best.pt", "--manifest", manifest,
            "--split-manifest", split, "--partition", "test", "--device", device,
            "--output-folder", folder / "evaluation", "--cache-folder", root / "cache")
```

After a Kaggle deadline, save the fold folder and restore it under the same `root` before rerunning that fold. Keep `last.pt`, `best.pt`, and the logs together. The command resumes from the saved optimizer, scheduler, precision scaler, RNG and monitor state. If memory requires smaller batches, add `--override data.batch_size=8 --override training.gradient_accumulation_steps=2` to the per-fold arguments to keep an effective batch of 16.

After all six test evaluations finish, gather their prediction files under the same root and run the aggregation cell.

```python
predictions = [root / f"fold_{fold}" / "evaluation/test/predictions.jsonl" for fold in range(6)]
run("aggregate_psl_folds", "--manifest", manifest, "--split-manifest", split,
    "--predictions", *predictions, "--output", root / "out_of_fold_metrics.json")
```

`dataset_summary.json` records clip counts, prepared lengths, missing-hand coverage, filtering reasons and vocabulary coverage. Each test directory contains clip predictions, per-signer scores and corpus edit counts. The out-of-fold file pools all test edits and reference counts and reports macro signer WER and pose-input coverage. Verified acquisition failures contribute empty hypotheses. Report the number of unannotated clips alongside WER.

For a single pose file, run:

```sh
python scripts/run_inference.py --checkpoint /path/to/fold_0/checkpoints/best.pt --pose-file /path/to/clip.npy
```

## Agreed research roadmap and session policy

Keep the original, B1a (palm only) and B1b (speed only) runs intact. Use 25 new epochs per
session for B1c, with 60 total per fold. Nominal endpoints are 25, 50 and 60. Preserve a verified
ZIP of the complete fold at the root of /kaggle/working. Resume using the actual completed epoch
if the four-hour cutoff ends a session early.

1. B1c combines clip-median palm scaling with 0.70–1.40 temporal speed augmentation at probability
   0.40. Run 06_stage_b_training/10_train_psl_b1c_palm_speed_fold_0.ipynb with the filtered stage 01
   output and the same poses. Start fresh. For later sessions attach the matching ZIP or extracted
   fold_0 and set COMPLETED_EPOCHS. Greedy validation WER still drives scheduling and best.pt.
2. Compare all four experiments under matched decoding on both best.pt and last.pt (width 5,
   penalty 1.6, top-k 10). Report epoch, signer results and the difference between checkpoint selection
   and validation decoding. Original reported beam WER used different parameters.
3. Use the strongest feature setting for B2 extended MTI, then B3 enhanced hand representation.
   Consider B4 learnable regional fusion if supported by the ablations. Keep changes isolated.
4. Evaluate a matched CTR-GCN–STJA baseline. Confirm the development choice on another validation
   fold, freeze the protocol, then benchmark all six folds. Keep test WER separate from tuning results.

## B2 residual hand MLP from B1a (revised order)

Run Notebook 11 in 07_stage_b2_residual_hand_mlp. Attach the same filtered Notebook 01
output and original PSL poses plus Notebook 09 palm Fold 0 epoch 60 checkpoints/last.pt
(identity 23a8c5ae00a5467e, from beam_validation_epoch_060.json). The training history
and beam report alone cannot restore weights. SOURCE may point directly to last.pt.
Leave COMPLETED_EPOCHS at zero on the first run. The pretrained classifier and original
MTI are retained. B1a uses the standard training speed range 0.85–1.15 at probability
0.4. B1b and B1c widened it to 0.70–1.40.

Five hand-only epochs precede 15 joint epochs. The new shared MLP encodes palm-relative
XY and validity per hand. A zero-initialized bias-free projection adds its correction
to the 128-D regional representation. To continue after a cutoff, attach the B2 ZIP
instead of the palm checkpoint and set COMPLETED_EPOCHS to its actual B2 epoch.
Keep the original B1a checkpoint for a matched additional-training control. B3 tests
extended MTI separately, before considering the combined B4 experiment.
