# Raabta Hyper-GCN–MTI PSL recognition

The `psl_hyper_gcn_mti.yaml` experiment decodes ordered PSL glosses from offline pose clips. It preserves one CTC output step per resampled pose frame. WER is edits per reference gloss. Greedy CTC is the validation monitor and primary test decoder. Prefix beam search uses width 10 and frame-level top-k 20 for a secondary result.

## Module connections and paper alignment

The encoder keeps the same 89 physical joint slots through the embedding, two Hyper-GCN blocks, and two MTI blocks. Each spatial block adds four of its own learned virtual joints for that frame and removes them from its output. The anatomical graph includes the body-to-hand wrist bridges and face connections. The adaptive branch can pass messages between other joints in the same frame, including through virtual joints. MTI samples across time at a fixed physical joint index. Masked body, left hand, right hand and face pooling then produces one 260-value regional vector per frame, which projects to 128 values and feeds the linear gloss classifier and CTC.

**Hyper-GCN.** The default `vertex_topk_v2` follows Adaptive Non-uniform Hyper-graph construction in Figure 3 and Eq. (8). Each eligible vertex selects up to five eligible edge centers, including itself, and softmaxes its memberships over those centers. Because the selections need not be reciprocal, matrix orientation matters. The vertex-by-edge incidence is used in both directions. The block first divides each edge's weighted feature sum by the edge degree, then divides each vertex's weighted sum of edge features by the vertex degree. This implements Eq. (6) with unit edge weights, as in the Raabta handover. Raabta constructs four projected head spaces per frame, row-normalizes the masked physical branch, and blends it with the adaptive branch using one learned sigmoid coefficient per head. The published M-HGC splits the input channels, constructs incidence from temporally pooled features, learns edge weights and adds a scaled hypergraph term to its normalized physical topology. Raabta trains its virtual joints through the downstream CTC loss. [Hyper-GCN, Figures 2–3 and equations 6–11](https://arxiv.org/html/2411.14796)

**MTI.** Each width 1, 3 and 5 branch shifts each input channel along time at that same joint, then projects the gathered channels. The three projections are summed with the residual, followed by Raabta's dropout and channel normalization. Eq. (3) prints `(c mod K) - 1` and illustrates width 3. The Raabta handover centers each width using `(c mod K) - floor(K / 2)`, so width 1 samples the current frame and width 5 uses offsets −2 through +2. Sampling across padding, clip boundaries or an unusable source joint contributes zero to the linear projection. The destination is masked after the residual block. Two MTI blocks give up to nine frames of direct temporal context. Raabta connects MTI directly to regional fusion and CTC. [TSkel-Mamba, Figure 3 and equations 3–4](https://arxiv.org/html/2512.11503v1)

Earlier Hyper-GCN–MTI checkpoints used edge-center top-k, where each center selected its contributing joints. Inference and evaluation select that earlier behavior when the checkpoint lacks an incidence setting. To resume one of those exact runs, add `--override model.hyper_gcn_incidence=edge_center_topk_v1`. Start fresh for `vertex_topk_v2` benchmark runs.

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
