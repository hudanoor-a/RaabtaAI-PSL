"""Compare ordinary and device hand-shape batches on the same synthetic clips.

Time complete training and validation rounds after setup. Use --device cpu for
a small local check. All runs start from the same seed, including the repeat.
"""

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from script_setup import REPOSITORY_ROOT_FOLDER
from raabta_mvs.batch_collation import collate_batch
from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.dataset import MVSDataset, fit_standardizer
from raabta_mvs.experiment_pipeline import build_data_loader
from raabta_mvs.feature_extraction import build_feature_schema
from raabta_mvs.model import RaabtaMVS
from raabta_mvs.pose_preprocessing import NormalizedSequence
from raabta_mvs.training import (TrainingContext, build_optimizer, create_gradient_scaler, evaluate_loader,
                                 select_mixed_precision, train_one_epoch)
from raabta_mvs.transfer_learning import build_scratch_phases
from raabta_mvs.vocabulary import GlossVocabulary


class SyntheticStore:
    def __init__(self, vocabulary, training_clips, validation_clips, lengths):
        rng = np.random.default_rng(3301)
        self.sequences, rows = [], []
        for i in range(training_clips + validation_clips):
            n = int(rng.integers(*lengths))
            mask = rng.random((n, 89)) > 0.02
            self.sequences.append(NormalizedSequence(
                rng.normal(size=(n, 89, 2)).astype(np.float32), mask, mask.copy(), np.ones((n, 4), bool),
                np.ones((n, 2), np.uint8), None, np.arange(n), True, "compact_89_landmarks"))
            rows.append(dict(clip_id=str(i), signer_id=1 if i < training_clips else 2, sentence_id="1",
                             prepared_frames=n, gloss_sequence=list(rng.choice(vocabulary.glosses, 4))))
        self.train, self.validation = rows[:training_clips], rows[training_clips:]

    def prepare(self, entry):
        return self.sequences[int(entry["clip_id"])], {}


def compare_inputs(dataset, loader, sampler):
    dataset.set_epoch(1)
    sampler.set_epoch(1)
    changed = 0
    for batch in loader:
        reference = collate_batch([dataset[int(i)] for i in batch["clip_ids"]])
        expected, actual = reference["features"], batch["features"].cpu()
        changed += int((expected != actual).sum())
        torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-6)
    print("Changed input values", changed, flush=True)


def measure(name, cfg, train, validation, vocabulary, device, epochs):
    packed = name in ("packed", "skip", "compiled")
    cfg["data"].update(device_batches=packed, cache_evaluation_batches=name == "cache")
    loader, sampler = build_data_loader(train, 16, True, cfg, device)
    evaluation, _ = build_data_loader(validation, 16, False, cfg, device)
    if name == "packed":
        compare_inputs(train, loader, sampler)
    torch.manual_seed(cfg["experiment"]["seed"])
    model = RaabtaMVS(train.schema.dimension, vocabulary.size_including_blank, cfg["model"], train.schema.describe()).to(device)
    model.encoder.skip_graph_padding = name == "skip"
    if name == "compiled":
        model.encoder.spatial_encoder.compile(dynamic=True, options={"fallback_random": True})
    phase = build_scratch_phases(cfg["training"])[0]
    optimizer = build_optimizer(model, phase, cfg["training"])
    precision, scale = select_mixed_precision("auto", device)
    scaler = create_gradient_scaler(scale)
    context = TrainingContext(model, loader, train, sampler, evaluation, None, vocabulary, None, cfg, Path("."), device, {})
    step, seconds = 0, []
    for epoch in range(1, epochs + 1):
        train.set_epoch(epoch)
        sampler.set_epoch(epoch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        info, step = train_one_epoch(context, optimizer, scaler, precision, phase, step)
        result = evaluate_loader(model, evaluation, vocabulary, None, device, precision)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - start)
        print(name, epoch, round(seconds[-1], 3), "s, updates", step, "skipped", info["skipped_optimizer_steps"],
              "training loss", info["training_ctc_loss"], "validation loss", result["ctc_loss"], flush=True)
    print(name, "mean seconds after first round", statistics.mean(seconds[1:]), flush=True)
    return torch.cat([parameter.detach().cpu().flatten() for parameter in model.parameters()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--extras", nargs="*", choices=("cache", "skip", "compiled"), default=[])
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error("Use at least two rounds to exclude startup time.")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    cfg = load_training_configuration(REPOSITORY_ROOT_FOLDER / "configs/v3_ablations/mvs_v3_a2_hand_shape.yaml", ["data.num_workers=2"])
    vocabulary = GlossVocabulary("psl", tuple(str(i) for i in range(119)))
    store = SyntheticStore(vocabulary, 192, 48, (100, 210)) if device.type == "cuda" else SyntheticStore(vocabulary, 32, 8, (21, 50))
    schema = build_feature_schema(cfg["data"]["feature_schema"])
    standardizer = fit_standardizer(store.train, store, schema, cfg["standardization"])
    seed = cfg["experiment"]["seed"]
    train = MVSDataset(store.train, store, schema, standardizer, vocabulary, cfg["augmentation"], seed)
    validation = MVSDataset(store.validation, store, schema, standardizer, vocabulary, None, seed)
    reference = measure("baseline", cfg, train, validation, vocabulary, device, args.epochs)
    for name in ["packed", "repeat", *args.extras]:
        weights = measure(name, cfg, train, validation, vocabulary, device, args.epochs)
        print(name, "changed weights", int((reference != weights).sum()), "maximum difference", float((reference - weights).abs().max()))


if __name__ == "__main__":
    main()
