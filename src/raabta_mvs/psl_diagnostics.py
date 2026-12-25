"""Read-only PSL checkpoint diagnostics. Only train and validation poses are prepared."""
import copy
import json
import random
from collections import Counter
from pathlib import Path

import torch

from raabta_mvs.checkpointing import load_checkpoint
from raabta_mvs.ctc_decoding import greedy_decode
from raabta_mvs.dataset_manifest import compute_manifest_hash, load_manifest, remap_pose_paths
from raabta_mvs.dataset_splitting import PSL_SIX_FOLD, load_split_manifest
from raabta_mvs.evaluation import load_model_bundle, run_model_on_sequence
from raabta_mvs.experiment_pipeline import MinimumInputFrames, check_ctc_feasibility, prepare_experiment_data
from raabta_mvs.feature_extraction import extract_features
from raabta_mvs.hyper_gcn_mti import (HEADS, HYPER_GCN_MTI, NEIGHBORS, PART_NAMES, VIRTUAL_JOINTS,
                                      WIDTH, nearest_memberships)
from raabta_mvs.metrics import align_sequences, compute_corpus_word_error_rate
from raabta_mvs.training import compute_ctc_loss
from raabta_mvs.vocabulary import BLANK_INDEX


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return obj


def decode(bundle, scores):
    return bundle.vocabulary.decode(greedy_decode(scores[:, None], torch.tensor([len(scores)]))[0])


def summary(rows):
    result = compute_corpus_word_error_rate([r["reference"] for r in rows], [r["prediction"] for r in rows])
    frames = sum(r["frames"] for r in rows)
    losses = [r["ctc_loss"] for r in rows if r["ctc_loss"] is not None]
    result.update(ctc_loss=sum(losses) / len(losses) if losses else None, ctc_scored_clips=len(losses),
                  empty_predictions=sum(not r["prediction"] for r in rows),
                  failed_inputs=sum(not r["frames"] for r in rows),
                  predicted_glosses=sum(len(r["prediction"]) for r in rows),
                  blank_argmax_fraction=sum(r["blank_frames"] for r in rows) / frames if frames else None,
                  mean_blank_probability=sum(r["blank_mass"] for r in rows) / frames if frames else None,
                  oov_tokens=sum(r["oov"] for r in rows))
    return result


class Audit:
    def __init__(self, checkpoint, manifest, split_path, folder, cache, device, remapping, baseline=False,
                 expected_epoch=59, fold=0):
        self.folder = Path(folder)
        inventory = [r for r in load_manifest(manifest) if r["dataset_name"] == "psl"]
        split = load_split_manifest(split_path, inventory)
        ck = load_checkpoint(checkpoint)
        meta = ck["metadata"]
        self.epoch = ck["epoch"]
        model = meta["model_configuration"]
        if baseline:
            if model.get("spatial_encoder") != "ctr_gcn_stja" or model.get("family", "mvs") != "mvs":
                raise ValueError("Select the CTR-GCN–STJA checkpoint.")
        elif model.get("family") != HYPER_GCN_MTI or self.epoch != expected_epoch:
            raise ValueError(f"Expected Hyper-GCN–MTI epoch {expected_epoch}, found epoch {self.epoch}.")
        if (split["protocol"] != PSL_SIX_FOLD or meta["fold_index"] != fold
                or split["split_hash"] != meta["split_manifest_hash"]):
            raise ValueError("Checkpoint does not match the frozen PSL split and fold.")
        cfg = copy.deepcopy(meta["training_configuration"])
        data = cfg["data"]
        original = remap_pose_paths(inventory, data["pose_path_remapping"]) if baseline else inventory
        if compute_manifest_hash(original) != meta["dataset_manifest_hash"] or data.get("clip_limit_per_partition"):
            raise ValueError("Requires the same complete filtered inventory as training.")
        data.update(manifest_path=str(manifest), split_manifest_path=str(split_path), cache_folder=str(cache),
                    pose_path_remapping=remapping if remapping is not None else data["pose_path_remapping"])
        if data["fold_index"] != fold:
            raise ValueError("Checkpoint training configuration has a different fold.")
        self.bundle = load_model_bundle(checkpoint, device)
        self.data = prepare_experiment_data(cfg, ("train", "validation"))
        self.train, feasibility = check_ctc_feasibility(
            self.data.training_entries, self.bundle.vocabulary, MinimumInputFrames.from_model_configuration(model),
            data["maximum_invalid_alignment_fraction"])
        self.validation = [r for r in self.data.partitions["validation"] if r["annotation_status"] == "verified"]
        self.ready = {r["clip_id"] for r in self.data.validation_entries}
        self.folder.mkdir(parents=True, exist_ok=True)
        counts = Counter()
        for name, param in self.bundle.model.named_parameters():
            counts[".".join(name.split(".")[:2])] += param.numel()
        self.info = save(self.folder / "inventory.json", dict(epoch=self.epoch, fold=fold, split=split["split_hash"],
                         checkpoint=self.bundle.checkpoint_identity, preparation=self.data.summary,
                         training_feasibility=feasibility, parameters=sum(counts.values()), modules=dict(counts),
                         training_clip_ids=[r["clip_id"] for r in self.train]))

    @torch.inference_mode()
    def score(self, partition):
        entries = {"validation": self.validation, "train": self.train}[partition]
        rows = []
        for i, entry in enumerate(entries):
            if i % 250 == 0:
                print(partition, i, "/", len(entries), flush=True)
            ref = entry["gloss_sequence"]
            pred, n, blanks, mass = [], 0, 0, 0.
            loss = None
            oov = sum(not self.bundle.vocabulary.contains(g) for g in ref)
            if partition == "train" or entry["clip_id"] in self.ready:
                sequence, _ = self.data.store.prepare(entry)
                scores, n, _ = run_model_on_sequence(self.bundle, sequence)
                scores = scores[:n]
                if not torch.isfinite(scores).all():
                    raise ValueError(f"Nonfinite prediction for {entry['clip_id']}")
                if not oov:
                    target = self.bundle.vocabulary.encode(ref)
                    value, _, _ = compute_ctc_loss(scores[:, None], torch.tensor([n]), {
                        "target_sequences": [target], "target_lengths": torch.tensor([len(target)]),
                        "flattened_ctc_targets": torch.tensor(target, dtype=torch.long)})
                    loss = float(value) if value is not None else None
                pred = decode(self.bundle, scores)
                blanks = int((scores.argmax(-1) == BLANK_INDEX).sum())
                mass = float(scores[:, BLANK_INDEX].exp().sum())
            rows.append(dict(clip_id=entry["clip_id"], signer=entry["signer_id"], reference=ref, prediction=pred,
                             frames=n, blank_frames=blanks, blank_mass=mass,
                             oov=oov, ctc_loss=loss, **align_sequences(ref, pred)))
        if not any(r["frames"] for r in rows):
            raise ValueError(f"No usable {partition} clips.")
        save(self.folder / f"{partition}_predictions.json", rows)
        signers = sorted({r["signer"] for r in rows})
        return save(self.folder / f"{partition}_metrics.json", dict(
            overall=summary(rows), by_signer={s: summary([r for r in rows if r["signer"] == s]) for s in signers}))

    def probes(self, per_signer=16):
        rng = random.Random(59)
        sample = []
        for signer in self.data.fold["signers"]["validation"]:
            pool = [r for r in self.data.validation_entries if r["signer_id"] == signer]
            sample.extend(rng.sample(pool, min(per_signer, len(pool))))
        if not sample:
            raise ValueError("No validation probes.")
        return probe_model(self, sample)


def inspect_graph(block, inputs, output):
    x, mask = inputs
    x, mask = x[:8], mask[:8]
    nodes = torch.cat([x, block.virtual.expand(len(x), -1, -1)], 1)
    valid = torch.cat([mask, mask.any(-1, keepdim=True).expand(-1, VIRTUAL_JOINTS)], 1)
    relations = block.relations(nodes).unflatten(-1, (HEADS, -1)).transpose(1, 2)
    h = nearest_memberships(relations, valid, block.self_edges, NEIGHBORS)
    torch.testing.assert_close(h.sum(-1), valid[:, None].expand_as(h.sum(-1)).float(), atol=1e-5, rtol=0)
    if (h.masked_select(~valid[:, None, None, :]).any() or (h.gt(0).sum(-1) > NEIGHBORS).any()
            or output.masked_select(~inputs[1][..., None]).any()):
        raise ValueError("Graph mask or top-k violation.")
    return dict(mode=block.incidence_mode, adaptive_weight=block.mixing.sigmoid().flatten().tolist(),
                off_diagonal_mass=float((h.sum() - h.diagonal(dim1=-2, dim2=-1).sum()) / h.sum().clamp_min(1)),
                change_rms=float((output - inputs[0]).square().mean().sqrt()))


def temporal_probe(encoder):
    radius = sum(block.radius for block in encoder.temporal)
    length = radius * 4 + 5
    x = encoder.joint_ids.new_zeros(1, length, 1, WIDTH)
    mask = torch.ones_like(x[..., 0], dtype=torch.bool)

    def forward(z):
        for layer in encoder.temporal:
            z = layer(z, mask)
        return z

    base = forward(x)
    result = {}
    for t in [0, length // 2, length - 1]:
        z = x.clone()
        z[0, t, 0] = torch.linspace(-1, 1, WIDTH, device=x.device)
        response = (forward(z) - base).norm(dim=-1).flatten()
        offsets = [i - t for i in range(length) if response[i] > 1e-5]
        if any(abs(d) > radius for d in offsets):
            raise ValueError("MTI leaked across a temporal boundary.")
        result[str(t)] = offsets
    return dict(radius=radius, widths=[b.width for b in encoder.temporal[0].branches], impulse_offsets=result)


@torch.inference_mode()
def probe_model(audit, sample):
    bundle = audit.bundle
    model = bundle.model
    enc = model.encoder
    graph, embeddings, refs = [], [], []
    predictions = {name: [] for name in ("intact", "skip_spatial", "skip_temporal", *PART_NAMES)}
    availability = Counter()
    frames = 0
    for entry in sample:
        seq, _ = audit.data.store.prepare(entry)
        features, valid = extract_features(seq, bundle.schema)
        x = torch.from_numpy(bundle.standardizer.apply(features, valid))[None].to(bundle.device)
        n = torch.tensor([x.shape[1]], device=x.device)
        refs.append(entry["gloss_sequence"])
        pooled = []
        handles = [enc.fuse.register_forward_pre_hook(lambda module, args: pooled.append(args[0]))]
        if not graph:
            def inspect(module, inputs, output):
                if len(graph) == list(enc.spatial).index(module):
                    graph.append(inspect_graph(module, inputs, output))

            handles.extend(block.register_forward_hook(inspect) for block in enc.spatial)
        try:
            encoded, lengths = enc(x, n)
        finally:
            for handle in handles:
                handle.remove()
        if not torch.equal(n, lengths) or encoded.shape[1] != x.shape[1]:
            raise ValueError("Time axis changed.")
        embeddings.append(encoded[0, ::4].cpu())
        scores = model.classifier(encoded[0]).log_softmax(-1)
        predictions["intact"].append(decode(bundle, scores.cpu()))
        frames += x.shape[1]
        for i, name in enumerate(PART_NAMES):
            z = pooled[0].clone()
            present = z[..., WIDTH * len(PART_NAMES) + i].bool()
            region = z[..., i * WIDTH:(i + 1) * WIDTH]
            if region[~present].any():
                raise ValueError(f"Missing {name} region contributed to pooled features.")
            availability[name] += int(present.sum())
            region.zero_()
            z[..., WIDTH * len(PART_NAMES) + i] = 0
            altered = enc.fuse(z).masked_fill(~encoded.any(-1, keepdim=True), 0)
            predictions[name].append(decode(bundle, model.classifier(altered[0]).log_softmax(-1).cpu()))
        for name, blocks in (("skip_spatial", enc.spatial), ("skip_temporal", enc.temporal)):
            handles = [b.register_forward_hook(lambda module, args, out: args[0]) for b in blocks]
            try:
                scores, _ = model(x, n)
                predictions[name].append(decode(bundle, scores[:, 0].cpu()))
            finally:
                for handle in handles:
                    handle.remove()
    features = torch.cat(embeddings)
    energy = torch.linalg.svdvals(features - features.mean(0)).square()
    weights = energy / energy.sum().clamp_min(1e-12)
    rank = float(torch.exp(-torch.special.xlogy(weights, weights).sum())) if energy.sum() else 0.
    ablations = {}
    for name, hypotheses in predictions.items():
        metrics = compute_corpus_word_error_rate(refs, hypotheses)
        metrics["changed_transcripts"] = sum(a != b for a, b in zip(predictions["intact"], hypotheses))
        metrics["delta_wer_pp"] = round(100 * (metrics["word_error_rate"] -
                                       ablations.get("intact", metrics)["word_error_rate"]), 3)
        ablations[name] = metrics
    return save(audit.folder / "probes.json", dict(clip_ids=[r["clip_id"] for r in sample], spatial=graph,
                temporal=temporal_probe(enc), available_fraction={k: v / frames for k, v in availability.items()},
                ablations=ablations, effective_rank=rank, sampled_frames=len(features), dimensions=features.shape[1]))
