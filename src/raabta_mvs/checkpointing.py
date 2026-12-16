"""Checkpoints: atomic saving, safe loading, exact resumption, and the three distinct ways of using a checkpoint.

Pipeline position: training.py saves best.pt / last.pt / periodic checkpoints; experiment_pipeline.py,
evaluation.py and inference.py load them.

A checkpoint is a dictionary of tensors and plain values (model, optimizer, scheduler and gradient-scaler state
dictionaries, epoch, global step, torch RNG states) plus `metadata_json`: ONE JSON string with everything else
(model configuration, input dimension, feature schema, vocabulary, normalisation statistics, preprocessing
configuration, dataset/split manifest hashes, extraction versions, training configuration, sentence bank,
python/numpy RNG states, provenance, early-stopping state, phase). Loading always uses
torch.load(weights_only=True), so a checkpoint cannot execute code; loading needs torch >= 1.13.

    resume_training           same experiment continues: model + optimizer + scheduler + scaler + RNG + counters
    initialize_from_checkpoint new experiment starts from all model weights (same vocabulary and feature schema)
    transfer_encoder_weights  only the encoder (spatial + temporal) is copied; a NEW head for the target vocabulary;
                              optimizer/scheduler/source vocabulary/source sentence bank are NOT transferred
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

CHECKPOINT_FORMAT_VERSION = "raabta_mvs_checkpoint_v1"
ENCODER_PREFIX = "encoder."


def collect_random_states() -> tuple[dict, dict]:
    """(tensor states for the checkpoint body, JSON-serialisable states for the metadata)."""
    tensors = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        tensors["cuda"] = torch.cuda.get_rng_state_all()
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    plain = {"numpy": [numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]), int(numpy_state[3]), float(numpy_state[4])],
             "python": [python_state[0], list(python_state[1]), python_state[2]]}
    return tensors, plain


def restore_random_states(tensors: dict, plain: dict) -> None:
    torch.set_rng_state(tensors["torch"].cpu())
    if "cuda" in tensors and torch.cuda.is_available() and len(tensors["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([state.cpu() for state in tensors["cuda"]])
    numpy_state = plain["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), numpy_state[2], numpy_state[3], numpy_state[4]))
    python_state = plain["python"]
    random.setstate((python_state[0], tuple(python_state[1]), python_state[2]))


def save_checkpoint(path: Path, model: torch.nn.Module, metadata: dict, optimizer=None, scheduler=None, scaler=None,
                    epoch: int = 0, global_step: int = 0, weight_average_state: dict | None = None) -> Path:
    """Write to a temporary file and rename, so an interrupted save never leaves a broken best.pt / last.pt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_states, plain_states = collect_random_states()
    body = {"format_version": CHECKPOINT_FORMAT_VERSION, "model_state_dict": model.state_dict(), "epoch": int(epoch),
            "global_step": int(global_step), "random_number_generator_states": tensor_states,
            "metadata_json": json.dumps(dict(metadata, python_random_states=plain_states), default=str, ensure_ascii=False)}
    if optimizer is not None:
        body["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        body["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        body["gradient_scaler_state_dict"] = scaler.state_dict()
    if weight_average_state is not None:   # raw weights and their average in ONE file, so a resume cannot mix runs
        body["weight_average_state_dict"] = weight_average_state
    temporary = path.with_name(f".{path.name}.{os.getpid()}.writing")
    torch.save(body, temporary)
    os.replace(temporary, path)
    return path


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> dict:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT_VERSION} checkpoint.")
    checkpoint["metadata"] = json.loads(checkpoint.pop("metadata_json"))
    return checkpoint


def compute_checkpoint_identity(path: Path) -> str:
    from raabta_mvs.run_provenance import compute_file_sha256
    return compute_file_sha256(path)[:16]


def transfer_encoder_weights(source_state_dict: dict, target_model: torch.nn.Module) -> dict:
    """Copy encoder.* tensors (shapes must match); the target's classifier keeps its fresh initialisation."""
    target_state = target_model.state_dict()
    copied, mismatched = [], []
    for key, value in source_state_dict.items():
        if not key.startswith(ENCODER_PREFIX):
            continue
        if key not in target_state or target_state[key].shape != value.shape:
            mismatched.append(key)
            continue
        target_state[key] = value.clone()
        copied.append(key)
    if mismatched:
        raise ValueError(f"encoder tensors do not match the target model: {mismatched[:10]} (different feature schema or model configuration?)")
    expected = [key for key in target_state if key.startswith(ENCODER_PREFIX)]
    if sorted(copied) != sorted(expected):
        raise ValueError(f"source checkpoint lacks encoder tensors: {sorted(set(expected) - set(copied))[:10]}")
    target_model.load_state_dict(target_state)
    return {"copied_tensors": len(copied), "not_transferred": sorted({key.split('.')[0] for key in source_state_dict if not key.startswith(ENCODER_PREFIX)})}
