"""Cross-lingual transfer: build training phases and move the encoder between datasets.

Pipeline position: experiment_pipeline.py for training modes psl_transfer (Experiment 2: Isharah -> PSL; and the
last step of Experiment 3) and isharah_intermediate (Experiment 3: PSL -> Isharah intermediate training).

Transferred: spatial encoder (input projection + its normalisation), temporal convolution blocks, BiLSTM, encoder
output normalisation. NOT transferred: the source classification head, source vocabulary, source sentence bank,
optimizer and scheduler state. The feature schema must be identical (checked by identity) and the encoder
architecture is taken from the source checkpoint. A new head for the target vocabulary is initialised; phase 1
(head_warmup) trains only the head with the encoder frozen, phase 2 (full_finetuning) trains both with separate
learning rates. Each phase builds a new optimizer and scheduler. Transfer is not assumed to help: Experiment 2/3 are
compared with Experiment 1 on the same PSL split, and negative transfer is reported as such.
"""

from __future__ import annotations

from raabta_mvs.feature_extraction import check_feature_schema_compatibility
from raabta_mvs.training import TrainingPhase


def build_scratch_phases(training: dict) -> list[TrainingPhase]:
    return [TrainingPhase("scratch", training["maximum_epochs"], training["learning_rate"], training["learning_rate"], training["weight_decay"],
                          training["gradient_clip_norm"], training["scheduler_patience"], training["early_stopping_patience"])]


def build_transfer_phases(transfer: dict, training: dict) -> list[TrainingPhase]:
    warmup, full = transfer["head_warmup"], transfer["full_finetuning"]
    phases = []
    if warmup["epochs"] > 0:
        phases.append(TrainingPhase("head_warmup", warmup["epochs"], None if warmup["freeze_encoder"] else full["encoder_learning_rate"],
                                    warmup["classifier_learning_rate"], full["weight_decay"], full["gradient_clip_norm"],
                                    training["scheduler_patience"], None))
    phases.append(TrainingPhase("full_finetuning", full["maximum_epochs"], full["encoder_learning_rate"], full["classifier_learning_rate"],
                                full["weight_decay"], full["gradient_clip_norm"], full["scheduler_patience"], full["early_stopping_patience"]))
    return phases


def check_transfer_source(source_metadata: dict, target_feature_schema: dict) -> None:
    check_feature_schema_compatibility(target_feature_schema, source_metadata["feature_schema"])
    if source_metadata.get("checkpoint_kind") not in ("best", "last", "periodic"):
        raise ValueError("transfer source must be a training checkpoint (best.pt recommended).")
