"""Training configuration: defaults, strict validation (unknown keys and invalid ranges are refused), overrides.

Pipeline position: scripts/train_mvs.py, evaluate_mvs.py, preflight_training.py and the notebooks load a YAML file
(configs/mvs_*.yaml) with `load_training_configuration(path, overrides)`. An override is `section.key=value`
(value parsed as YAML), e.g. `training.maximum_epochs=2` or `data.feature_schema=mvs_enhanced`. The resolved
configuration is written to resolved_config.yaml in the experiment folder and hashed into every checkpoint.

All values are starting hyperparameters, not claimed optimal values.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from raabta_mvs.data_augmentation import DEFAULT_AUGMENTATION
from raabta_mvs.model import DEFAULT_MODEL_CONFIGURATION
from raabta_mvs.pose_preprocessing import DEFAULT_PREPROCESSING
from raabta_mvs.sentence_matching import DEFAULT_REJECTION

TRAINING_MODES = ("psl_scratch", "isharah_pretraining", "psl_transfer", "isharah_intermediate")
DEFAULT_TRAINING_CONFIGURATION = {
    "experiment": {"name": "MVS-1_PSL_SCRATCH", "training_mode": "psl_scratch", "seed": 20261125, "deterministic": True,
                   "output_root": "/kaggle/working/raabta_mvs", "smoke_test": False},
    "data": {"dataset_name": "psl", "manifest_path": None, "split_manifest_path": None, "fold_index": 0, "sentence_bank_path": None,
             "feature_schema": "mvs_core", "allowed_training_quality_tiers": ["A", "B"], "allow_mixed_extraction_versions": False,
             "exclude_unreliable_normalization": True, "pose_path_remapping": {}, "batch_size": 16, "validation_batch_size": 16, "num_workers": 2,
             "device_batches": False, "cache_evaluation_batches": False,
             "preload_prepared_sequences": False, "persistent_workers": False, "prefetch_factor": 2,
             "pin_memory": True, "length_bucketing": True, "bucket_size_multiplier": 50, "cache_folder": None,
             "maximum_invalid_alignment_fraction": 0.02, "training_wer_subset_size": 256, "clip_limit_per_partition": None,
             "label_exclusion_list_path": None},
    "preprocessing": copy.deepcopy(DEFAULT_PREPROCESSING),
    "standardization": {"enabled": True, "minimum_standard_deviation": 0.0001, "clipping_standard_deviations": 5.0},
    "augmentation": copy.deepcopy(DEFAULT_AUGMENTATION),
    "model": copy.deepcopy(DEFAULT_MODEL_CONFIGURATION),
    "ctc": {"blank_index": 0, "reduction": "mean", "zero_infinity": True},
    "training": {"cudnn_benchmark": True, "fused_adamw": False, "compile_spatial_encoder": False, "skip_graph_padding": False,
                 "compile_eager_random": False, "sentence_accuracy_every_n_epochs": 1,
                 "maximum_epochs": 80, "learning_rate": 0.0003, "weight_decay": 0.0001, "optimizer": "adamw", "adam_betas": [0.9, 0.999],
                 "adam_epsilon": 0.00000001, "gradient_clip_norm": 1.0, "gradient_accumulation_steps": 1, "mixed_precision": "auto",
                 "scheduler": "reduce_on_plateau", "scheduler_factor": 0.5, "scheduler_patience": 4, "minimum_learning_rate": 0.000001,
                 "early_stopping_patience": 12, "early_stopping_minimum_delta": 0.001, "monitor": "validation_wer", "device": "auto",
                 "session_deadline_minutes": None, "sealed_test_monitoring": False, "maximum_nonfinite_batch_fraction": 0.05,
                 "validation_every_n_epochs": 1, "sealed_test_every_n_epochs": 1,
                 "warmup_epochs": 0, "weight_averaging": "none", "weight_averaging_decay": 0.999},
    "transfer": {"source_checkpoint_path": None, "normalization_statistics": "source",
                 "head_warmup": {"epochs": 3, "freeze_encoder": True, "classifier_learning_rate": 0.001},
                 "full_finetuning": {"maximum_epochs": 50, "encoder_learning_rate": 0.00005, "classifier_learning_rate": 0.0003,
                                     "weight_decay": 0.0001, "gradient_clip_norm": 1.0, "early_stopping_patience": 12, "scheduler_patience": 4}},
    "decoding": {"beam_search": {"enabled": True, "beam_width": 10, "token_pruning_top_k": 20},
                 "test_time_speeds": [1.0], "test_time_combination": "average",
                 # bank_matcher.py: hand-shape templates of the training signers fused with the bank ranking (an extra score
                 # and, in the app, the answer). Off by default.
                 "bank_matcher": {"enabled": False, "sampled_frames": 32, "minimum_hand_frames": 8,
                                  # safety switches (null = off): the matcher may change the answer only when the model's
                                  # top-two margin is at least minimum_model_margin and the right hand is in at least
                                  # minimum_right_hand_coverage of the frames. Tune on validation (scripts/safe_matcher_check.py).
                                  "minimum_model_margin": None, "minimum_right_hand_coverage": None}},
    "rejection": copy.deepcopy(DEFAULT_REJECTION),
    "checkpointing": {"save_best": True, "save_last": True, "save_every_n_epochs": 5, "keep_periodic_checkpoints": 2},
}
DATASET_FOR_MODE = {"psl_scratch": "psl", "isharah_pretraining": "isharah", "psl_transfer": "psl", "isharah_intermediate": "isharah"}
FREE_FORM_KEYS = {("preprocessing",), ("augmentation",), ("model",)}   # validated by their own modules


class TrainingConfigurationError(ValueError):
    """Invalid training configuration (every problem is listed)."""


def merge_strictly(defaults: dict, values: dict, path: str, problems: list[str]) -> dict:
    merged = copy.deepcopy(defaults)
    for key, value in (values or {}).items():
        where = f"{path}.{key}" if path else key
        if key not in defaults:
            problems.append(f"unknown key {where}")
            continue
        if isinstance(defaults[key], dict) and defaults[key] and isinstance(value, dict):
            merged[key] = merge_strictly(defaults[key], value, where, problems)
        else:
            merged[key] = value
    return merged


def validate_training_configuration(configuration: dict) -> list[str]:
    problems = []
    experiment, data, training = configuration["experiment"], configuration["data"], configuration["training"]
    if experiment["training_mode"] not in TRAINING_MODES:
        problems.append(f"experiment.training_mode must be one of {TRAINING_MODES}")
    elif data["dataset_name"] != DATASET_FOR_MODE[experiment["training_mode"]]:
        problems.append(f"training_mode {experiment['training_mode']} trains on {DATASET_FOR_MODE[experiment['training_mode']]}, "
                        f"but data.dataset_name is {data['dataset_name']}")
    if experiment["training_mode"] in ("psl_transfer", "isharah_intermediate") and not configuration["transfer"]["source_checkpoint_path"]:
        problems.append(f"{experiment['training_mode']} needs transfer.source_checkpoint_path")
    for name in ("batch_size", "validation_batch_size"):
        if not isinstance(data[name], int) or data[name] < 1:
            problems.append(f"data.{name} must be a positive integer")
    if not isinstance(data["num_workers"], int) or data["num_workers"] < 0:
        problems.append("data.num_workers must be >= 0")
    for name in ("preload_prepared_sequences", "persistent_workers", "device_batches", "cache_evaluation_batches"):
        if type(data[name]) is not bool:
            problems.append(f"data.{name} must be a boolean")
    if type(data["prefetch_factor"]) is not int or data["prefetch_factor"] < 1:
        problems.append("data.prefetch_factor must be a positive integer")
    if type(data["training_wer_subset_size"]) is not int or data["training_wer_subset_size"] < 0:
        problems.append("data.training_wer_subset_size must be a non-negative integer")
    for name in ("skip_graph_padding", "compile_spatial_encoder", "compile_eager_random", "fused_adamw", "cudnn_benchmark"):
        if type(training[name]) is not bool:
            problems.append(f"training.{name} must be a boolean")
    if training["compile_eager_random"] and not training["compile_spatial_encoder"]:
        problems.append("training.compile_eager_random requires training.compile_spatial_encoder")
    interval = training["sentence_accuracy_every_n_epochs"]
    if type(interval) is not int or interval < 0:
        problems.append("training.sentence_accuracy_every_n_epochs must be a non-negative integer")
    if not set(data["allowed_training_quality_tiers"]) <= {"A", "B", "C"} or not data["allowed_training_quality_tiers"]:
        problems.append("data.allowed_training_quality_tiers must be a non-empty subset of [A, B, C]")
    if not 0 <= data["maximum_invalid_alignment_fraction"] < 1:
        problems.append("data.maximum_invalid_alignment_fraction must be in [0, 1)")
    for name in ("maximum_epochs", "gradient_accumulation_steps", "early_stopping_patience", "scheduler_patience", "validation_every_n_epochs",
                 "sealed_test_every_n_epochs"):
        if not isinstance(training[name], int) or training[name] < (0 if name == "scheduler_patience" else 1):
            problems.append(f"training.{name} must be a positive integer")
    for name in ("learning_rate", "minimum_learning_rate", "adam_epsilon"):
        if not isinstance(training[name], (int, float)) or training[name] <= 0:
            problems.append(f"training.{name} must be > 0")
    if training["optimizer"] != "adamw":
        problems.append("training.optimizer: only adamw is implemented")
    if training["scheduler"] not in ("reduce_on_plateau", "none", "cosine_with_warmup"):
        problems.append("training.scheduler must be reduce_on_plateau, cosine_with_warmup or none")
    if type(training["warmup_epochs"]) is not int or training["warmup_epochs"] < 0 or (
            isinstance(training["maximum_epochs"], int) and training["warmup_epochs"] >= training["maximum_epochs"]):
        problems.append("training.warmup_epochs must be an integer in [0, maximum_epochs)")
    if training["weight_averaging"] not in ("none", "exponential_moving_average"):
        problems.append("training.weight_averaging must be none or exponential_moving_average")
    if not isinstance(training["weight_averaging_decay"], float) or not 0 < training["weight_averaging_decay"] < 1:
        problems.append("training.weight_averaging_decay must be a number in (0, 1)")
    if training["mixed_precision"] not in ("auto", "bf16", "fp16", "none"):
        problems.append("training.mixed_precision must be auto, bf16, fp16 or none")
    if training["monitor"] != "validation_wer":
        problems.append("training.monitor must be validation_wer (checkpoints are never selected on training loss)")
    if not 0 < training["scheduler_factor"] < 1:
        problems.append("training.scheduler_factor must be in (0, 1)")
    if configuration["ctc"] != {"blank_index": 0, "reduction": "mean", "zero_infinity": True}:
        problems.append("ctc must be {blank_index: 0, reduction: mean, zero_infinity: true} (invalid alignments are counted and excluded explicitly)")
    if configuration["transfer"]["normalization_statistics"] not in ("source", "target"):
        problems.append("transfer.normalization_statistics must be source or target")
    for name, value in configuration["model"].items():
        if name.endswith("dropout") and not 0 <= value < 1:
            problems.append(f"model.{name} must be in [0, 1)")
    smoothing = configuration["preprocessing"]["temporal_smoothing"]
    if type(smoothing["enabled"]) is not bool:
        problems.append("preprocessing.temporal_smoothing.enabled must be a boolean")
    if type(smoothing["window_frames"]) is not int or smoothing["window_frames"] < 1 or smoothing["window_frames"] % 2 == 0:
        problems.append("preprocessing.temporal_smoothing.window_frames must be an odd positive integer")
    flip = configuration["augmentation"]["horizontal_flip"]
    if type(flip["enabled"]) is not bool or not isinstance(flip["probability"], (int, float)) or not 0 <= flip["probability"] <= 1:
        problems.append("augmentation.horizontal_flip needs enabled (boolean) and probability in [0, 1]")
    if flip["enabled"] and data["device_batches"]:
        problems.append("augmentation.horizontal_flip runs only in the CPU loader: set data.device_batches to false")
    from raabta_mvs.feature_extraction import FEATURE_PRESETS
    if data["feature_schema"] not in FEATURE_PRESETS:
        problems.append(f"data.feature_schema must be one of {sorted(FEATURE_PRESETS)}")
    return problems


def parse_override(text: str) -> tuple[list[str], object]:
    if "=" not in text:
        raise TrainingConfigurationError(f"override {text!r} must look like section.key=value")
    key, value = text.split("=", 1)
    return key.strip().split("."), yaml.safe_load(value)


def apply_overrides(values: dict, overrides: list[str]) -> dict:
    values = copy.deepcopy(values)
    for override in overrides or []:
        keys, value = parse_override(override)
        target = values
        for key in keys[:-1]:
            target = target.setdefault(key, {})
        target[keys[-1]] = value
    return values


def load_training_configuration(path: str | Path | None, overrides: list[str] | None = None) -> dict:
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path else {}
    values = apply_overrides(values or {}, overrides or [])
    problems: list[str] = []
    configuration = merge_strictly(DEFAULT_TRAINING_CONFIGURATION, values, "", problems)
    if not problems:
        problems = validate_training_configuration(configuration)
    if problems:
        raise TrainingConfigurationError("invalid training configuration:\n  " + "\n  ".join(problems))
    return configuration


def save_configuration(configuration: dict, path: Path) -> None:
    Path(path).write_text(yaml.safe_dump(configuration, sort_keys=False, allow_unicode=True), encoding="utf-8")
