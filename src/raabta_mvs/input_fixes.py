"""Two scoring-time fixes for the input clip, chosen by the screen in results/tt_screen (REPORT.md):

  frame fill          when the video timing shows missing frames (a slow camera, or dropped frames), the missing
                      frames are filled back to the training frame rate by straight-line blending between the
                      neighbouring frames. It does nothing when no frames are missing or when the timing is unknown.
  shoulder leveling   every frame is turned about the shoulder midpoint so the line between the shoulders is flat.

Pipeline position: on the raw (T, 1662) clip, before the checkpoint's own path (normalise -> trim -> features ->
model), in this order: frame fill, then leveling. Used by inference.run_inference and
model_package.SignLanguageTranslator; a model package turns both on by default (model_package.json defaults), plain
checkpoints keep them off.

fill_dropped, shoulder_angles and level_shoulders are copied unchanged from scripts/tt_screen.py (helm/tt-screen
b9a9311), the code that was screened, so results match the screen. fill_at_positions is the same rule for kept frames
at any times (a camera rate that is not 1/2 or 1/3 of the training rate, or single dropped frames seen in the
timestamps); for kept frames at whole-number steps it gives exactly what fill_dropped gives.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from raabta_mvs import pose_perturbations as perturb

LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
FRAME_RATE_TOLERANCE = 0.15       # a camera rate within 15% of the training rate counts as the training rate
DROPPED_FRAME_GAP = 1.5           # a gap of 1.5 training frames or more between two frames means a frame is missing
LARGEST_STEP = 10.0               # slower than training rate / 10 (3 fps): the timing is taken as wrong, fill skipped
LARGEST_FILLED_LENGTH = 6000      # frames after fill (200 s at 30 fps); longer: fill skipped
DEFAULT_TRAINING_FRAMES_PER_SECOND = 30.0   # the PSL training videos (about 30 fps; the pose files store no rate)


# ---- the screened code (scripts/tt_screen.py, helm/tt-screen b9a9311), unchanged -------------------------------------

def fill_dropped(kept: np.ndarray, step: int) -> np.ndarray:
    """Frames kept at 1 of `step`: fill back to the original rate by linear interpolation between neighbouring kept
    frames (all values of a part, body visibility included), only where that part is detected in both neighbours;
    otherwise the nearer kept frame is copied (a missing part stays missing). (len - 1) * step + 1 frames: nothing is
    invented after the last kept frame."""
    count = kept.shape[0]
    if count < 2 or step < 2:
        return np.array(kept, dtype=np.float32, copy=True)
    length = (count - 1) * step + 1
    index = np.arange(length)
    left = np.minimum(index // step, count - 2)
    weight = (index - left * step) / step
    right = left + 1
    out = np.empty((length, kept.shape[1]), dtype=np.float32)
    for part in (perturb.BODY_SLICE, perturb.LEFT_SLICE, perturb.RIGHT_SLICE, perturb.FACE_SLICE):
        block = kept[:, part].astype(np.float64)
        detected = np.any(block != 0, axis=1)
        both = detected[left] & detected[right]
        nearest = np.where(weight < 0.5, left, right)
        blended = (1 - weight)[:, None] * block[left] + weight[:, None] * block[right]
        out[:, part] = np.where(both[:, None], blended, block[nearest])
    return out


def shoulder_angles(raw: np.ndarray, minimum_visibility: float) -> np.ndarray:
    """(T,) angle of the line right shoulder -> left shoulder in image x, y (nan where a shoulder is not usable)."""
    body = perturb.views(np.asarray(raw))["body"]
    usable = (body[:, LEFT_SHOULDER, 3] >= minimum_visibility) & (body[:, RIGHT_SHOULDER, 3] >= minimum_visibility)
    usable &= np.any(body[:, :, :2] != 0, axis=(1, 2))
    vector = body[:, LEFT_SHOULDER, :2].astype(np.float64) - body[:, RIGHT_SHOULDER, :2]
    angle = np.arctan2(vector[:, 1], vector[:, 0])
    return np.where(usable, angle, np.nan)


def level_shoulders(raw: np.ndarray, minimum_visibility: float, per_frame: bool) -> np.ndarray:
    """Rotate each frame's detected points about the shoulder midpoint so the shoulder line is level.
    per_frame: each frame's own angle (frames without both shoulders use the clip median); else the clip median for all."""
    out = np.array(raw, dtype=np.float32, copy=True)
    angles = shoulder_angles(out, minimum_visibility)
    if not np.isfinite(angles).any():
        return out
    median = float(np.nanmedian(angles))
    angles = np.where(np.isfinite(angles), angles, median) if per_frame else np.full(len(angles), median)
    parts = perturb.views(out)
    body = parts["body"]
    usable = np.isfinite(shoulder_angles(out, minimum_visibility))
    middle = (body[:, LEFT_SHOULDER, :2].astype(np.float64) + body[:, RIGHT_SHOULDER, :2]) / 2
    if usable.any():
        middle[~usable] = np.median(middle[usable], axis=0)
    else:
        middle[:] = 0.5
    cos, sin = np.cos(-angles), np.sin(-angles)
    for points in parts.values():
        detected = perturb.present(points)
        xy = points[..., :2].astype(np.float64) - middle[:, None, :]
        rotated = np.stack([cos[:, None] * xy[..., 0] - sin[:, None] * xy[..., 1],
                            sin[:, None] * xy[..., 0] + cos[:, None] * xy[..., 1]], axis=-1) + middle[:, None, :]
        points[detected, :, :2] = rotated[detected].astype(np.float32)
    return out


# ---- frame fill from the app's timing ----------------------------------------------------------------------------------

def fill_at_positions(kept: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """fill_dropped's rule for kept frames at any increasing positions, measured in frames at the training rate with the
    first at 0: output frame k sits at position k, for k = 0 .. the last kept position."""
    count = kept.shape[0]
    positions = np.asarray(positions, dtype=np.float64)
    if count < 2:
        return np.array(kept, dtype=np.float32, copy=True)
    length = int(np.floor(positions[-1] + 1e-6)) + 1
    index = np.arange(length, dtype=np.float64)
    left = np.clip(np.searchsorted(positions, index, side="right") - 1, 0, count - 2)
    right = left + 1
    weight = np.clip((index - positions[left]) / (positions[right] - positions[left]), 0.0, 1.0)
    out = np.empty((length, kept.shape[1]), dtype=np.float32)
    for part in (perturb.BODY_SLICE, perturb.LEFT_SLICE, perturb.RIGHT_SLICE, perturb.FACE_SLICE):
        block = kept[:, part].astype(np.float64)
        detected = np.any(block != 0, axis=1)
        both = detected[left] & detected[right]
        nearest = np.where(weight < 0.5, left, right)
        blended = (1 - weight)[:, None] * block[left] + weight[:, None] * block[right]
        out[:, part] = np.where(both[:, None], blended, block[nearest])
    return out


def frame_positions(frame_count: int, training_frames_per_second: float, frames_per_second: float | None = None,
                    frame_timestamps=None) -> tuple[np.ndarray | None, str | None]:
    """(position of each frame in frames at the training rate, first at 0; or None when the timing is unknown or
    unusable, note). Timestamps (seconds, one per frame) win over a frame rate."""
    if frame_timestamps is not None:
        try:
            times = np.asarray(frame_timestamps, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return None, "frame timestamps are not numbers; frame fill skipped"
        if times.shape[0] != frame_count:
            return None, f"{times.shape[0]} frame timestamps for {frame_count} frames; frame fill skipped"
        if not np.isfinite(times).all() or (frame_count > 1 and not (np.diff(times) > 0).all()):
            return None, "frame timestamps must be finite and increasing; frame fill skipped"
        positions = (times - times[0]) * float(training_frames_per_second)
    elif frames_per_second:
        rate = float(frames_per_second)
        if not np.isfinite(rate) or rate <= 0:
            return None, f"frame rate {frames_per_second!r} is not usable; frame fill skipped"
        positions = np.arange(frame_count, dtype=np.float64) * (float(training_frames_per_second) / rate)
    else:
        return None, None
    whole = np.round(positions)
    return np.where(np.abs(positions - whole) <= 1e-6, whole, positions), None


def frames_are_missing(positions: np.ndarray) -> bool:
    """The camera is slower than the training rate by more than FRAME_RATE_TOLERANCE, or a frame was dropped."""
    gaps = np.diff(positions)
    return gaps.size > 0 and (float(np.median(gaps)) > 1 + FRAME_RATE_TOLERANCE or float(gaps.max()) >= DROPPED_FRAME_GAP)


def fill_missing_frames(raw: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Whole-number equal steps (a 15 or 10 fps camera for a 30 fps model): the screened fill_dropped itself;
    otherwise fill_at_positions."""
    steps = np.diff(positions)
    if np.all(positions == np.round(positions)) and steps.size and np.all(steps == steps[0]) and steps[0] >= 2:
        return fill_dropped(raw, int(steps[0]))
    return fill_at_positions(raw, positions)


def fix_landmarks(raw: np.ndarray, minimum_visibility: float, *, frame_fill: bool, shoulder_leveling: bool,
                  training_frames_per_second: float | None = None, frames_per_second: float | None = None,
                  frame_timestamps=None) -> tuple[np.ndarray, dict, list[str]]:
    """(fixed raw clip, what was done, notes). Frame fill first (only when the timing shows missing frames), then
    per-frame shoulder leveling, as screened."""
    training = float(training_frames_per_second or DEFAULT_TRAINING_FRAMES_PER_SECOND)
    info = {"frame_fill": bool(frame_fill), "frame_fill_applied": False, "frames_received": int(raw.shape[0]),
            "frames_after_fill": int(raw.shape[0]), "shoulder_leveling": bool(shoulder_leveling)}
    notes: list[str] = []
    out = raw
    if frame_fill:
        positions, note = frame_positions(raw.shape[0], training, frames_per_second, frame_timestamps)
        if note:
            notes.append(note)
        if positions is not None and frames_are_missing(positions):
            gaps = np.diff(positions)
            if float(np.median(gaps)) > LARGEST_STEP or positions[-1] + 1 > LARGEST_FILLED_LENGTH:
                notes.append(f"frame timing looks wrong (about {training / float(np.median(gaps)):.3g} fps); frame fill skipped")
            else:
                out = fill_missing_frames(out, positions)
                info.update(frame_fill_applied=True, frames_after_fill=int(out.shape[0]))
                notes.append(f"frame fill: {raw.shape[0]} frames filled to {out.shape[0]} at {training:g} fps (the training rate)")
    if shoulder_leveling:
        out = level_shoulders(out, minimum_visibility, per_frame=True)
    return out, info, notes


def apply_input_fixes(clip, minimum_visibility: float, *, frame_fill: bool, shoulder_leveling: bool,
                      training_frames_per_second: float | None = None, frames_per_second: float | None = None,
                      frame_timestamps=None):
    """(PoseClip, info, notes): the clip rebuilt from its fixed raw values (pose_loading.build_pose_clip, as a read
    file would be), or the same clip when nothing changed. After a fill the hand source is inferred again and a known
    clip frame rate becomes the training rate."""
    from raabta_mvs.pose_loading import build_pose_clip
    fixed, info, notes = fix_landmarks(clip.landmarks, minimum_visibility, frame_fill=frame_fill, shoulder_leveling=shoulder_leveling,
                                       training_frames_per_second=training_frames_per_second, frames_per_second=frames_per_second,
                                       frame_timestamps=frame_timestamps)
    if not (info["frame_fill_applied"] or shoulder_leveling):
        return clip, info, notes
    record = clip.record
    if info["frame_fill_applied"]:
        record = dataclasses.replace(record, hand_source_path=None, frames_per_second=(
            float(training_frames_per_second or DEFAULT_TRAINING_FRAMES_PER_SECOND) if record.frames_per_second else None))
    rebuilt = build_pose_clip(record, fixed, minimum_visibility, record.clip_id)
    rebuilt.notes = [note for note in clip.notes if note not in rebuilt.notes] + list(rebuilt.notes)
    return rebuilt, info, notes
