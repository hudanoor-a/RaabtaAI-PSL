"""Camera and signer changes applied to a RAW (frames, 1662) MediaPipe Holistic clip, for stress tests (no training).

Pipeline position: scripts/stress_test_checkpoints.py applies one of these to the raw pose file, then the clip goes
through the checkpoint's own evaluation path (read_pose_clip -> normalise -> trim -> resample -> length policy ->
features -> model -> sentence bank -> bank matcher). numpy only.

Coordinates are MediaPipe's normalised image coordinates (0..1). The PSL files have no frame size, so the pipeline
treats the frame as square; shifts, zooms and rotations are applied in those same coordinates. A missing part is all
zeros in the raw row and stays all zeros (only detected parts are moved).

Camera crop rule after a geometric change (what MediaPipe would still see): a hand with fewer than half of its 21
points inside the frame is dropped (zeroed); a body point outside the frame gets visibility 0 (the pipeline then masks
it); a face with fewer than half of its points inside the frame is dropped. The pipeline's own rules do the rest.

Conditions (name -> function of (raw, generator)):
  shift_x_<f>        whole body moved right by f of the frame width
  shift_y_<f>        whole body moved down by f of the frame height
  zoom_<s>           scale s about the frame centre (s > 1 zoom in: hands and hips leave the frame; s < 1 zoom out)
  rotate_<d>         in-plane rotation by d degrees about the frame centre
  keep_1_of_<n>      lower frame rate: every n-th frame kept
  jitter_<k>         independent Gaussian noise on x, y of every detected point, sd = k x the clip's shoulder width
  drop_<side>_<f>    one hand missing for one contiguous span of f of the frames (random start)
  mirror             left-right mirror (a left-handed signer): x -> 1 - x, left and right hands swapped, body and the
                     model's 20 face points swapped with their mirror partners
"""

from __future__ import annotations

import zlib

import numpy as np

BODY_SLICE, LEFT_SLICE, RIGHT_SLICE, FACE_SLICE = slice(0, 132), slice(132, 195), slice(195, 258), slice(258, 1662)
BODY_MIRROR_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
                     (23, 24), (25, 26), (27, 28), (29, 30), (31, 32))
# mirror partners among the 20 face-mesh points the compact_89 model uses (landmark_schema.COMPACT_FACE_MESH_POINTS);
# 0, 17, 13 and 14 lie on the middle line. Other face points are mirrored in place (the model does not use them).
FACE_MIRROR_PAIRS = ((61, 291), (33, 263), (133, 362), (159, 386), (145, 374), (70, 300), (105, 334), (107, 336))
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12


def views(raw: np.ndarray) -> dict:
    """xy views (writable) and point arrays of each part of a (T, 1662) array."""
    frames = raw.shape[0]
    return {"body": raw[:, BODY_SLICE].reshape(frames, 33, 4), "left": raw[:, LEFT_SLICE].reshape(frames, 21, 3),
            "right": raw[:, RIGHT_SLICE].reshape(frames, 21, 3), "face": raw[:, FACE_SLICE].reshape(frames, 468, 3)}


def present(points: np.ndarray) -> np.ndarray:
    """(T,) True where the part was detected (not all zeros)."""
    return np.any(points != 0, axis=(1, 2))


def transform_xy(raw: np.ndarray, function) -> np.ndarray:
    """Apply function(xy (N, 2)) -> xy to every DETECTED part, then the camera crop rule."""
    out = np.array(raw, dtype=np.float32, copy=True)
    parts = views(out)
    for name, points in parts.items():
        detected = present(points)
        if detected.any():
            block = points[detected]
            shape = block[..., :2].shape
            block[..., :2] = function(block[..., :2].reshape(-1, 2)).reshape(shape)
            points[detected] = block
    apply_camera_crop(out, parts)
    return out


def inside_frame(xy: np.ndarray) -> np.ndarray:
    return (xy >= 0).all(-1) & (xy <= 1).all(-1)


def apply_camera_crop(raw: np.ndarray, parts: dict | None = None) -> None:
    parts = parts if parts is not None else views(raw)
    for name in ("left", "right", "face"):
        points = parts[name]
        detected = present(points)
        lost = detected & (inside_frame(points[..., :2]).mean(axis=1) < 0.5)
        points[lost] = 0.0
    body = parts["body"]
    detected = present(body)
    outside = ~inside_frame(body[..., :2]) & detected[:, None]
    body[..., 3][outside] = 0.0


def shift(raw, generator, dx: float = 0.0, dy: float = 0.0):
    return transform_xy(raw, lambda xy: xy + np.array([dx, dy], dtype=np.float32))


def zoom(raw, generator, scale: float):
    return transform_xy(raw, lambda xy: 0.5 + scale * (xy - 0.5))


def rotate(raw, generator, degrees: float):
    angle = np.deg2rad(degrees)
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
    return transform_xy(raw, lambda xy: 0.5 + (xy - 0.5) @ matrix.T)


def keep_every(raw, generator, step: int):
    return np.array(raw[::step], dtype=np.float32, copy=True)


def shoulder_width(raw: np.ndarray) -> float:
    body = views(np.asarray(raw))["body"]
    usable = (body[:, LEFT_SHOULDER, 3] >= 0.5) & (body[:, RIGHT_SHOULDER, 3] >= 0.5)
    widths = np.linalg.norm(body[usable, LEFT_SHOULDER, :2] - body[usable, RIGHT_SHOULDER, :2], axis=1)
    return float(np.median(widths)) if widths.size else 0.25


def jitter(raw, generator, fraction: float):
    out = np.array(raw, dtype=np.float32, copy=True)
    sd = fraction * shoulder_width(raw)
    for points in views(out).values():
        detected = present(points)
        noise = generator.normal(0.0, sd, size=points[..., :2].shape).astype(np.float32)
        points[..., :2] += noise * detected[:, None, None]
    return out


def jitter_parts(raw, generator, fraction: float, names: tuple[str, ...]):
    """jitter on the named parts only (follow-up: which part makes the model sensitive)."""
    out = np.array(raw, dtype=np.float32, copy=True)
    sd = fraction * shoulder_width(raw)
    parts = views(out)
    for name in names:
        points = parts[name]
        detected = present(points)
        points[..., :2] += generator.normal(0.0, sd, size=points[..., :2].shape).astype(np.float32) * detected[:, None, None]
    return out


def smooth(raw, window: int = 5):
    """Centred moving average of x, y over the frames where each part is detected (an app-side landmark filter)."""
    out = np.array(raw, dtype=np.float32, copy=True)
    for points in views(out).values():
        detected = present(points).astype(np.float32)
        values = points[..., :2] * detected[:, None, None]
        kernel = np.ones(window, dtype=np.float32)
        total = np.apply_along_axis(lambda column: np.convolve(column, kernel, mode="same"), 0, values.reshape(len(values), -1))
        weight = np.convolve(detected, kernel, mode="same")
        averaged = (total / np.maximum(weight, 1)[:, None]).reshape(values.shape)
        keep = detected.astype(bool)
        points[keep, :, :2] = averaged[keep]
    return out


def drop_hand(raw, generator, side: str, fraction: float):
    out = np.array(raw, dtype=np.float32, copy=True)
    frames = out.shape[0]
    span = max(1, int(round(fraction * frames)))
    start = int(generator.integers(0, frames - span + 1))
    views(out)[side][start:start + span] = 0.0
    return out


def mirror(raw, generator):
    out = np.array(raw, dtype=np.float32, copy=True)
    parts = views(out)
    for points in parts.values():
        detected = present(points)
        points[detected, :, 0] = 1.0 - points[detected, :, 0]
    left, right = parts["left"].copy(), parts["right"].copy()
    parts["left"][:], parts["right"][:] = right, left
    for first, second in BODY_MIRROR_PAIRS:
        parts["body"][:, [first, second]] = parts["body"][:, [second, first]]
    for first, second in FACE_MIRROR_PAIRS:
        parts["face"][:, [first, second]] = parts["face"][:, [second, first]]
    return out


def build_conditions() -> dict:
    """name -> (group, strength label, function(raw, generator))."""
    conditions = {"clean": ("clean", "-", lambda raw, generator: np.array(raw, dtype=np.float32, copy=True))}
    for value in (0.1, 0.2, 0.3):
        conditions[f"shift_x_{value:g}"] = ("shift", f"right {value:g} frame", lambda r, g, v=value: shift(r, g, dx=v))
    conditions["shift_y_0.15"] = ("shift", "down 0.15 frame", lambda r, g: shift(r, g, dy=0.15))
    for value in (0.6, 0.8, 1.2, 1.4):
        conditions[f"zoom_{value:g}"] = ("zoom", f"x{value:g}", lambda r, g, v=value: zoom(r, g, v))
    for value in (5, 10, 15):
        conditions[f"rotate_{value}"] = ("rotation", f"{value} deg", lambda r, g, v=value: rotate(r, g, v))
    for value in (2, 3):
        conditions[f"keep_1_of_{value}"] = ("frame rate", f"keep 1 of {value}", lambda r, g, v=value: keep_every(r, g, v))
    for value in (0.01, 0.03, 0.06):
        conditions[f"jitter_{value:g}"] = ("jitter", f"sd {value:g} shoulder", lambda r, g, v=value: jitter(r, g, v))
    for side, value in (("right", 0.25), ("right", 0.5), ("left", 0.5)):
        conditions[f"drop_{side}_{value:g}"] = ("hand missing", f"{side} hand, {int(value * 100)}% of frames",
                                                lambda r, g, s=side, v=value: drop_hand(r, g, s, v))
    conditions["mirror"] = ("mirror", "left-right", lambda r, g: mirror(r, g))
    # follow-up conditions (run separately): where the jitter sensitivity comes from, and whether a 5-frame filter helps
    conditions["jitter_hands_0.03"] = ("jitter follow-up", "sd 0.03, hands only", lambda r, g: jitter_parts(r, g, 0.03, ("left", "right")))
    conditions["jitter_body_face_0.03"] = ("jitter follow-up", "sd 0.03, body and face only",
                                           lambda r, g: jitter_parts(r, g, 0.03, ("body", "face")))
    conditions["jitter_body_0.03"] = ("jitter follow-up", "sd 0.03, body only", lambda r, g: jitter_parts(r, g, 0.03, ("body",)))
    conditions["jitter_face_0.03"] = ("jitter follow-up", "sd 0.03, face only", lambda r, g: jitter_parts(r, g, 0.03, ("face",)))
    conditions["smooth_only"] = ("jitter follow-up", "5-frame filter, no jitter", lambda r, g: smooth(r))
    conditions["jitter_0.03_smoothed"] = ("jitter follow-up", "sd 0.03, then 5-frame filter", lambda r, g: smooth(jitter(r, g, 0.03)))
    return conditions


def condition_generator(clip_id: str, condition: str, seed: int = 0) -> np.random.Generator:
    """Same random draw for a clip and condition on every run and machine."""
    return np.random.default_rng([seed, zlib.crc32(clip_id.encode()), zlib.crc32(condition.encode())])
