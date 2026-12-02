"""Squat pose features from reduced COCO body joints (5 through 16)."""
import numpy as np

SIDE_JOINTS = {"left": (0, 6, 8, 10), "right": (1, 7, 9, 11)}
SQUAT_FEATURE_NAMES = ("knee_angle", "hip_angle", "torso_inclination", "shin_inclination")


def joint_angle(a, b, c):
    u, v = a - b, c - b
    dot = np.sum(u * v, axis=-1)
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return np.degrees(np.arctan2(np.abs(cross), dot))


def inclination(a, b):
    v = b - a
    return np.degrees(np.arctan2(np.abs(v[..., 0]), np.abs(v[..., 1])))


def select_side(valid_mask):
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if valid_mask.ndim != 2 or valid_mask.shape[1] != 12:
        raise ValueError(f"Expected validity mask (T, 12), got {valid_mask.shape}")
    return max(SIDE_JOINTS, key=lambda side: valid_mask[:, SIDE_JOINTS[side]].mean())


def extract_squat_features(xy, side="left"):
    xy = np.asarray(xy, dtype=np.float32)
    if xy.ndim != 3 or xy.shape[1:] != (12, 2):
        raise ValueError(f"Expected pose (T, 12, 2), got {xy.shape}")
    if side not in SIDE_JOINTS:
        raise ValueError(f"Unknown side: {side}")
    s, h, k, a = SIDE_JOINTS[side]
    shoulder, hip, knee, ankle = xy[:, s], xy[:, h], xy[:, k], xy[:, a]
    return np.stack([
        joint_angle(hip, knee, ankle),
        joint_angle(shoulder, hip, knee),
        inclination(hip, shoulder),
        inclination(ankle, knee),
    ], axis=-1).astype(np.float32)


def pose_to_features(xy, representation="angles", valid_mask=None, side="auto"):
    xy = np.asarray(xy, dtype=np.float32)
    if xy.ndim != 3 or xy.shape[1:] != (12, 2):
        raise ValueError(f"Expected pose (T, 12, 2), got {xy.shape}")
    if not np.isfinite(xy).all():
        raise ValueError("Pose has nonfinite coordinates")
    coords = xy.reshape(len(xy), 24)
    if representation == "coordinates":
        return coords
    if representation not in ("angles", "combined"):
        raise ValueError(f"Unknown representation: {representation}")
    if side == "auto":
        if valid_mask is None:
            raise ValueError("valid_mask required for automatic side selection")
        side = select_side(valid_mask)
    angles = extract_squat_features(xy, side) / 180.0
    if representation == "angles":
        return angles
    return np.concatenate([coords, angles], axis=-1).astype(np.float32)
