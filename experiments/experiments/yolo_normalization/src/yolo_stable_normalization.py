import numpy as np
import pandas as pd

def normalize_yolo_pose_stable(kp, threshold=0.5, max_gap=5):
    """Video-level torso scaling and short-gap hip-center interpolation."""
    xy = kp[:, :, :2].astype(np.float32).copy()
    conf = kp[:, :, 3].astype(np.float32).copy()
    T, J, _ = xy.shape

    valid = (
        np.isfinite(xy).all(axis=2)
        & np.isfinite(conf)
        & (conf >= threshold)
    )

    centers = np.full((T, 2), np.nan, dtype=np.float32)
    scales = []

    for t in range(T):
        hips = [j for j in [11, 12] if valid[t, j]]
        shoulders = [j for j in [5, 6] if valid[t, j]]

        if hips:
            centers[t] = xy[t, hips].mean(axis=0)

        if hips and shoulders:
            sh = xy[t, shoulders].mean(axis=0)
            scale = np.linalg.norm(sh - centers[t])
            if np.isfinite(scale) and scale > 1e-6:
                scales.append(scale)

    # Video-level constant torso scale
    video_scale = float(np.median(scales)) if scales else np.nan

    if not np.isfinite(video_scale) or video_scale < 1e-6:
        raise ValueError("No valid torso scale in video")

    # Interpolate short internal gaps only
    center_df = pd.DataFrame(centers, columns=["x", "y"])
    centers = center_df.interpolate(
        method="linear",
        limit=max_gap,
        limit_area="inside"
    ).to_numpy(dtype=np.float32)

    output = np.zeros_like(kp)
    output[:, :, 2] = np.nan

    usable_frames = np.isfinite(centers).all(axis=1)

    for t in range(T):
        if not usable_frames[t]:
            continue

        good_joints = valid[t]
        output[t, good_joints, :2] = (
            xy[t, good_joints] - centers[t]
        ) / video_scale
        output[t, good_joints, 3] = conf[t, good_joints]

    return output
