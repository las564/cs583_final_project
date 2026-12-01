"""Generate stable normalized YOLO pose files."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from yolo_stable_normalization import normalize_yolo_pose_stable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = args.input
    target = args.output

    index = pd.read_csv(
        source / "pose_index.csv",
        dtype={"subject_id": str}
    )

    target.mkdir(parents=True, exist_ok=True)

    for rec in index.itertuples(index=False):
        src = source / rec.pose_path
        dst = target / rec.pose_path
        dst.parent.mkdir(parents=True, exist_ok=True)

        with np.load(src) as data:
            arrays = {k: data[k].copy() for k in data.files}

        arrays["keypoints"] = normalize_yolo_pose_stable(
            arrays["keypoints"]
        )

        np.savez_compressed(dst, **arrays)

    index.to_csv(target / "pose_index.csv", index=False)
    print(f"Generated {len(index)} normalized pose files.")


if __name__ == "__main__":
    main()
