import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURE_ROOT = PROJECT_ROOT / "data" / "clip_features"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "noise_fp_redundant"

DATASETS = {
    "flickr": {
        "feature_dir": "mirflickr",
        "filename": "mirflickr25k-lall-redundant_{rate:g}.mat",
    },
    "nuswide21": {
        "feature_dir": "nuswide",
        "filename": "nuswide21-lall-redundant_{rate:g}.mat",
    },
    "ms-coco": {
        "feature_dir": "coco",
        "filename": "coco-lall-redundant_{rate:g}.mat",
    },
}


# Paper correspondence: Experiments / Datasets and Evaluation Metrics.
# This function implements the redundant-label protocol reported in the paper:
# it preserves every clean positive and samples additional positives only from
# the original negative-label set.
def generate_redundant_labels(labels, redundant_rate, rng):
    """Add redundant false-positive labels to every training sample.

    For sample i, the number of added labels is round(rho * |Y_i|), where
    rho is `redundant_rate` and |Y_i| is the number of clean positives. Only
    clean negative labels can be flipped to positive, so the clean positive
    set is always preserved.
    """
    clean = labels.astype(np.int64)
    noisy = clean.copy()
    flip_mask = np.zeros_like(clean, dtype=np.uint8)
    true_pos_counts = clean.sum(axis=1).astype(np.int64)
    requested_counts = np.rint(redundant_rate * true_pos_counts).astype(np.int64)
    actual_counts = np.zeros(clean.shape[0], dtype=np.int64)

    for i in range(clean.shape[0]):
        negative_idx = np.flatnonzero(clean[i] == 0)
        if negative_idx.size == 0 or requested_counts[i] <= 0:
            continue
        count = min(int(requested_counts[i]), int(negative_idx.size))
        chosen = rng.choice(negative_idx, size=count, replace=False)
        noisy[i, chosen] = 1
        flip_mask[i, chosen] = 1
        actual_counts[i] = count
    return noisy, flip_mask, true_pos_counts, requested_counts, actual_counts


def main():
    parser = argparse.ArgumentParser(description="Generate redundant false-positive noisy labels for RASRN.")
    parser.add_argument("--datasets", nargs="+", default=["flickr", "nuswide21", "ms-coco"])
    parser.add_argument("--rates", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--feature_root", default=str(DEFAULT_FEATURE_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    feature_root = Path(args.feature_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        train_mat = feature_root / DATASETS[dataset]["feature_dir"] / "train.mat"
        labels = np.asarray(sio.loadmat(train_mat)["label"], dtype=np.int64)

        for rate in args.rates:
            out_path = output_dir / DATASETS[dataset]["filename"].format(rate=rate)
            if out_path.exists() and not args.overwrite:
                print(f"[Skip] {out_path}")
                continue
            # Use a deterministic dataset/rate-specific seed so each noise
            # file is reproducible and independent of generation order.
            rate_seed = args.seed + int(round(rate * 1000)) + sum(ord(c) for c in dataset)
            rng = np.random.default_rng(rate_seed)
            noisy, flip_mask, true_pos_counts, requested_counts, actual_counts = generate_redundant_labels(labels, rate, rng)
            sio.savemat(
                out_path,
                {
                    "result": noisy.astype(np.int64),
                    "True": labels.astype(np.int64),
                    "flip_mask": flip_mask.astype(np.uint8),
                    "true_positive_count_per_sample": true_pos_counts.reshape(-1, 1),
                    "requested_redundant_count_per_sample": requested_counts.reshape(-1, 1),
                    "actual_redundant_count_per_sample": actual_counts.reshape(-1, 1),
                    "redundant_rate": np.array([[float(rate)]], dtype=np.float64),
                    "seed": np.array([[int(args.seed)]], dtype=np.int64),
                },
            )
            print(f"[Generated] {out_path}")


if __name__ == "__main__":
    main()
