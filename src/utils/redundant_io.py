import os
from pathlib import Path

import numpy as np
import scipy.io as scio


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_OUTPUT_ROOT = Path(
    os.environ.get("RASRN_OUTPUT_ROOT", PROJECT_ROOT / "outputs")
).expanduser().resolve()


def format_rate(rate):
    return f"{float(rate):g}"


def to_numpy(x, dtype=None):
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    x = np.asarray(x)
    if dtype is not None:
        x = x.astype(dtype)
    return x


def save_unified_hash_codes(
    method,
    dataset,
    bit,
    rate,
    seed,
    img_tst_binary,
    img_tst_label,
    img_trn_binary,
    img_trn_label,
    txt_tst_binary,
    txt_tst_label,
    txt_trn_binary,
    txt_trn_label,
    output_root=None,
):
    output_root = Path(output_root) if output_root else BASELINE_OUTPUT_ROOT
    save_dir = output_root / str(method) / "hash_codes"
    save_dir.mkdir(parents=True, exist_ok=True)
    dataset_tag = str(dataset)
    rate_tag = format_rate(rate)
    file_path = save_dir / f"{method}_{dataset_tag}_rr{rate_tag}_{int(bit)}bit_seed{seed}_hash_codes.mat"
    payload = {
        "img_tst_binary": to_numpy(img_tst_binary, np.float32),
        "img_tst_label": to_numpy(img_tst_label, np.int64),
        "img_trn_binary": to_numpy(img_trn_binary, np.float32),
        "img_trn_label": to_numpy(img_trn_label, np.int64),
        "txt_tst_binary": to_numpy(txt_tst_binary, np.float32),
        "txt_tst_label": to_numpy(txt_tst_label, np.int64),
        "txt_trn_binary": to_numpy(txt_trn_binary, np.float32),
        "txt_trn_label": to_numpy(txt_trn_label, np.int64),
    }
    scio.savemat(file_path, payload)
    print(f"[HashCodes] saved to {file_path}")
    return str(file_path)
