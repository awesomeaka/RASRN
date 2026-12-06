# Redundancy-Aware Supervision Rectification Network for Robust Cross-Modal Hashing Retrieval

This package contains the complete training code, redundant-label generation code, noisy-label files, and the pretrained histogram calibrator for Redundancy-Aware Supervision Rectification Network (RASRN). The CLIP features are provided separately via Baidu Netdisk due to their large size.

## Structure

```text
RASRN-1/
|-- data/
|   |-- clip_features/
|   |   |-- mirflickr/       # Download separately
|   |   |-- coco/            # Download separately
|   |   `-- nuswide/         # Download separately
|   `-- noise_fp_redundant/
|-- preprocess/generate_redundant_fp_noise.py
|-- src/
|   |-- train_rasrn.py
|   |-- run_rasrn.py
|   |-- losses/
|   |-- modules/
|   `-- utils/
|-- weights/histogram_calibrator.ckpt
|-- outputs/rasrn_outputs/
`-- requirement.txt
```

## Environment

### Hardware and system versions

The following environment was verified with the released code during the reproducibility checks. The operating system, kernel, CPU, RAM, Python, and PyTorch versions also match the original environment record. The exact NVIDIA driver version below was checked on the current machine.

| Component | Version or configuration |
| --- | --- |
| GPU | 2 x NVIDIA GeForce RTX 4090, 24 GB memory per GPU |
| CPU | 13th Gen Intel Core i9-13900K |
| System memory | 125 GiB |
| Operating system | Ubuntu 22.04.3 LTS |
| Linux kernel | 6.8.0-45-generic |
| Architecture | x86_64 |
| NVIDIA driver | 550.107.02 |
| Python | 3.9.25 |
| PyTorch | 2.7.1+cu118 |
| PyTorch CUDA runtime | 11.8 |
| cuDNN | 9.1.0; CUDA 11 wheel version 9.1.0.70 |

One experiment uses one CUDA GPU. The second GPU is used to run separate experiments; two GPUs are not required for a single training run. The hardware above is the verified reference configuration.

### Required Python packages

The following are the direct dependencies used by this package. These versions match `requirement.txt` and the environment used for the reproducibility checks.

| pip package name | Version | Use |
| --- | --- | --- |
| `torch` | `2.7.1+cu118` | Hash networks, losses, optimization, and CUDA evaluation |
| `numpy` | `1.26.4` | Label matrices and numerical operations |
| `scipy` | `1.13.1` | MATLAB data loading and result export |
| `scikit-learn` | `1.6.1` | Gaussian mixture models |
| `tqdm` | `4.67.1` | Evaluation progress bars |

The verified installation tools are `pip==26.0.1`, `setuptools==80.9.0`, and `wheel==0.45.1`. PyTorch also installs its dependencies, including `nvidia-cuda-runtime-cu11==11.8.89` and `nvidia-cudnn-cu11==9.1.0.70`.

The CUDA-enabled PyTorch wheel provides the required CUDA runtime and cuDNN libraries. A separate CUDA Toolkit installation is not required by these scripts. The NVIDIA driver must support CUDA 11.8. The CUDA version displayed by `nvidia-smi` describes driver capability; `torch.version.cuda` identifies the runtime used by PyTorch.

### Installation

Use a Linux Bash terminal and run these commands from the project root after unpacking the whole folder:

```bash
conda create -n rasrn python=3.9.25 -y
conda activate rasrn
python -m pip install pip==26.0.1 setuptools==80.9.0 wheel==0.45.1
python -m pip install -r requirement.txt
```

Alternatively, after creating and activating the environment, install the same direct dependencies explicitly:

```bash
python -m pip install torch==2.7.1+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 scipy==1.13.1 \
  scikit-learn==1.6.1 tqdm==4.67.1 \
  --index-url https://pypi.org/simple
```

### Verify the installation

```bash
nvidia-smi
python - <<'PY'
import platform
from importlib.metadata import version
import torch

print('Python:', platform.python_version())
for package in ('torch', 'numpy', 'scipy', 'scikit-learn', 'tqdm'):
    print(package + ':', version(package))
print('PyTorch CUDA runtime:', torch.version.cuda)
print('cuDNN package:', version('nvidia-cudnn-cu11'))
print('CUDA available:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'A working NVIDIA CUDA GPU is required.'
print('GPU:', torch.cuda.get_device_name(0))
PY
```

`CUDA available` should be `True`, and `PyTorch CUDA runtime` should be `11.8` when using the package versions listed above.

## Data and paths

### Download CLIP features

The CLIP feature files are provided separately due to their large size. Download the archive from the following Baidu Netdisk link:

- **File:** `clip.zip`
- **Download link:** https://pan.baidu.com/s/1ksf1o_a0rMizyoXtC-PJrg?pwd=yb6k
- **Extraction code:** `yb6k`

After downloading, extract `clip.zip`. The archive directly contains three dataset directories: `mirflickr`, `coco`, and `nuswide`.

Place these three directories under `data/clip_features/` in the project root. The final directory structure should be:

```text
data/
|-- clip_features/
|   |-- mirflickr/
|   |   |-- train.mat
|   |   |-- query.mat
|   |   `-- retrieval.mat
|   |-- coco/
|   |   |-- train.mat
|   |   |-- query.mat
|   |   `-- retrieval.mat
|   `-- nuswide/
|       |-- train.mat
|       |-- query.mat
|       `-- retrieval.mat
`-- noise_fp_redundant/
```

Make sure that the three dataset directories are placed directly under `data/clip_features/`, without an additional nested `clip_features` directory.

Each feature file is a MATLAB file containing `image` and `text` arrays of shape `N x 512`, and a binary `label` array of shape `N x C`.

The feature directories are `mirflickr`, `coco`, and `nuswide`; the corresponding command-line dataset names are `flickr`, `ms-coco`, and `nuswide21`, respectively.

Training loads candidate labels from the packaged noisy-label files. Query and retrieval splits use clean labels for evaluation. Use the packaged features, splits, and noise files to reproduce the reported settings.

## Generate redundant labels

The packaged noisy-label files can be regenerated deterministically from the clean labels stored in each training split:

```bash
python preprocess/generate_redundant_fp_noise.py \
  --datasets flickr ms-coco nuswide21 \
  --rates 1 1.5 2 2.5 \
  --seed 123
```

Existing noise files are skipped by default. Add `--overwrite` to regenerate them. Noise generation uses seed 123; the training seed is set separately by `--seed` in the training command.

## Train one setting

```bash
python src/train_rasrn.py \
  --gpus 0 \
  --dataset flickr \
  --hash_dim 16 \
  --redundant_rate 1 \
  --seed 1 \
  --epochs 150 \
  --gmm_residual_weight 0.05
```

Add `--save_hash_codes` when binary codes are required for PR-curve analysis. The codes are then written under `outputs/RASRN/hash_codes/`.

## Run the complete benchmark

```bash
python src/run_rasrn.py \
  --gpus 0 \
  --datasets flickr ms-coco nuswide21 \
  --bits 16 32 64 128 \
  --redundant_rates 1 1.5 2 2.5 \
  --seed 1 \
  --epochs 150 \
  --gmm_residual_weight 0.05 \
  --skip_done \
  --continue_on_error
```

Results are written to `outputs/rasrn_outputs/RASRN_redundant_results.csv`.

Training runs for 150 epochs. Both retrieval directions use the same model, selected by the highest mean query-to-gallery mAP at the evaluations performed every 20 epochs. I2T uses query images to retrieve gallery texts; T2I uses query texts to retrieve gallery images. The reported average is `(I2T + T2I) / 2`.

To redirect results and optional hash codes, set `RASRN_OUTPUT_ROOT` before launching either training script. For example, `RASRN_OUTPUT_ROOT=outputs_custom` uses `outputs_custom/rasrn_outputs/` for CSV results and `outputs_custom/RASRN/hash_codes/` for hash codes. The batch runner uses the same directory when checking `--skip_done`.