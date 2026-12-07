import os
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.abspath(
    os.path.expanduser(
        os.environ.get("RASRN_OUTPUT_ROOT", os.path.join(PROJECT_ROOT, "outputs"))
    )
)
OUTPUT_DIR = os.path.join(OUTPUT_DIR, "rasrn_outputs")
FP_NOISE_DIR = os.path.join(PROJECT_ROOT, "data", "noise_fp_redundant")
CLIP_FEATURE_DIR = os.path.join(PROJECT_ROOT, "data", "clip_features")
HISTOGRAM_CALIBRATOR_CKPT = os.path.join(PROJECT_ROOT, "weights", "histogram_calibrator.ckpt")

DATASET_SPECS = {
    "flickr": {
        "feature_dir": "mirflickr",
        "noise_file": "mirflickr25k-lall-redundant_{rate:g}.mat",
        "num_classes": 24,
        "text_dim": 512,
    },
    "ms-coco": {
        "feature_dir": "coco",
        "noise_file": "coco-lall-redundant_{rate:g}.mat",
        "num_classes": 80,
        "text_dim": 512,
    },
    "nuswide21": {
        "feature_dir": "nuswide",
        "noise_file": "nuswide21-lall-redundant_{rate:g}.mat",
        "num_classes": 21,
        "text_dim": 512,
    },
}

parser = argparse.ArgumentParser(description='Train RASRN for robust cross-modal hashing retrieval.')
parser.add_argument('--gpus', type = str, default = '0')
parser.add_argument('--hash_dim', type = int, default = 32)
parser.add_argument('--redundant_rate', type = float, default = 1.0)
parser.add_argument('--dataset', type = str, default = 'flickr')
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--epochs', type=int, default=150)
parser.add_argument('--soft_semantic_gamma', type=float, default=None)
parser.add_argument('--gmm_residual_weight', type=float, default=0.05)
parser.add_argument('--save_hash_codes', action='store_true')
parser.add_argument('--test_only', action='store_true')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus

from utils.tools import calc_map_k, compute_img_result, compute_tag_result
from modules.hash_network import ImgModule, TxtModule
import torch
import torch.utils.data as util_data
import torch.optim as optim
import numpy as np
from sklearn.mixture import GaussianMixture
from modules.evidence_network import EvidenceNet
from losses.evidence_loss import edl_log_loss
import csv
from datetime import datetime
import scipy.io as scio
from utils.redundant_io import save_unified_hash_codes
import torch.nn.functional as F
import random
from torch import nn
from utils.time_profile import TimeProfile

TIME_PROFILE = TimeProfile()

bit_len = args.hash_dim
redundant_rate = args.redundant_rate
dataset = args.dataset
seed = args.seed
n_class = 0
tag_len = 0
torch.multiprocessing.set_sharing_strategy('file_system')


def setup_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_config():
    """Build the hyperparameter configuration used by the training loop."""
    config = {
        "optimizer": {"type": optim.AdamW, "optim_params": {"lr": 5e-5, "weight_decay": 10 ** -5}},
        "txt_optimizer": {"type": optim.AdamW, "optim_params": {"lr": 5e-5, "weight_decay": 10 ** -5}},
        "batch_size": 128,
        "dataset": dataset,
        "epoch": args.epochs,
        "device": torch.device("cuda:0"),
        "bit_len": bit_len,
        "method": "RASRN",
        "redundant_rate": redundant_rate,
        "random_state": seed,
        "n_class": n_class,
        "tag_len":tag_len,
        "tau": 0.3,                  
        "anneal_coff": 300,
        "warm_up_epochs": 40, 
        "evidence_aux_weight": 0.1,
        "regression_start_epoch": 50,
        "regression_update_interval": 10 ** 9,
        "regression_inner_iters": 5,
        "regression_beta": 1.0,
        "regression_gamma": 0.1,
        "regression_lambda": 1.0,
        "classwise_min_positive_scores": 32,
        "classwise_gmm_residual_weight": args.gmm_residual_weight,
        "histogram_calibrator_ckpt": HISTOGRAM_CALIBRATOR_CKPT,
        "calibration_bins": 20,
        "calibration_score_power": 1.0,
        "calibration_weight_scale": 1.2,
        "calibration_weight_bias": -0.1,
        "calibration_min_weight": 0.02,
        "calibration_delete_threshold": 0.08,
        "soft_semantic_weight": 0.35,
        "soft_semantic_gamma": 2.0 if args.soft_semantic_gamma is None else args.soft_semantic_gamma,
        "soft_semantic_gamma_overridden": args.soft_semantic_gamma is not None,
        "soft_semantic_ramp_epochs": 30,
        "save_hash_codes": args.save_hash_codes,
    }
    return config


def experiment_name(config):
    gamma_suffix = ""
    if config.get("soft_semantic_gamma_overridden", False):
        gamma_tag = f"{float(config.get('soft_semantic_gamma', 2.0)):g}".replace(".", "p")
        gamma_suffix = f"_gsem{gamma_tag}"
    gmm_weight_tag = f"{float(config.get('classwise_gmm_residual_weight', 0.05)):g}".replace(".", "p")
    return (
        f"RASRN_{config['dataset']}_"
        f"rr{config['redundant_rate']:g}_"
        f"{config['bit_len']}bit_seed{config['random_state']}"
        f"_lgmm{gmm_weight_tag}"
        f"{gamma_suffix}"
    )


# -----------------------------------------------------------------------------
# Soft-supervised Hash Learning
# Paper correspondence: Method / Soft-supervised Hash Learning.
# -----------------------------------------------------------------------------
def weighted_info_nce_loss(features_q, features_k, weighted_labels, temperature=0.1):
    """Use calibrated labels to weight positive pairs in cross-modal InfoNCE.

    Args:
        features_q: Query-modality continuous hash features, shape [B, K].
        features_k: Retrieval-modality continuous hash features, shape [B, K].
        weighted_labels: Calibrated candidate labels, shape [B, C].

    Each query can have several positive retrieval samples. Their contributions
    are proportional to the overlap between the two calibrated label vectors.
    """
    device = features_q.device
    n = features_q.size(0)
    if n <= 1:
        return features_q.new_tensor(0.0)

    label_mass = weighted_labels.sum(dim=1, keepdim=True).clamp(min=1e-8)
    norm_labels = weighted_labels / label_mass
    # Build calibrated positive-pair weights and exclude self-pairs.
    similarity_matrix = features_q @ features_k.T
    pos_weight = norm_labels @ norm_labels.T
    logits_mask = torch.ones_like(similarity_matrix, device=device)
    logits_mask.fill_diagonal_(0)
    pos_weight = pos_weight * logits_mask

    exp_logits = torch.exp(similarity_matrix / temperature) * logits_mask
    log_prob = similarity_matrix / temperature - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
    valid = (pos_weight.sum(1) > 0).float()
    if valid.sum() < 1:
        return features_q.new_tensor(0.0)
    mean_log_prob_pos = (pos_weight * log_prob).sum(1) / (pos_weight.sum(1) + 1e-8)
    return -((mean_log_prob_pos * valid).sum() / valid.sum())


def soft_supervision_hash_learning(features_q, features_k, soft_labels, temperature=0.1, gamma=2.0):
    """Reconstruct a pairwise semantic distribution from calibrated labels.

    Soft Jaccard similarity converts two calibrated label rows into a continuous
    semantic target. Cross-modal hash similarities are trained to reproduce the
    resulting retrieval distribution.
    """
    device = features_q.device
    n = features_q.size(0)
    if n <= 1:
        return features_q.new_tensor(0.0)

    # Soft Jaccard similarities define the pairwise semantic target distribution.
    labels = soft_labels.float().clamp(min=0.0, max=1.0)
    label_i = labels.unsqueeze(1)
    label_j = labels.unsqueeze(0)
    inter = torch.minimum(label_i, label_j).sum(dim=-1)
    union = torch.maximum(label_i, label_j).sum(dim=-1).clamp(min=1e-8)
    target = inter / union

    logits_mask = torch.ones((n, n), device=device, dtype=features_q.dtype)
    logits_mask.fill_diagonal_(0)
    target = target.pow(float(gamma)) * logits_mask
    valid = target.sum(dim=1) > 1e-8
    if valid.sum() < 1:
        return features_q.new_tensor(0.0)

    target = target / target.sum(dim=1, keepdim=True).clamp(min=1e-8)
    logits = features_q @ features_k.T / temperature
    logits = logits.masked_fill(logits_mask == 0, -1e9)
    log_prob = F.log_softmax(logits, dim=1)
    loss = -(target * log_prob).sum(dim=1)
    return loss[valid].mean()


# -----------------------------------------------------------------------------
# Feature Representation Refinement: sample-label evidence
# Paper correspondence: Method / Feature Representation Refinement.
# -----------------------------------------------------------------------------
def sample_label_evidence_loss(evidence_model, img_features, txt_features, labels, class_features, epoch, config):
    """Train sample-class relations and refine continuous hash features.

    Every image/text hash feature is paired with every class prototype. The
    calibrated candidate-label confidence is converted to a two-channel target
    [positive relation, negative relation]. Gradients pass through the evidence
    network into both modality-specific hash layers.
    """
    class_features = F.normalize(class_features, p=2, dim=1)
    img_uncertainty_targets = labels.float()
    n, c = img_uncertainty_targets.size()

    # Expand features and prototypes into sample-class pairs.
    img_features = F.normalize(img_features, p=2, dim=1)
    txt_features = F.normalize(txt_features, p=2, dim=1)
    img_pairs = img_features.unsqueeze(1).expand(-1, c, -1).reshape(n * c, -1)
    txt_pairs = txt_features.unsqueeze(1).expand(-1, c, -1).reshape(n * c, -1)
    class_pairs = class_features.unsqueeze(0).expand(n, -1, -1).reshape(n * c, -1)
    targets = img_uncertainty_targets.reshape(-1, 1)
    targets = torch.cat([targets, 1 - targets], dim=1)

    # Limit each evidence update to 4096 pairs to bound GPU memory usage.
    sample_size = min(4096, targets.size(0))
    sample_idx = torch.randperm(targets.size(0), device=targets.device)[:sample_size]
    img_evidence = evidence_model(img_pairs[sample_idx], class_pairs[sample_idx], 'img2label')
    txt_evidence = evidence_model(txt_pairs[sample_idx], class_pairs[sample_idx], 'txt2label')
    target_sample = targets[sample_idx]
    loss_img = edl_log_loss(img_evidence, target_sample, epoch, 2, config["anneal_coff"])
    loss_txt = edl_log_loss(txt_evidence, target_sample, epoch, 2, config["anneal_coff"])
    return 0.5 * (loss_img + loss_txt)


# -----------------------------------------------------------------------------
# Competitive Regression Estimation
# Paper correspondence: Method / Competitive Regression Estimation.
# -----------------------------------------------------------------------------
def collect_competitive_regression_inputs(net, txt_net, data_loader, device):
    """Build the full feature matrix used by competitive regression.

    The two hash networks produce one continuous representation per modality.
    Their normalized mean is the fused sample feature. Returned rows are sorted
    by dataset index so they align exactly with the candidate-label matrix.
    """
    net.eval()
    txt_net.eval()
    features = []
    noisy_labels = []
    indices = []

    with torch.no_grad():
        for image, tag, _, label, ind in data_loader:
            image = image.to(device)
            tag = tag.to(device)
            # Fuse current image and text hash representations for regression.
            img_feat = F.normalize(net(image), p=2, dim=1)
            txt_feat = F.normalize(txt_net(tag), p=2, dim=1)
            fused_feat = F.normalize(0.5 * (img_feat + txt_feat), p=2, dim=1)
            features.append(fused_feat.cpu())
            noisy_labels.append(label.float().cpu())
            indices.append(ind.long().cpu())

    # Restore dataset order so features align with candidate-label rows.
    features = torch.cat(features, dim=0)
    noisy_labels = torch.cat(noisy_labels, dim=0)
    indices = torch.cat(indices, dim=0)
    order = torch.argsort(indices)
    return features[order], noisy_labels[order]


def _solve_competitive_ridge(X, target, beta_target, other_score, config):
    """Solve one branch of the positive/negative competitive regression."""
    beta = config["regression_beta"]
    gamma = config["regression_gamma"]
    feat_dim = X.size(1)
    # Solve the coupled ridge-regression normal equation for all classes.
    lhs = (1.0 + beta) * (X.T @ X) + gamma * torch.eye(feat_dim, device=X.device, dtype=X.dtype)
    rhs = X.T @ (target + beta * beta_target - beta * other_score)
    return torch.linalg.solve(lhs, rhs)


def _estimate_classwise_redundancy_posterior(candidate, Y, config):
    """Estimate a continuous redundant-label posterior for every candidate entry.

    Each observed positive retains its GMM membership probability. Histogram
    calibration converts its complement into an auxiliary reliability weight.
    """
    posterior = torch.zeros_like(candidate)
    min_scores = int(config.get("classwise_min_positive_scores", 32))
    fitted_classes = 0
    fallback_classes = 0

    for class_idx in range(Y.size(1)):
        # Estimate a continuous redundancy posterior for each class independently.
        observed_mask = Y[:, class_idx] > 0.5
        class_values = candidate[observed_mask, class_idx].detach().float()
        if class_values.numel() == 0:
            continue

        value_min = class_values.min()
        value_max = class_values.max()
        if (value_max - value_min).abs().item() > 1e-8:
            normalized = (class_values - value_min) / (value_max - value_min + 1e-8)
        else:
            normalized = torch.zeros_like(class_values)

        if normalized.numel() >= min_scores and normalized.std().item() >= 1e-8:
            values_np = normalized.cpu().numpy().reshape(-1, 1)
            gmm = GaussianMixture(
                n_components=2,
                max_iter=100,
                tol=1e-3,
                reg_covar=1e-6,
                random_state=0,
            )
            gmm.fit(values_np)
            redundant_component = int(np.argmax(gmm.means_.reshape(-1)))
            class_posterior = torch.from_numpy(
                gmm.predict_proba(values_np)[:, redundant_component]
            ).to(device=candidate.device, dtype=candidate.dtype)
            fitted_classes += 1
        else:
            class_posterior = normalized.to(candidate.device)
            fallback_classes += 1

        posterior[observed_mask, class_idx] = class_posterior

    observed_values = posterior[Y > 0.5]
    meta = {
        "gmm_posterior_fitted_classes": int(fitted_classes),
        "gmm_posterior_fallback_classes": int(fallback_classes),
        "gmm_posterior_mean": (
            float(observed_values.mean().item()) if observed_values.numel() else 0.0
        ),
    }
    return posterior, meta


# -----------------------------------------------------------------------------
# Histogram Calibration module
# Paper correspondence: Method / Histogram Calibration.
# -----------------------------------------------------------------------------
class HistogramCalibrator(nn.Module):
    """Map class-specific confidence scores to comparable reliability weights."""
    def __init__(self, bins):
        super().__init__()
        self.bins = bins
        self.body = nn.Sequential(
            nn.Linear(bins, bins),
            nn.LeakyReLU(inplace=True),
            nn.Linear(bins, bins),
        )

    def fit(self, hist):
        """Predict monotonic output anchors from a normalized score histogram."""
        hist = torch.logit(hist, eps=1e-6)
        y_delta = self.body(hist)
        # Positive increments and cumulative summation enforce a monotonic mapping.
        return torch.cumsum(torch.softmax(y_delta, dim=-1), dim=-1)

    @staticmethod
    def interpolate(query, x, y):
        """Evaluate the learned monotonic mapping by piecewise interpolation."""
        query_flatten = query.view(-1)
        indices = torch.searchsorted(x, query_flatten) - 1
        indices = torch.clamp(indices, 0, len(x) - 2)
        x0 = x[indices]
        x1 = x[indices + 1]
        y0 = y[indices]
        y1 = y[indices + 1]
        slope = (y1 - y0) / (x1 - x0 + 1e-8)
        return (y0 + slope * (query_flatten - x0)).view(query.shape)

    def forward(self, y_score, y_partial):
        """Calibrate candidate-label confidence independently in every class."""
        batch_size, num_classes = y_score.shape
        device = y_score.device
        bins = torch.linspace(0.0, 1.0, self.bins + 1, device=device)
        x = (bins[1:] + bins[:-1]) / 2
        weight = torch.ones_like(y_score).float()

        for c in range(num_classes):
            # Build and calibrate one score histogram for each category.
            mask = y_partial[:, c] > 0.5
            score = y_score[:, c][mask]
            if score.numel() == 0:
                continue
            hist = torch.histc(score.float(), bins=self.bins, min=0.0, max=1.0)
            hist = hist / score.numel()
            y = self.fit(hist.to(device))
            x_ = torch.cat([torch.tensor([0.0], device=device), x, torch.tensor([1.0], device=device)])
            y_ = torch.cat([torch.tensor([0.0], device=device), y, torch.tensor([1.0], device=device)])
            weight[mask, c] = self.interpolate(score, x_, y_)
        return weight


_HISTOGRAM_CALIBRATOR_CACHE = {}


def get_histogram_calibrator(config, device):
    """Load the fixed histogram calibrator once for each device and bin count."""
    ckpt_path = config.get("histogram_calibrator_ckpt", HISTOGRAM_CALIBRATOR_CKPT)
    bins = int(config.get("calibration_bins", 20))
    key = (ckpt_path, bins, str(device))
    if key in _HISTOGRAM_CALIBRATOR_CACHE:
        return _HISTOGRAM_CALIBRATOR_CACHE[key]

    weighter = HistogramCalibrator(bins=bins).to(device)
    state = torch.load(ckpt_path, map_location=device)
    weighter.load_state_dict(state, strict=True)
    # The pretrained calibrator is fixed during hash-network training.
    weighter.eval()
    for param in weighter.parameters():
        param.requires_grad_(False)
    _HISTOGRAM_CALIBRATOR_CACHE[key] = weighter
    return weighter


def histogram_calibration(Y, candidate, classwise_posterior, config):
    """Produce the calibrated candidate-label matrix used by hash learning.

    Competitive-regression scores and class-wise GMM posteriors are converted
    separately to reliability, calibrated by the same histogram network, and
    fused with a small GMM residual weight. Very low fused weights are set to
    zero; the remaining observed positives retain continuous weights.
    """
    device = Y.device
    soft_labels = Y.clone().float()
    observed_mask = Y > 0.5
    hard_N = torch.zeros_like(Y)
    if observed_mask.sum() == 0:
        return soft_labels, {
            "calibration_hard_delete_pos": 0,
            "calibration_downweight_pos": 0,
            "calibration_mean_weight": 0.0,
            "calibration_min_weight_observed": 0.0,
            "calibration_hard_deleted_pos": 0,
        }, hard_N

    # Convert regression scores and class-wise GMM posteriors into reliability.
    candidate_scores = candidate[observed_mask].detach()
    min_score = candidate_scores.min()
    max_score = candidate_scores.max()
    false_pos_score = torch.zeros_like(candidate)
    if (max_score - min_score).abs().item() > 1e-8:
        false_pos_score[observed_mask] = (candidate[observed_mask] - min_score) / (max_score - min_score + 1e-8)
    score_power = float(config.get("calibration_score_power", 1.0))
    base_confidence = (1.0 - false_pos_score).clamp(0.0, 1.0).pow(score_power)
    gmm_confidence = (1.0 - classwise_posterior).clamp(0.0, 1.0).pow(score_power)
    weighter = get_histogram_calibrator(config, device)
    with torch.no_grad():
        base_weight = weighter(base_confidence, Y)
        gmm_weight = weighter(gmm_confidence, Y)
    # Fuse calibrated regression confidence with a small category-wise GMM residual.
    residual_weight = float(config.get("classwise_gmm_residual_weight", 0.05))
    residual_weight = min(max(residual_weight, 0.0), 1.0)
    weight = (
        (1.0 - residual_weight) * base_weight
        + residual_weight * gmm_weight
    )
    weight = torch.clamp(
        weight * float(config.get("calibration_weight_scale", 1.2)) + float(config.get("calibration_weight_bias", -0.1)),
        min=float(config.get("calibration_min_weight", 0.02)),
        max=1.0,
    )
    soft_labels[observed_mask] = weight[observed_mask]
    # Remove very low-confidence labels and retain the others as continuous weights.
    hard_threshold = float(config.get("calibration_delete_threshold", 0.08))
    hard_mask = observed_mask & (weight <= hard_threshold)
    hard_N[hard_mask] = 1.0
    soft_labels[hard_mask] = 0.0

    downweight_mask = observed_mask & (soft_labels < 0.999) & (soft_labels > 0.0)
    meta = {
        "calibration_hard_delete_pos": int(hard_N.sum().item()),
        "calibration_downweight_pos": int(downweight_mask.sum().item()),
        "calibration_mean_weight": float(weight[observed_mask].mean().item()),
        "calibration_min_weight_observed": float(weight[observed_mask].min().item()),
        "calibration_hard_deleted_pos": int(hard_N.sum().item()),
        "gmm_residual_weight": float(residual_weight),
    }
    return soft_labels.clamp(min=0.0, max=1.0), meta, hard_N


def _update_competitive_noise_matrix(Y, Y_hat, score_pos, score_neg, current_N, config):
    """Calibrate competitive-regression scores into hard and soft corrections."""
    # Update sparse redundancy scores while restricting corrections to candidates.
    grad = 4.0 * current_N - 2.0 * Y + 2.0 * Y_hat + 2.0 * score_pos - 2.0 * score_neg
    candidate = current_N - 0.25 * grad
    candidate = torch.clamp(candidate - config["regression_lambda"] * 0.25, min=0.0)
    candidate = candidate * Y

    candidate_values = candidate[Y > 0.5]
    if candidate_values.numel() == 0:
        empty_meta = {
            "calibration_hard_delete_pos": 0,
            "calibration_downweight_pos": 0,
            "calibration_mean_weight": 0.0,
            "calibration_min_weight_observed": 0.0,
            "calibration_hard_deleted_pos": 0,
        }
        return torch.zeros_like(Y), Y, empty_meta

    # Calibrate continuous regression and class-wise GMM scores into soft labels.
    classwise_posterior, meta = _estimate_classwise_redundancy_posterior(
        candidate, Y, config
    )
    soft_labels, soft_meta, hard_N = histogram_calibration(
        Y, candidate, classwise_posterior, config
    )
    meta.update(soft_meta)
    return hard_N, soft_labels, meta


def competitive_regression_estimation(features, noisy_labels, config, previous_N=None):
    """Estimate redundant labels by alternating positive and negative regressors.

    Args:
        features: Fused continuous hash features [N, K].
        noisy_labels: Observed candidate-label matrix Y [N, C].
        previous_N: Optional redundancy estimate from the preceding update.

    Returns:
        A hard deletion matrix, a calibrated candidate-label matrix, and
        diagnostics describing GMM posteriors and calibrated label weights.
    """
    device = features.device
    # Y and 1-Y supervise the candidate and non-candidate regressors, respectively.
    X = features.float()
    Y = noisy_labels.float()
    Y_hat = 1.0 - Y
    ones = torch.ones_like(Y)
    N = torch.zeros_like(Y) if previous_N is None else previous_N.to(device).float() * Y
    W_hat = torch.zeros(X.size(1), Y.size(1), device=device, dtype=X.dtype)
    meta = {}

    for _ in range(config["regression_inner_iters"]):
        # Alternately solve the two competing regressors and update label scores.
        score_neg = X @ W_hat
        W = _solve_competitive_ridge(X, Y - N, ones, score_neg, config)
        score_pos = X @ W
        W_hat = _solve_competitive_ridge(X, Y_hat + N, ones, score_pos, config)
        score_neg = X @ W_hat
        N, corrected_labels, meta = _update_competitive_noise_matrix(Y, Y_hat, score_pos, score_neg, N, config)

    return N.cpu(), corrected_labels.cpu(), meta


class FalsePositiveNoiseDataList(object):
    """Load fixed CLIP features, clean labels, and training candidate labels.

    Paper correspondence: Experiments / Datasets and Evaluation Metrics.
    Training returns the redundant candidate labels from the selected noise
    file. Query and database splits return their clean labels for evaluation.
    """

    def __init__(self, dataset, data_type, redundant_rate):
        self.data_type = data_type
        self.redundant_rate = redundant_rate

        spec = DATASET_SPECS[dataset]
        feature_dir = os.path.join(CLIP_FEATURE_DIR, spec["feature_dir"])
        split_file = {"train": "train.mat", "test": "query.mat", "database": "retrieval.mat"}[data_type]
        split_data = scio.loadmat(os.path.join(feature_dir, split_file))

        # Load fixed CLIP features and clean labels for the selected split.
        self.imgs = torch.tensor(split_data['image'], dtype=torch.float32)
        self.tags = torch.tensor(split_data['text'], dtype=torch.float32)
        self.labs = torch.tensor(split_data['label']).long()

        if data_type == "train":
            # Training uses the pre-generated redundant candidate-label matrix.
            noise_name = spec["noise_file"].format(rate=redundant_rate)
            noise_data = scio.loadmat(os.path.join(FP_NOISE_DIR, noise_name))
            self.flabs = [row.astype(np.int64) for row in np.array(noise_data['result'])]

    def __getitem__(self, index):
        img = torch.nn.functional.normalize(self.imgs[index], p=2, dim=0).float()
        tag = torch.nn.functional.normalize(self.tags[index], p=2, dim=0).float()
        tlab = self.labs[index].long()
        if self.data_type == "train":
            lab = torch.from_numpy(self.flabs[index]).long()
        else:
            lab = tlab
        return img, tag, tlab, lab, index

    def __len__(self):
        return len(self.imgs)

    def get_labels(self):
        return self.flabs if self.data_type == "train" else self.labs


def get_data(config):
    """Construct shuffled training and deterministic query/database loaders."""
    dsets = {}
    dset_loaders = {}

    for data_type in ["train", "test", "database"]:
        dsets[data_type] = FalsePositiveNoiseDataList(
            config["dataset"], data_type, config["redundant_rate"]
        )
        if data_type == "train":
            # Drop the last incomplete training batch for fixed-size pairwise losses.
            dset_loaders[data_type] = util_data.DataLoader(
                dsets[data_type],
                batch_size=config["batch_size"],
                shuffle=True,
                drop_last=True,
                num_workers=0
            )
        else:
            # Preserve every query/database item and its original order at evaluation.
            dset_loaders[data_type] = util_data.DataLoader(
                dsets[data_type],
                batch_size=config["batch_size"],
                shuffle=False,
                drop_last=False,
                num_workers=0
            )

    return (
        dset_loaders["train"],
        dset_loaders["test"],
        dset_loaders["database"],
        len(dsets["train"]),
        len(dsets["test"]),
        len(dsets["database"])
    )


def log_test_results(log_file_path, config, t2i_mAP, i2t_mAP):
    """Append final bidirectional retrieval results and active parameters to CSV."""
    headers = [
        'average', 'final_t2i_mAP', 'final_i2t_mAP',
        'dataset', 'bit_len', 'redundant_rate', 'method', 'seed',
        'epoch_count', 'calibration_weight_scale',
        'calibration_weight_bias', 'calibration_min_weight', 'calibration_delete_threshold',
        'classwise_gmm_residual_weight',
        'soft_semantic_weight',
        'soft_semantic_gamma', 'soft_semantic_ramp_epochs',
        'timestamp'
    ]
    log_data = {
        'average':f'{(t2i_mAP+i2t_mAP)/2:.4f}',
        'final_t2i_mAP': f'{t2i_mAP:.4f}',
        'final_i2t_mAP': f'{i2t_mAP:.4f}',
        'dataset': config['dataset'],
        'bit_len': config['bit_len'],
        'redundant_rate': config['redundant_rate'],
        'method': config.get('method', 'RASRN'),
        'seed': config['random_state'],
        'epoch_count': config['epoch'],
        'calibration_weight_scale': config.get('calibration_weight_scale', ''),
        'calibration_weight_bias': config.get('calibration_weight_bias', ''),
        'calibration_min_weight': config.get('calibration_min_weight', ''),
        'calibration_delete_threshold': config.get('calibration_delete_threshold', ''),
        'classwise_gmm_residual_weight': config.get('classwise_gmm_residual_weight', ''),
        'soft_semantic_weight': config.get('soft_semantic_weight', ''),
        'soft_semantic_gamma': config.get('soft_semantic_gamma', ''),
        'soft_semantic_ramp_epochs': config.get('soft_semantic_ramp_epochs', ''),
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    file_exists = os.path.isfile(log_file_path)
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
    with open(log_file_path, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=headers)
        if not file_exists:
            writer.writeheader()
        writer.writerow(log_data)


# -----------------------------------------------------------------------------
# Feature Representation Refinement: high-confidence sample selection
# Paper correspondence: Method / Feature Representation Refinement.
# -----------------------------------------------------------------------------
def feature_representation_refinement(net, txt_net, W_momentum, data_loader, config):
    """Select high-confidence samples for evidential feature refinement.

    For sample i, image and text cosine distances to every class prototype are
    averaged over its observed candidate labels. These mean distances are
    standardized before fitting a one-dimensional two-component GMM. Samples
    assigned to the component whose standardized mean has the smallest absolute
    value are used to compute the evidential auxiliary loss.
    """
    net.eval()
    txt_net.eval()
    # Compute one candidate-prototype distance for every training sample.
    training_labels = torch.from_numpy(np.array(data_loader.dataset.get_labels())).float()
    all_distance_scores = torch.zeros(len(data_loader.dataset))
    with torch.no_grad():
        for images, texts, _, noisy_label,ind in data_loader:
            images_cuda = images.to(config['device'])
            texts_cuda = texts.to(config['device'])
            img_features = F.normalize(net(images_cuda), p=2, dim=1)
            txt_features = F.normalize(txt_net(texts_cuda), p=2, dim=1)
            labels = training_labels[ind].to(config['device'])
            positive_mask = labels > 0.5
            safe_positive_count = positive_mask.sum(dim=1).clamp(min=1).float()
            W_norm = F.normalize(W_momentum.data, p=2, dim=1)
            img_distance = 1 - (img_features @ W_norm.T)
            txt_distance = 1 - (txt_features @ W_norm.T)
            # Average image/text distances over the observed candidate classes.
            label_distance = 0.5 * (img_distance + txt_distance)
            batch_distance_scores = (label_distance * positive_mask.float()).sum(dim=1) / safe_positive_count
            no_positive = positive_mask.sum(dim=1) == 0
            if no_positive.any():
                batch_distance_scores[no_positive] = label_distance[no_positive].mean(dim=1)
            all_distance_scores[ind] = batch_distance_scores.cpu()
    # Standardize sample distances and fit the sample-level GMM.
    distance_normalized = (all_distance_scores - all_distance_scores.mean()) / (all_distance_scores.std() + 1e-8)
    suspicion_features = distance_normalized.view(-1, 1).numpy()
    gmm = GaussianMixture(n_components=2, max_iter=100, tol=1e-2, reg_covar=1e-4)
    gmm.fit(suspicion_features)
    # In one dimension, the L2 norm is |mean|; select the mean closest to zero.
    clean_cluster_idx = np.argmin(np.linalg.norm(gmm.means_, axis=1))
    high_confidence = gmm.predict(suspicion_features) == clean_cluster_idx
    
    net.train()
    txt_net.train()
    
    return high_confidence


def cpu_state_dict(module):
    """Copy a model state to CPU so the best epoch does not occupy extra GPU memory."""
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def train(config, bit):
    """Run warm-up, supervision recovery, and soft-supervised hash learning."""
    device = config["device"]
    train_loader,  test_loader, dataset_loader, num_train,  num_test, num_dataset = get_data(config)
    
    # Separate loaders support GMM selection and deterministic prototype updates.
    unshuffle_train_loader = torch.utils.data.DataLoader(
        train_loader.dataset,
        batch_size=config['batch_size']*2,
        shuffle=True,
        drop_last=True
    )
    prototype_loader = torch.utils.data.DataLoader(
        train_loader.dataset,
        batch_size=config['batch_size'] * 2,
        shuffle=False,
        drop_last=True,
    )
    # Initialize modality hash networks, evidence network, and class prototypes.
    net = ImgModule(y_dim=512, bit=bit).to(device)
    txt_net = TxtModule(y_dim=512, bit=bit).to(device)
    evidence_model = EvidenceNet(bit, config["tau"]).to(device)
    W_momentum = torch.randn(config['n_class'], bit).to(device)
    torch.nn.init.orthogonal_(W_momentum.data)
    momentum_alpha = 0.999
    optimizer = config["optimizer"]["type"](
        list(net.parameters()) + list(evidence_model.parameters()),
        **(config["optimizer"]["optim_params"])
    )
    txt_optimizer = config["txt_optimizer"]["type"](txt_net.parameters(), **(config["txt_optimizer"]["optim_params"]))

    # Cache the best model and current calibrated supervision in memory.
    bestt2i, besti2t = 0.0, 0.0
    best_state = None
    correction_matrix_cache = None
    corrected_labels_cache = torch.tensor(np.array(train_loader.dataset.get_labels())).float()
    for epoch in range(config["epoch"]):
        epoch_train_start = TIME_PROFILE.now()
        # Paper: Feature Representation Refinement. Warm-up uses all samples;
        # later epochs select high-confidence samples by prototype distance.
        if epoch < config['warm_up_epochs']:
            high_confidence_samples = np.ones(len(train_loader.dataset), dtype=bool)
        else:
            high_confidence_samples = feature_representation_refinement(
                net, txt_net, W_momentum, unshuffle_train_loader, config
            )
        if epoch == 0:
            print(
                f"[RASRN] dataset={config['dataset']} rr={config['redundant_rate']:g} "
                f"bit={config['bit_len']} seed={config['random_state']} epochs={config['epoch']}"
            )
        if epoch >= config["regression_start_epoch"] and (epoch - config["regression_start_epoch"]) % config["regression_update_interval"] == 0:
            # Paper: Competitive Regression Estimation and Histogram Calibration.
            # Recover and calibrate labels from full-dataset fused features.
            regression_loader = torch.utils.data.DataLoader(
                train_loader.dataset,
                batch_size=config['batch_size'] * 2,
                shuffle=False,
                drop_last=False,
                num_workers=0
            )
            features_cpu, noisy_labels_cpu = collect_competitive_regression_inputs(
                net,
                txt_net,
                regression_loader,
                device
            )
            correction_matrix_cache, corrected_labels_cache, _ = competitive_regression_estimation(
                features_cpu.to(device),
                noisy_labels_cpu.to(device),
                config,
                previous_N=correction_matrix_cache
            )
        with torch.no_grad():
            # Paper: Feature Representation Refinement. Update class prototypes
            # from fully retained calibrated labels.
            prototype_features, prototype_labels = [], []
            for img, _, _, _, ind in prototype_loader:
                prototype_features.append(net(img.to(device)))
                prototype_labels.append(corrected_labels_cache[ind])
            prototype_features = torch.cat(prototype_features)
            prototype_labels = torch.cat(prototype_labels).to(device)
            current_prototypes = W_momentum.data.clone()
            for k in range(config['n_class']):
                class_mask = prototype_labels[:, k] == 1
                if class_mask.sum() > 0:
                    current_prototypes[k] = prototype_features[class_mask].mean(dim=0)
            W_momentum.data = momentum_alpha * W_momentum.data + (1. - momentum_alpha) * current_prototypes

        net.train(); txt_net.train(); evidence_model.train()
        total_loss = 0
        for image, tag, _, label, ind in train_loader:
            optimizer.zero_grad(); txt_optimizer.zero_grad()
            image, tag, label, ind = image.to(device), tag.to(device), label.to(device), ind.to(device)

            if epoch < config['warm_up_epochs']:
                # Paper: Feature Representation Refinement. During warm-up,
                # optimize sample-class evidential supervision on all samples.
                img_features = net(image)
                txt_features = txt_net(tag)
                W_mom_norm = F.normalize(W_momentum.data, p=2, dim=1)
                loss = sample_label_evidence_loss(
                    evidence_model,
                    img_features,
                    txt_features,
                    label,
                    W_mom_norm,
                    epoch,
                    config
                )
            else:
                # GMM selection gates the evidence loss, not the retrieval losses.
                high_confidence_batch = high_confidence_samples[ind.cpu().numpy()]
                high_confidence_mask = torch.from_numpy(high_confidence_batch).to(device)
                img_features_raw = net(image)
                txt_features_raw = txt_net(tag)
                img_features_for_main = img_features_raw.clone() 
                txt_features_for_main = txt_features_raw.clone()

                weighted_label = corrected_labels_cache[ind.cpu()].to(device).float()

                # Paper: Soft-supervised Hash Learning. Compute bidirectional
                # weighted InfoNCE and soft semantic supervision.
                base_loss_i2t = weighted_info_nce_loss(
                    img_features_for_main,
                    txt_features_for_main,
                    weighted_label,
                    temperature=config['tau']
                )
                base_loss_t2i = weighted_info_nce_loss(
                    txt_features_for_main,
                    img_features_for_main,
                    weighted_label,
                    temperature=config['tau']
                )
                soft_alpha = 0.0
                if epoch >= config["regression_start_epoch"]:
                    ramp_epochs = max(1, int(config.get("soft_semantic_ramp_epochs", 30)))
                    progress = min(1.0, float(epoch - config["regression_start_epoch"] + 1) / float(ramp_epochs))
                    soft_alpha = float(config.get("soft_semantic_weight", 0.35)) * progress
                if soft_alpha > 0:
                    soft_loss_i2t = soft_supervision_hash_learning(
                        img_features_for_main,
                        txt_features_for_main,
                        weighted_label,
                        temperature=config['tau'],
                        gamma=config.get("soft_semantic_gamma", 2.0)
                    )
                    soft_loss_t2i = soft_supervision_hash_learning(
                        txt_features_for_main,
                        img_features_for_main,
                        weighted_label,
                        temperature=config['tau'],
                        gamma=config.get("soft_semantic_gamma", 2.0)
                    )
                    loss_i2t = (1.0 - soft_alpha) * base_loss_i2t + soft_alpha * soft_loss_i2t
                    loss_t2i = (1.0 - soft_alpha) * base_loss_t2i + soft_alpha * soft_loss_t2i
                else:
                    loss_i2t = base_loss_i2t
                    loss_t2i = base_loss_t2i
                loss = loss_i2t + loss_t2i
                

                # Paper: Feature Representation Refinement. Apply evidence loss
                # only to the GMM-selected high-confidence samples.
                if high_confidence_mask.sum() > 0:
                    selected_img_features = img_features_raw[high_confidence_mask]
                    selected_txt_features = txt_features_raw[high_confidence_mask]

                    selected_labels = weighted_label[high_confidence_mask]
                    W_mom_norm = F.normalize(W_momentum.data, p=2, dim=1)
                    loss_evi = sample_label_evidence_loss(
                        evidence_model,
                        selected_img_features,
                        selected_txt_features,
                        selected_labels,
                        W_mom_norm,
                        epoch,
                        config
                    )
                    loss += config["evidence_aux_weight"] * loss_evi
            if loss.requires_grad:
                total_loss += loss.item()
                loss.backward()
                optimizer.step()
                txt_optimizer.step()
                
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"[Train] epoch={epoch+1:03d}/{config['epoch']} loss={total_loss/len(train_loader):.4f}")
        TIME_PROFILE.add_train(epoch_train_start)

        if (epoch + 1) % 20 == 0:
            eval_start = TIME_PROFILE.now()
            
            net.eval()
            txt_net.eval()
            evidence_model.eval()

            img_tst_binary, img_tst_label = compute_img_result(test_loader, net, device=device)
            
            img_trn_binary, img_trn_label = compute_img_result(dataset_loader, net, device=device)
            txt_tst_binary, txt_tst_label = compute_tag_result(test_loader, txt_net, device=device)
            txt_trn_binary, txt_trn_label = compute_tag_result(dataset_loader, txt_net, device=device)
            
            t2i_mAP = calc_map_k(img_trn_binary.numpy(), txt_tst_binary.numpy(), img_trn_label.numpy(), txt_tst_label.numpy())
            i2t_mAP = calc_map_k(txt_trn_binary.numpy(), img_tst_binary.numpy(), txt_trn_label.numpy(), img_tst_label.numpy())
            print(f"[Eval] epoch={epoch+1:03d} t2i={t2i_mAP:.4f} i2t={i2t_mAP:.4f} avg={(t2i_mAP+i2t_mAP)/2:.4f}")
            if t2i_mAP + i2t_mAP > bestt2i + besti2t:
                bestt2i = t2i_mAP
                besti2t = i2t_mAP
                best_state = {
                    'net_state_dict': cpu_state_dict(net),
                    'txt_net_state_dict': cpu_state_dict(txt_net),
                    'epoch': epoch,
                }
            TIME_PROFILE.add_validation(eval_start)
    if best_state is None:
        print("[RASRN] no validation checkpoint produced; using last epoch state.")
        best_state = {
            'net_state_dict': cpu_state_dict(net),
            'txt_net_state_dict': cpu_state_dict(txt_net),
            'epoch': config["epoch"] - 1,
        }
    return besti2t, bestt2i, best_state

def test(config, bit, checkpoint=None, model_path=None):
    test_start = TIME_PROFILE.now()
    device = config["device"]
    _, test_loader, dataset_loader, _, _, _ = get_data(config)
    if checkpoint is None and model_path is None:
        model_path = config.get(
            "checkpoint_path",
            os.path.join(
                OUTPUT_DIR,
                "checkpoints",
                f"{experiment_name(config)}_best_model.pth"
            )
        )
    
    net = ImgModule(y_dim=512, bit=bit).to(device)
    txt_net = TxtModule(y_dim=config['tag_len'], bit=bit).to(device)

    if checkpoint is None:
        print(f"[Test] loading model from {model_path}")
        checkpoint = torch.load(model_path)
    
    net.load_state_dict(checkpoint['net_state_dict'])
    txt_net.load_state_dict(checkpoint['txt_net_state_dict'])

    net.eval()
    txt_net.eval()
    img_tst_binary, img_tst_label = compute_img_result(test_loader, net, device=device)
    img_trn_binary, img_trn_label = compute_img_result(dataset_loader, net, device=device)
    txt_tst_binary, txt_tst_label = compute_tag_result(test_loader, txt_net, device=device)
    txt_trn_binary, txt_trn_label = compute_tag_result(dataset_loader, txt_net, device=device)
    t2i_mAP = calc_map_k(img_trn_binary.numpy(), txt_tst_binary.numpy(), img_trn_label.numpy(), txt_tst_label.numpy())
    i2t_mAP = calc_map_k(txt_trn_binary.numpy(),img_tst_binary.numpy(), txt_trn_label.numpy(), img_tst_label.numpy())
    print(f"[Test] t2i={t2i_mAP:.4f} i2t={i2t_mAP:.4f} avg={(t2i_mAP+i2t_mAP)/2:.4f}")

    if config.get("save_hash_codes", False):
        hash_path = save_unified_hash_codes(
            method='RASRN',
            dataset=config['dataset'],
            bit=bit,
            rate=config['redundant_rate'],
            seed=config['random_state'],
            img_tst_binary=img_tst_binary,
            img_tst_label=img_tst_label,
            img_trn_binary=img_trn_binary,
            img_trn_label=img_trn_label,
            txt_tst_binary=txt_tst_binary,
            txt_tst_label=txt_tst_label,
            txt_trn_binary=txt_trn_binary,
            txt_trn_label=txt_trn_label,
        )
        print(f"[Test] hash codes saved to {hash_path}")

    TIME_PROFILE.add_testing(test_start)
    return t2i_mAP.item(), i2t_mAP.item()    

if __name__ == "__main__":
    setup_seed(seed)
    test_log_file = os.path.join(OUTPUT_DIR, "RASRN_redundant_results.csv")
    bit_len = args.hash_dim
    redundant_rate = args.redundant_rate
    dataset = args.dataset
    dataset_spec = DATASET_SPECS[dataset]
    n_class = dataset_spec["num_classes"]
    tag_len = dataset_spec["text_dim"]
    config = get_config()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Stop before training to avoid a stuck process. "
            f"Requested CUDA_VISIBLE_DEVICES={args.gpus}."
        )
    best_checkpoint = None
    if not args.test_only:
        _, _, best_checkpoint = train(config, bit_len)

    final_t2i, final_i2t = test(config, bit_len, checkpoint=best_checkpoint)
    log_test_results(test_log_file, config, final_t2i, final_i2t)
    print(f"[RASRN] result csv saved to {test_log_file}")
    TIME_PROFILE.write({
        "method": "RASRN",
        "dataset": config["dataset"],
        "redundant_rate": float(config["redundant_rate"]),
        "bit": int(bit_len),
        "seed": int(config["random_state"]),
        "epochs": int(config["epoch"]),
    })
