import torch


# Paper correspondence: Method / Feature Representation Refinement.
# The following functions implement the evidential objective used to refine
# continuous image and text hash representations.
def kl_divergence(alpha, num_classes, device=None):
    """Compute KL(Dir(alpha) || Dir(1)) for each feature-label pair."""
    device = device or alpha.device
    ones = torch.ones([1, num_classes], dtype=torch.float32, device=device)
    sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
    first_term = (
        torch.lgamma(sum_alpha)
        - torch.lgamma(alpha).sum(dim=1, keepdim=True)
        + torch.lgamma(ones).sum(dim=1, keepdim=True)
        - torch.lgamma(ones.sum(dim=1, keepdim=True))
    )
    second_term = (
        (alpha - ones)
        .mul(torch.digamma(alpha) - torch.digamma(sum_alpha))
        .sum(dim=1, keepdim=True)
    )
    return first_term + second_term


def edl_loss(func, y, alpha, epoch_num, num_classes, annealing_step, device=None, reduction='mean'):
    """Combine Dirichlet data fit with an annealed KL regularizer."""
    device = device or alpha.device
    S = torch.sum(alpha, dim=1, keepdim=True)
    data_fit = torch.sum(y * (func(S) - func(alpha)), dim=1, keepdim=True)

    annealing_coef = torch.min(
        torch.tensor(1.0, dtype=torch.float32, device=device),
        torch.tensor(epoch_num / annealing_step, dtype=torch.float32, device=device),
    )
    # Remove target-class evidence before penalizing unsupported evidence.
    kl_alpha = (alpha - 1) * (1 - y) + 1
    kl_term = annealing_coef * kl_divergence(kl_alpha, num_classes, device=device)

    total_loss = data_fit + kl_term
    return total_loss.mean() if reduction == 'mean' else total_loss


def edl_log_loss(output, target, epoch_num, num_classes, annealing_step, device=None, reduction='mean'):
    """Compute log-form evidential loss and reward target-aligned evidence."""
    device = device or output.device
    evidence = output
    alpha = evidence + 1

    loss = edl_loss(
        torch.log, target, alpha, epoch_num, num_classes, annealing_step, device, reduction=reduction
    )

    target_evidence = torch.sum(target * evidence, dim=1).view(-1, 1)
    evidence_alignment = -torch.log(target_evidence + 1e-8)

    final_loss = loss + evidence_alignment
    return final_loss.mean() if reduction == 'mean' else final_loss
