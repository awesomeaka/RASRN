import torch
import torch.nn as nn
import torch.nn.functional as F


# Paper correspondence: Method / Feature Representation Refinement.
# This network estimates positive and negative sample-class evidence.
class EvidenceNet(nn.Module):
    """Estimate positive and negative evidence for a feature-prototype pair."""

    def __init__(self, bit_dim, tau_coff):
        super().__init__()
        self.tau = tau_coff
        self.mlp = nn.Sequential(
            nn.Linear(2 * bit_dim, 4 * bit_dim),
            nn.ReLU(inplace=True),
            nn.Linear(4 * bit_dim, 2),
        )

    def forward(self, sample_hash, label_hash, task_name=None):
        """Return non-negative evidence with shape ``[num_pairs, 2]``."""
        # Concatenation lets the MLP model compatibility in the shared hash space.
        pair_feat = torch.cat([sample_hash, label_hash], dim=-1)
        return F.softplus(self.mlp(pair_feat))
