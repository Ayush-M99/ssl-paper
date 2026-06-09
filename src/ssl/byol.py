"""
BYOL (Bootstrap Your Own Latent) — Grill et al., NeurIPS 2020.

Online network: backbone -> projector -> predictor
Target network: backbone' -> projector'  (EMA of online)

Loss: symmetric L = 2 - 2*cos(predictor(online(v1)), sg(target(v2)))
                    + 2 - 2*cos(predictor(online(v2)), sg(target(v1)))

The online backbone is what we save and reuse downstream — it's a drop-in
replacement for the EfficientNet-B0 backbone in the fusion model.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Two-layer MLP with BatchNorm: input -> hidden -> output."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class BYOLNet(nn.Module):
    """
    Online network = backbone + projector + predictor.

    Backbone is a feature extractor (e.g. EfficientNet-B0 with num_classes=0,
    global_pool='avg') returning [B, feature_dim] vectors.
    """

    def __init__(self, backbone: nn.Module, feature_dim: int = 1280,
                 projector_hidden: int = 4096, projector_out: int = 256,
                 predictor_hidden: int = 4096):
        super().__init__()
        self.backbone  = backbone
        self.projector = MLP(feature_dim, projector_hidden, projector_out)
        self.predictor = MLP(projector_out, predictor_hidden, projector_out)

    def forward(self, x):
        h = self.backbone(x)             # [B, feat_dim]
        z = self.projector(h)            # [B, proj_out]
        p = self.predictor(z)            # [B, proj_out]
        return h, z, p


class BYOL(nn.Module):
    """
    Wraps an online net + EMA target net.

    Target weights are an exponential moving average of the online weights:
        target = tau * target + (1 - tau) * online

    tau is scheduled from base_tau -> 1.0 over the course of training.
    """

    def __init__(self, backbone: nn.Module, feature_dim: int = 1280,
                 projector_hidden: int = 4096, projector_out: int = 256,
                 predictor_hidden: int = 4096, base_tau: float = 0.996):
        super().__init__()
        self.online = BYOLNet(
            backbone, feature_dim, projector_hidden, projector_out, predictor_hidden,
        )

        # Target: full deep copy of online MINUS the predictor
        # (target uses backbone + projector only; symmetric to BYOL paper).
        target_backbone  = copy.deepcopy(backbone)
        target_projector = MLP(feature_dim, projector_hidden, projector_out)
        target_projector.load_state_dict(self.online.projector.state_dict())
        self.target_backbone  = target_backbone
        self.target_projector = target_projector

        # Target params do not receive gradients
        for p in self.target_backbone.parameters():
            p.requires_grad = False
        for p in self.target_projector.parameters():
            p.requires_grad = False

        self.base_tau = base_tau
        self._cur_tau = base_tau

    @torch.no_grad()
    def _target_forward(self, x):
        h = self.target_backbone(x)
        z = self.target_projector(h)
        return z

    @torch.no_grad()
    def update_target(self, tau: float | None = None):
        """EMA update: target = tau * target + (1 - tau) * online."""
        if tau is None:
            tau = self._cur_tau
        for op, tp in zip(self.online.backbone.parameters(),
                          self.target_backbone.parameters()):
            tp.data.mul_(tau).add_(op.data, alpha=1.0 - tau)
        for op, tp in zip(self.online.projector.parameters(),
                          self.target_projector.parameters()):
            tp.data.mul_(tau).add_(op.data, alpha=1.0 - tau)

    def set_tau(self, step: int, max_steps: int):
        """Cosine schedule: base_tau -> 1.0 over training."""
        progress = step / max(max_steps, 1)
        self._cur_tau = 1.0 - (1.0 - self.base_tau) * (
            math.cos(math.pi * progress) + 1.0
        ) / 2.0

    def forward(self, view1, view2):
        """
        Returns scalar symmetric BYOL loss.

        loss = 0.5 * (loss(p1, sg(z2_t)) + loss(p2, sg(z1_t)))
        with loss(p, z) = 2 - 2 * cos(p, z)
        """
        # Online forward (both views)
        _, _, p1 = self.online(view1)
        _, _, p2 = self.online(view2)

        # Target forward (no grad, both views)
        z1_t = self._target_forward(view1)
        z2_t = self._target_forward(view2)

        loss = (
            self._regression_loss(p1, z2_t.detach()) +
            self._regression_loss(p2, z1_t.detach())
        )
        return loss.mean() * 0.5  # symmetric -> /2 for averaged loss

    @staticmethod
    def _regression_loss(p, z):
        p = F.normalize(p, dim=-1, p=2)
        z = F.normalize(z, dim=-1, p=2)
        return 2 - 2 * (p * z).sum(dim=-1)
