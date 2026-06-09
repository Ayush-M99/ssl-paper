"""
Crisis-CLIP — CLIP-style joint embedding for crisis image-text pairs.

Two projection heads project image features (1280-d EfficientNet-B0) and
text features (768-d DistilBERT [CLS]) into a shared 256-d L2-normalized
embedding space. Trained with symmetric InfoNCE loss with a learnable
temperature parameter.

If the per-batch negative count is too small (CrisisMMD has ~16-18K pairs),
an optional MoCo-style memory queue can be enabled to add more negatives.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """MLP projection: in_dim -> hidden -> out_dim, then L2-normalize."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        z = self.net(x)
        return F.normalize(z, dim=-1, p=2)


class CrisisCLIP(nn.Module):
    """
    Holds image tower (EfficientNet-B0), text tower (DistilBERT), and
    two projection heads. Computes contrastive loss in forward().

    Image tower: backbone returning [B, image_feature_dim].
    Text tower:  HuggingFace DistilBertModel returning .last_hidden_state.
    """

    def __init__(self, image_backbone: nn.Module, text_backbone: nn.Module,
                 image_feature_dim: int = 1280, text_feature_dim: int = 768,
                 proj_hidden: int = 512, proj_out: int = 256,
                 init_log_tau: float = math.log(1.0 / 0.07)):
        super().__init__()
        self.image_backbone = image_backbone
        self.text_backbone  = text_backbone

        self.image_proj = ProjectionHead(image_feature_dim, proj_hidden, proj_out)
        self.text_proj  = ProjectionHead(text_feature_dim,  proj_hidden, proj_out)

        # Learnable temperature: clamp log_tau so 1/exp(log_tau) stays positive
        self.log_tau = nn.Parameter(torch.tensor(init_log_tau, dtype=torch.float32))

    # ------------------------------------------------------------------
    def encode_image(self, pixel_values):
        h = self.image_backbone(pixel_values)            # [B, 1280]
        return self.image_proj(h)                        # [B, 256]

    def encode_text(self, input_ids, attention_mask):
        out = self.text_backbone(
            input_ids=input_ids, attention_mask=attention_mask,
        )
        h_cls = out.last_hidden_state[:, 0, :]           # [B, 768]
        return self.text_proj(h_cls)                     # [B, 256]

    # ------------------------------------------------------------------
    def forward(self, pixel_values, input_ids, attention_mask,
                memory_image=None, memory_text=None):
        """
        Returns dict with:
            loss         : symmetric InfoNCE
            image_emb    : [B, 256]
            text_emb     : [B, 256]
            tau          : current temperature scalar
        """
        z_img = self.encode_image(pixel_values)
        z_txt = self.encode_text(input_ids, attention_mask)

        # Build extended batches if memory queues are provided
        z_img_all = z_img
        z_txt_all = z_txt
        if memory_image is not None and memory_image.numel() > 0:
            z_img_all = torch.cat([z_img, memory_image.detach()], dim=0)
        if memory_text is not None and memory_text.numel() > 0:
            z_txt_all = torch.cat([z_txt, memory_text.detach()], dim=0)

        # Clamp log_tau to avoid runaway temperature
        log_tau = torch.clamp(self.log_tau, max=math.log(100.0))
        tau = log_tau.exp()

        # Logits: [B, B+|queue|]
        logits_i2t = tau * (z_img @ z_txt_all.t())
        logits_t2i = tau * (z_txt @ z_img_all.t())

        # Targets: positives sit at index i (in-batch positives)
        B = z_img.shape[0]
        targets = torch.arange(B, device=z_img.device)

        loss_i2t = F.cross_entropy(logits_i2t, targets)
        loss_t2i = F.cross_entropy(logits_t2i, targets)
        loss = 0.5 * (loss_i2t + loss_t2i)

        return {
            'loss':     loss,
            'image_emb': z_img,
            'text_emb':  z_txt,
            'tau':      tau.detach(),
            'loss_i2t': loss_i2t.detach(),
            'loss_t2i': loss_t2i.detach(),
        }


class MemoryQueue:
    """Simple FIFO memory queue for image / text embeddings (MoCo-style)."""

    def __init__(self, dim: int, size: int, device):
        self.size = size
        self.dim  = dim
        self.queue = torch.zeros(0, dim, device=device)

    def __len__(self):
        return self.queue.shape[0]

    def push(self, embeddings: torch.Tensor):
        embeddings = embeddings.detach()
        self.queue = torch.cat([self.queue, embeddings], dim=0)
        if self.queue.shape[0] > self.size:
            self.queue = self.queue[-self.size:]

    def get(self) -> torch.Tensor:
        return self.queue
