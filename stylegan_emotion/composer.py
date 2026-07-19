"""
stylegan_emotion.composer
=========================
Handles mathematical manipulation in the W+ latent space.
"""

from __future__ import annotations
import torch
from stylegan_emotion.utils import get_logger

log = get_logger(__name__)

class LatentComposer:
    def __init__(self, device: torch.device):
        self.device = device
        log.info("LatentComposer initialized")

    def apply_emotion(self, w_latent: torch.Tensor, boundary: torch.Tensor, strength: float) -> torch.Tensor:
        """
        Applies a boundary vector to the latent code using a layer mask.
        
        StyleGAN2 1024x1024 has 18 resolution layers (0 to 17).
        - Layers 0-3: Coarse (pose, jawline, face shape, glasses)
        - Layers 4-7: Medium (facial muscles, expressions, smile, eyes)
        - Layers 8-17: Fine (lighting, skin tone, hair color, micro-textures)
        """
        # Ensure everything is on the correct device
        w_edit = w_latent.clone().to(self.device)
        boundary = boundary.to(self.device)

        log.info("Applying emotion vector (strength: %.2f) to layers 4-7", strength)

        # THE MAGIC: We only inject the math into layers 4 through 7.
        # This completely protects the structural layers (0-3) so the 
        # person's underlying identity and bone structure remain 100% frozen.
        
        # boundary is shape (1, 1, 512). We extract the 512 vector and apply it.
        w_edit[:, 4:8, :] += boundary[:, 0, :] * strength

        return w_edit