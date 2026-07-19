"""
stylegan_emotion.generate
=========================
StyleGAN2 generator wrapper.

Takes W+ latent codes (modified by composer.py) and decodes them
back into high-resolution photorealistic images.

Pipeline position
-----------------
    align.py  →  encode.py  →  composer.py  →  [generate.py]
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import torch
import torch.nn as nn

from stylegan_emotion.utils import get_logger

log = get_logger(__name__)

def load_generator(
    checkpoint_path: Union[str, Path],
    device: torch.device,
) -> nn.Module:
    """
    Load the frozen StyleGAN2 generator.

    We use the PyTorch implementation of StyleGAN2 (rosinality port)
    which is conveniently included inside the pixel2style2pixel repo.

    Parameters
    ----------
    checkpoint_path : path to pretrained/stylegan2-ffhq-config-f.pt
    device          : torch device

    Returns
    -------
    nn.Module  — StyleGAN2 Generator in eval mode
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"StyleGAN2 checkpoint not found: {checkpoint_path}\n"
            "Ensure stylegan2-ffhq-config-f.pt is in the pretrained/ folder."
        )

    # Ensure the pSp repository is on the path so we can import its StyleGAN2 port
    from stylegan_emotion.encode import _add_psp_to_path
    _add_psp_to_path()

    try:
        from models.stylegan2.model import Generator
    except ImportError as exc:
        raise ImportError("Could not import StyleGAN2 Generator. Ensure pSp is cloned.") from exc

    log.info("Loading StyleGAN2 Generator from %s …", checkpoint_path.name)
    ckpt = torch.load(str(checkpoint_path), map_location="cpu")

    # Initialize standard FFHQ Generator architecture (1024px, 512-dim, 8 MLP layers)
    generator = Generator(1024, 512, 8)

    # Weights might be saved under 'g_ema' (exponential moving average) or 'state_dict'
    if "g_ema" in ckpt:
        generator.load_state_dict(ckpt["g_ema"], strict=False)
    elif "state_dict" in ckpt:
        generator.load_state_dict(ckpt["state_dict"], strict=False)
    else:
        generator.load_state_dict(ckpt, strict=False)

    generator.eval()
    generator.to(device)
    
    # Freeze the weights (we are editing latents, not training the generator)
    for param in generator.parameters():
        param.requires_grad = False

    log.info("StyleGAN2 Generator ready — device=%s", device)
    return generator


@torch.no_grad()
def decode(
    codes: torch.Tensor,
    generator: nn.Module,
    device: torch.device,
) -> torch.Tensor:
    """
    Decode W+ latent codes back into an image tensor.

    Parameters
    ----------
    codes     : (N, 18, 512) W+ codes from encode.py or composer.py
    generator : frozen StyleGAN2 model from load_generator()
    device    : torch device

    Returns
    -------
    torch.Tensor  shape (N, 3, 1024, 1024)  values in [-1, 1]
    """
    codes = codes.to(device)

    # StyleGAN expects a list of codes and needs to know we are already in W-space
    # We turn off randomize_noise to ensure the background/hair doesn't flicker between edits
    images, _ = generator(
        [codes], 
        input_is_latent=True, 
        randomize_noise=False, 
        return_latents=False
    )

    # Output is technically (N, 3, 1024, 1024). 
    log.info("Decoded W+ codes → Image tensor shape=%s", tuple(images.shape))
    return images