"""
stylegan_emotion.encode
=======================
PSP (pixel2style2pixel) encoder wrapper.

Converts an aligned face image into W+ latent codes  (1, 18, 512)
that can be edited by composer.py and decoded by generate.py.

The encoder is loaded once and cached — never reload it inside a loop.

Pipeline position
-----------------
    align.py  →  [encode.py]  →  composer.py  →  generate.py

Key design decisions
--------------------
- The PSP model file (psp_ffhq_encode.pt) stores the full checkpoint
  including the encoder weights, the decoder (StyleGAN G), and training
  config.  We load only the encoder weights here; generate.py loads
  the frozen G separately from stylegan2-ffhq-config-f.pt so the two
  concerns stay decoupled.

- W+ codes are returned as  torch.Tensor  (1, 18, 512)  on `device`.
  Callers never need to know about the internal PSP architecture.

- Batch encoding is supported for find_directions.py which needs to
  encode thousands of AffectNet images efficiently.

Dependencies
------------
    torch, torchvision
    The encoders/ and stylegan2/ subfolders from the original
    pixel2style2pixel repo must be on sys.path (or installed).
    The pretrained/psp_ffhq_encode.pt checkpoint must exist.

Usage
-----
    from stylegan_emotion.encode import load_encoder, get_codes

    encoder = load_encoder("pretrained/psp_ffhq_encode.pt", device)

    # single image (PIL.Image already aligned)
    w = get_codes(pil_image, encoder, device)          # (1, 18, 512)

    # batch  (list of PIL.Images)
    ws = get_codes_batch(pil_images, encoder, device)  # (N, 18, 512)

    # cache to disk
    from stylegan_emotion.utils import save_codes, load_codes
    save_codes(w, "outputs/face.npy")
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from stylegan_emotion.utils import get_logger, tensor_to_pil

log = get_logger(__name__)

# ── image pre-processing ──────────────────────────────────────────────────────
# PSP was trained with this exact normalisation — do not change.

_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),                              # [0,1]
    transforms.Normalize([0.5, 0.5, 0.5],              # → [-1,1]
                         [0.5, 0.5, 0.5]),
])


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """Convert a PIL Image to a normalised tensor  (1, 3, 256, 256)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    return _TRANSFORM(img).unsqueeze(0)                 # add batch dim


# ── encoder loading ───────────────────────────────────────────────────────────

def load_encoder(
    checkpoint_path: Union[str, Path],
    device: torch.device,
) -> nn.Module:
    """
    Load the PSP encoder from a checkpoint file.

    The checkpoint is expected to be the standard psp_ffhq_encode.pt
    from the pixel2style2pixel repo.  It contains:
        'state_dict'  — full model weights (encoder + decoder)
        'opts'        — training options namespace

    We load the encoder half only and set it to eval mode.

    Parameters
    ----------
    checkpoint_path : path to  pretrained/psp_ffhq_encode.pt
    device          : torch device to load weights onto

    Returns
    -------
    nn.Module  — PSP encoder in eval mode, on `device`

    Raises
    ------
    FileNotFoundError : checkpoint does not exist
    ImportError       : encoders/ or stylegan2/ not on sys.path
    RuntimeError      : state_dict key mismatch
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"PSP checkpoint not found: {checkpoint_path}\n"
            "Download psp_ffhq_encode.pt and place it in pretrained/"
        )

    # The PSP repo must be importable.  Add common locations to sys.path
    # so users don't have to set PYTHONPATH manually.
    _add_psp_to_path()

    try:
        from models.psp import pSp                      # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Cannot import pSp model.  Make sure the pixel2style2pixel repo "
            "folders (encoders/, models/, stylegan2/) are present and on "
            "sys.path, or install the package.\n"
            f"Original error: {exc}"
        ) from exc

    log.info("Loading PSP encoder from %s …", checkpoint_path.name)
    ckpt = torch.load(str(checkpoint_path), map_location="cpu")

    # Reconstruct opts namespace from saved dict so pSp.__init__ is happy
    from argparse import Namespace                       # noqa: PLC0415
    opts = ckpt.get("opts", {})
    if isinstance(opts, dict):
        opts = Namespace(**opts)

    # Patch paths that may differ on the current machine
    opts.checkpoint_path    = str(checkpoint_path)
    opts.stylegan_size      = getattr(opts, "stylegan_size", 1024)
    opts.encoder_type       = getattr(opts, "encoder_type", "GradualStyleEncoder")
    opts.output_size        = getattr(opts, "output_size", 1024)
    opts.learn_in_w         = getattr(opts, "learn_in_w", False)

    # Build model and load weights
    model = pSp(opts)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    model.to(device)

    # We only need the encoder half — detach decoder to save VRAM
    encoder = model.encoder
    encoder.eval()

    # Keep the latent_avg on the model so get_codes can use it
    # (PSP adds latent_avg to the encoder output to get proper W+ codes)
    encoder._latent_avg = model.latent_avg.to(device)
    encoder._n_styles   = int(np.log2(opts.stylegan_size)) * 2  # 18 for 1024px

    log.info(
        "PSP encoder ready — n_styles=%d  device=%s",
        encoder._n_styles, device,
    )
    return encoder


def _add_psp_to_path() -> None:
    """
    Add the pixel2style2pixel source folders to sys.path if not already there.

    Looks in common locations relative to this file and the CWD.
    """
    candidates = [
        Path(__file__).resolve().parent.parent,         # repo root
        Path.cwd(),
        Path.cwd() / "pixel2style2pixel",
    ]
    for root in candidates:
        if (root / "models" / "psp.py").exists():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
                log.info("Added to sys.path: %s", root)
            return
    # Not found — let the import fail with a clear message
    log.warning(
        "pixel2style2pixel source not found on sys.path. "
        "If you hit an ImportError, add the repo root to sys.path."
    )


# ── encoding ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def get_codes(
    image: Union[Image.Image, torch.Tensor],
    encoder: nn.Module,
    device: torch.device,
) -> torch.Tensor:
    """
    Encode a single aligned face image into W+ latent codes.

    Parameters
    ----------
    image   : aligned face as PIL.Image  OR  pre-normalised tensor (1,3,H,W)
    encoder : PSP encoder returned by load_encoder()
    device  : torch device

    Returns
    -------
    torch.Tensor  shape (1, 18, 512)  float32  on `device`

    Example
    -------
        w = get_codes(aligned_pil, encoder, device)
        print(w.shape)   # torch.Size([1, 18, 512])
    """
    # --- prepare input tensor ------------------------------------------------
    if isinstance(image, Image.Image):
        x = _pil_to_tensor(image).to(device)
    else:
        x = image.to(device)
        if x.ndim == 3:
            x = x.unsqueeze(0)

    # --- forward pass through encoder ----------------------------------------
    codes = encoder(x)                                  # (1, 18, 512) or (1, 512)

    # PSP encoders return either:
    #   GradualStyleEncoder  →  (1, 18, 512)  already in W+
    #   Map2Style            →  (1, 512)      single W vector
    if codes.ndim == 2:
        # Broadcast single W to all 18 layers
        codes = codes.unsqueeze(1).repeat(1, encoder._n_styles, 1)

    # Add latent_avg to shift from encoder output space to W+ space
    latent_avg = encoder._latent_avg
    if latent_avg.ndim == 1:
        latent_avg = latent_avg.unsqueeze(0).unsqueeze(0)   # (1,1,512)
    codes = codes + latent_avg

    log.info("Encoded image → W+ codes  shape=%s", tuple(codes.shape))
    return codes                                        # (1, 18, 512)


@torch.no_grad()
def get_codes_batch(
    images: List[Union[Image.Image, torch.Tensor]],
    encoder: nn.Module,
    device: torch.device,
    batch_size: int = 8,
) -> torch.Tensor:
    """
    Encode a list of aligned face images into W+ latent codes.

    Processes images in mini-batches to avoid OOM on large datasets.
    Used by scripts/find_directions.py for encoding AffectNet images.

    Parameters
    ----------
    images     : list of PIL.Images or pre-normalised tensors
    encoder    : PSP encoder returned by load_encoder()
    device     : torch device
    batch_size : number of images per forward pass (reduce if OOM)

    Returns
    -------
    torch.Tensor  shape (N, 18, 512)  float32  on CPU
    (returned on CPU to avoid filling VRAM with thousands of codes)

    Example
    -------
        ws = get_codes_batch(pil_list, encoder, device, batch_size=16)
        print(ws.shape)  # torch.Size([2000, 18, 512])
    """
    all_codes = []
    n = len(images)
    log.info("Batch encoding %d images (batch_size=%d) …", n, batch_size)

    for start in range(0, n, batch_size):
        batch_imgs = images[start : start + batch_size]

        # Stack into a single tensor
        tensors = []
        for img in batch_imgs:
            if isinstance(img, Image.Image):
                tensors.append(_pil_to_tensor(img))
            else:
                t = img
                if t.ndim == 3:
                    t = t.unsqueeze(0)
                tensors.append(t)

        x = torch.cat(tensors, dim=0).to(device)       # (B, 3, 256, 256)

        codes = encoder(x)                              # (B, 18, 512)
        if codes.ndim == 2:
            codes = codes.unsqueeze(1).repeat(1, encoder._n_styles, 1)

        latent_avg = encoder._latent_avg
        if latent_avg.ndim == 1:
            latent_avg = latent_avg.unsqueeze(0).unsqueeze(0)
        codes = codes + latent_avg

        all_codes.append(codes.cpu())                   # move to CPU immediately

        done = min(start + batch_size, n)
        log.info("  encoded %d / %d", done, n)

    result = torch.cat(all_codes, dim=0)                # (N, 18, 512)
    log.info("Batch encoding complete — shape=%s", tuple(result.shape))
    return result


# ── reconstruction sanity check ──────────────────────────────────────────────

def reconstruct_from_codes(
    codes: torch.Tensor,
    generator: nn.Module,
    device: torch.device,
) -> Image.Image:
    """
    Decode W+ codes back to an image — used only for sanity-checking
    that encode → decode round-trips cleanly before any emotion edit.

    Parameters
    ----------
    codes     : (1, 18, 512) W+ codes
    generator : frozen StyleGAN2 G (from generate.load_generator)
    device    : torch device

    Returns
    -------
    PIL.Image.Image  reconstructed face
    """
    from stylegan_emotion.generate import decode         # avoid circular import
    img_tensor = decode(codes, generator, device)
    return tensor_to_pil(img_tensor)