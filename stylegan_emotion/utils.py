"""
stylegan_emotion.utils
======================
Shared helpers used by every other module in the package.

Responsibilities
----------------
- Device detection (CUDA / MPS / CPU)
- Logger setup (one consistent format across all scripts)
- Boundary loading  (.npy  and  .pt  →  torch.Tensor  shape [1, 512])
- W+ code  save / load  (.npy  ↔  torch.Tensor  shape [1, 18, 512])
- Image  load / save  (PIL ↔ normalised tensor [-1, 1])
- Human-readable file-size helper
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image

# ── logger ────────────────────────────────────────────────────────────────────

_FMT  = "[%(asctime)s] %(levelname)-8s  %(name)s — %(message)s"
_DATE = "%H:%M:%S"


def get_logger(name: str = "stylegan_emotion", level: int = logging.INFO) -> logging.Logger:
    """
    Return a named logger with a consistent format.

    One handler is attached per logger so repeated calls are safe
    (calling get_logger twice with the same name does not duplicate output).

    Parameters
    ----------
    name  : logger name, typically  __name__  of the calling module
    level : logging level (default INFO)

    Example
    -------
        log = get_logger(__name__)
        log.info("Boundary loaded — shape %s", boundary.shape)
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger                           # already configured

    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(_FMT, datefmt=_DATE))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


log = get_logger(__name__)


# ── device ────────────────────────────────────────────────────────────────────

def get_device(prefer_gpu: bool = True) -> torch.device:
    """
    Return the best available torch.device.

    Priority: CUDA  →  MPS (Apple Silicon)  →  CPU

    Parameters
    ----------
    prefer_gpu : if False, forces CPU regardless of availability

    Example
    -------
        device = get_device()
        log.info("Running on %s", device)
    """
    if not prefer_gpu:
        log.info("Device forced to CPU")
        return torch.device("cpu")

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        log.info("Device: CUDA — %s", name)
        return dev

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        log.info("Device: MPS (Apple Silicon)")
        return torch.device("mps")

    log.info("Device: CPU (no GPU found)")
    return torch.device("cpu")


# ── boundary loading ──────────────────────────────────────────────────────────

def load_boundary(
    path: Union[str, Path],
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Load an InterfaceGAN boundary vector from  .npy  or  .pt  file.

    Always returns shape  (1, 1, 512)  — ready to broadcast across
    the 18 W+ layers inside composer.apply_emotion().

    The vector is L2-normalised on load so callers never have to worry
    about boundary magnitude.

    Parameters
    ----------
    path   : path to  smile_boundary.npy  /  frown_boundary.npy  / etc.
    device : target torch device (default: CPU, move later if needed)

    Returns
    -------
    torch.Tensor  shape (1, 1, 512)  float32  on `device`

    Raises
    ------
    FileNotFoundError : if the file does not exist
    ValueError        : if the loaded array cannot be reshaped to (*, 512)

    Example
    -------
        boundary = load_boundary("data/smile_boundary.npy", device)
        # boundary.shape == (1, 1, 512)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Boundary file not found: {path}\n"
            "Download from ShenYujun/InterFaceGAN or train with "
            "scripts/find_directions.py"
        )

    suffix = path.suffix.lower()

    if suffix == ".npy":
        arr = np.load(str(path))                        # (1, 512) or (512,)
        tensor = torch.from_numpy(arr).float()
    elif suffix == ".pt":
        tensor = torch.load(str(path), map_location="cpu")
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Expected a Tensor in {path}, got {type(tensor)}")
    else:
        raise ValueError(f"Unsupported boundary format: {suffix}  (use .npy or .pt)")

    # flatten to 1-D first, verify length
    tensor = tensor.reshape(-1)
    if tensor.shape[0] != 512:
        raise ValueError(
            f"Boundary vector must have 512 dimensions, got {tensor.shape[0]}"
        )

    # L2 normalise  (unit vector in W+ space)
    tensor = tensor / (tensor.norm() + 1e-8)

    # reshape to (1, 1, 512)  for broadcasting over [batch, 18, 512]
    tensor = tensor.view(1, 1, 512)

    if device is not None:
        tensor = tensor.to(device)

    log.info("Boundary loaded: %s  shape=%s", path.name, tuple(tensor.shape))
    return tensor


# ── W+ code  save / load ──────────────────────────────────────────────────────

def save_codes(codes: torch.Tensor, path: Union[str, Path]) -> None:
    """
    Save W+ latent codes to a .npy file.

    Parameters
    ----------
    codes : torch.Tensor  shape (1, 18, 512)
    path  : output file path  (will create parent dirs if needed)

    Example
    -------
        save_codes(w, "outputs/face_codes.npy")
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = codes.detach().cpu().numpy()
    np.save(str(path), arr)
    log.info("W+ codes saved → %s  %s", path, _fmt_size(path.stat().st_size))


def load_codes(
    path: Union[str, Path],
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Load W+ latent codes from a .npy file.

    Returns
    -------
    torch.Tensor  shape (1, 18, 512)  float32

    Raises
    ------
    FileNotFoundError : path does not exist
    ValueError        : wrong shape
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Codes file not found: {path}")

    arr  = np.load(str(path))
    codes = torch.from_numpy(arr).float()

    if codes.ndim == 2:                         # (18, 512) → add batch dim
        codes = codes.unsqueeze(0)

    if codes.shape[1:] != (18, 512):
        raise ValueError(
            f"Expected W+ codes shape (*, 18, 512), got {tuple(codes.shape)}"
        )

    if device is not None:
        codes = codes.to(device)

    log.info("W+ codes loaded: %s  shape=%s", path.name, tuple(codes.shape))
    return codes


# ── image  load / save ────────────────────────────────────────────────────────

def load_image(
    path: Union[str, Path],
    size: int = 256,
) -> torch.Tensor:
    """
    Load an image file and convert to a normalised tensor.

    Steps:
      1. Open with PIL (RGB)
      2. Resize to  (size, size)  with LANCZOS resampling
      3. Convert to float tensor in  [-1, 1]

    Parameters
    ----------
    path : path to .jpg / .png / .webp (any PIL-readable format)
    size : resize target (default 256 — matches PSP training resolution)

    Returns
    -------
    torch.Tensor  shape (1, 3, size, size)  float32  values in [-1, 1]
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    img = Image.open(str(path)).convert("RGB")
    img = img.resize((size, size), Image.LANCZOS)

    arr = np.array(img, dtype=np.float32) / 127.5 - 1.0   # [0,255] → [-1,1]
    tensor = torch.from_numpy(arr).permute(2, 0, 1)        # HWC → CHW
    tensor = tensor.unsqueeze(0)                            # → (1, 3, H, W)

    log.info("Image loaded: %s  size=%dx%d", path.name, size, size)
    return tensor


def save_image(
    tensor: torch.Tensor,
    path: Union[str, Path],
    quality: int = 95,
) -> None:
    """
    Save a normalised tensor  [-1, 1]  as an image file.

    Parameters
    ----------
    tensor  : shape (1, 3, H, W) or (3, H, W)  values in [-1, 1]
    path    : output path — extension determines format (.png / .jpg)
    quality : JPEG quality (ignored for PNG)

    Example
    -------
        save_image(output_tensor, "outputs/smile_result.png")
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)                          # (1,3,H,W) → (3,H,W)

    arr = tensor.detach().cpu().numpy()
    arr = np.transpose(arr, (1, 2, 0))                      # CHW → HWC
    arr = np.clip((arr + 1.0) * 127.5, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr)
    save_kwargs = {"quality": quality} if path.suffix.lower() in (".jpg", ".jpeg") else {}
    img.save(str(path), **save_kwargs)

    log.info("Image saved → %s  (%s)", path, _fmt_size(path.stat().st_size))


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Convert a normalised tensor  [-1, 1]  to a PIL Image (no file I/O).

    Parameters
    ----------
    tensor : shape (1, 3, H, W) or (3, H, W)

    Returns
    -------
    PIL.Image.Image  mode='RGB'
    """
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)

    arr = tensor.detach().cpu().numpy()
    arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip((arr + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# ── misc helpers ──────────────────────────────────────────────────────────────

def _fmt_size(n_bytes: int) -> str:
    """Return a human-readable file size string (e.g. '3.2 MB')."""
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create directory (and parents) if it does not exist. Return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p