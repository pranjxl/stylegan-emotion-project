"""
stylegan_emotion.align
======================
FFHQ-style face alignment preprocessing.

Replicates the exact crop-and-align used when the FFHQ dataset was built,
so every face fed into the PSP encoder sits in the same canonical position
as the encoder's training data.

Two modes
---------
align(image_path)           — full pipeline: detect landmarks → align → crop
align(image_path, no_align) — bypass: just resize, no geometric transform
                              use this when the input is already a clean
                              256×256 / 1024×1024 crop (e.g. output from
                              a previous run, or a dataset image)

Why alignment matters
---------------------
The PSP encoder was trained on FFHQ-aligned faces.  A slightly off-centre
or rotated input shifts the W+ codes away from the face manifold, making
downstream edits noisy or identity-breaking.

Dependencies
------------
    dlib          — 68-point landmark detector
    scipy         — affine transform (ndimage)
    Pillow        — image I/O
    numpy

The dlib shape predictor model is downloaded automatically on first use
if not found in the cache directory.

Usage
-----
    from stylegan_emotion.align import align_face

    pil_img = align_face("input_images/photo.jpg")            # auto-align
    pil_img = align_face("input_images/clean_crop.png",
                          no_align=True)                       # bypass
"""

from __future__ import annotations

import bz2
import os
import urllib.request
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from PIL import Image

from stylegan_emotion.utils import get_logger

log = get_logger(__name__)

# ── dlib landmark model ───────────────────────────────────────────────────────

_PREDICTOR_URL = (
    "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
)
_CACHE_DIR  = Path.home() / ".cache" / "stylegan_emotion"
_PREDICTOR_PATH = _CACHE_DIR / "shape_predictor_68_face_landmarks.dat"


def _ensure_predictor() -> Path:
    """
    Download and decompress the dlib 68-point landmark predictor if needed.

    Returns
    -------
    Path to the .dat file
    """
    if _PREDICTOR_PATH.exists():
        return _PREDICTOR_PATH

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bz2_path = _CACHE_DIR / "shape_predictor_68_face_landmarks.dat.bz2"

    log.info("Downloading dlib landmark predictor (~100 MB) …")
    urllib.request.urlretrieve(_PREDICTOR_URL, str(bz2_path))

    log.info("Decompressing …")
    with bz2.open(str(bz2_path), "rb") as f_in, \
         open(str(_PREDICTOR_PATH), "wb") as f_out:
        f_out.write(f_in.read())

    bz2_path.unlink()                           # remove the compressed file
    log.info("Predictor ready: %s", _PREDICTOR_PATH)
    return _PREDICTOR_PATH


# ── FFHQ alignment constants ─────────────────────────────────────────────────
# These numbers come from the original FFHQ dataset generation script
# (NVlabs/ffhq-dataset  /  dataset_tool.py).

# Which of the 68 dlib landmarks map to each facial region
_LM_LEFT_EYE   = list(range(36, 42))   # 6 points
_LM_RIGHT_EYE  = list(range(42, 48))   # 6 points
_LM_MOUTH      = list(range(48, 68))   # 20 points

# Output resolution (must match PSP training resolution)
OUTPUT_SIZE = 256


# ── core alignment logic ──────────────────────────────────────────────────────

def _get_landmarks(img_rgb: np.ndarray) -> Optional[np.ndarray]:
    """
    Detect 68 facial landmarks with dlib.

    Parameters
    ----------
    img_rgb : HxWx3 uint8 numpy array in RGB order

    Returns
    -------
    np.ndarray  shape (68, 2)  float64  [[x, y], …]
    or None if no face is detected
    """
    try:
        import dlib
    except ImportError as e:
        raise ImportError(
            "dlib is required for face alignment.\n"
            "Install it with:  pip install dlib\n"
            "Or use --no_align to skip alignment."
        ) from e

    predictor_path = _ensure_predictor()
    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))

    # dlib works on grayscale for detection
    import PIL.Image as _PIL
    gray = np.array(_PIL.fromarray(img_rgb).convert("L"))

    dets = detector(gray, 1)
    if len(dets) == 0:
        log.warning("No face detected — returning None")
        return None

    # use the largest detected face
    det = max(dets, key=lambda d: d.width() * d.height())
    shape = predictor(gray, det)
    lm = np.array([[shape.part(i).x, shape.part(i).y]
                   for i in range(68)], dtype=np.float64)
    return lm


def _compute_transform(
    lm: np.ndarray,
    output_size: int = OUTPUT_SIZE,
    transform_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute the similarity transform (rotation + scale + translation)
    that maps raw landmarks to the canonical FFHQ eye/mouth positions.

    Returns
    -------
    (quad, quad_for_crop, scale)
      quad          : 4 corner points of the source region in the input image
      quad_for_crop : same corners, used by PIL.transform
      scale         : upscale factor applied
    """
    # Eye and mouth centres from landmarks
    lm_eye_left  = lm[_LM_LEFT_EYE ].mean(axis=0)
    lm_eye_right = lm[_LM_RIGHT_EYE].mean(axis=0)
    lm_mouth     = lm[_LM_MOUTH    ].mean(axis=0)

    eye_avg   = (lm_eye_left + lm_eye_right) * 0.5
    eye_to_eye = lm_eye_right - lm_eye_left
    mouth_avg  = lm_mouth
    eye_to_mouth = mouth_avg - eye_avg

    # Choose x-axis as the vector from eye-centre to mouth, then build
    # an orthogonal y-axis.  The canonical FFHQ face has the eyes near
    # the top third and the mouth near the bottom third of the crop.
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x) + 1e-8
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)

    y = np.flipud(x) * [-1, 1]

    # Centre the crop slightly above the mouth
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])

    # Scale: we want output_size px output
    scale = output_size / (np.hypot(*x) * 2)

    return quad, quad.copy(), scale


def _align_from_landmarks(
    img: Image.Image,
    lm: np.ndarray,
    output_size: int = OUTPUT_SIZE,
) -> Image.Image:
    """
    Apply the FFHQ similarity transform to *img* given landmarks *lm*.

    Parameters
    ----------
    img         : PIL Image (RGB)
    lm          : (68, 2) landmark array from dlib
    output_size : pixel side-length of the output square crop

    Returns
    -------
    PIL Image  (RGB)  size output_size × output_size
    """
    quad, _, _ = _compute_transform(lm, output_size=output_size)

    # PIL.Image.transform expects the *inverse* mapping (destination → source)
    # We provide the 4 source corners and let PIL do the affine warp.
    quad_flat = quad.flatten()

    transform_size = output_size * 4            # work at 4× then downsample
    img_large = img.transform(
        (transform_size, transform_size),
        Image.QUAD,
        quad_flat,
        Image.BILINEAR,
    )
    img_out = img_large.resize((output_size, output_size), Image.LANCZOS)
    return img_out


# ── public API ────────────────────────────────────────────────────────────────

def align_face(
    image_path: Union[str, Path],
    output_size: int = OUTPUT_SIZE,
    no_align: bool = False,
    save_path: Optional[Union[str, Path]] = None,
) -> Image.Image:
    """
    Load an image and return an FFHQ-aligned face crop.

    Parameters
    ----------
    image_path  : path to input image (any PIL-readable format)
    output_size : output resolution in pixels (default 256)
    no_align    : if True, skip landmark detection and just resize —
                  use this when the image is already a clean aligned crop
                  to prevent double-cropping artefacts
    save_path   : if provided, save the aligned image to this path

    Returns
    -------
    PIL.Image.Image  mode='RGB'  size output_size × output_size

    Raises
    ------
    FileNotFoundError : image_path does not exist
    RuntimeError      : face detection failed and no_align=False

    Examples
    --------
        # raw photo from camera — run full alignment
        aligned = align_face("photo.jpg")

        # already-cropped dataset image — bypass alignment
        aligned = align_face("ffhq_00000.png", no_align=True)

        # save result as well
        aligned = align_face("photo.jpg", save_path="aligned/photo.png")
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    img = Image.open(str(image_path)).convert("RGB")

    # ── bypass mode ───────────────────────────────────────────────────────────
    if no_align:
        log.info("--no_align: skipping landmark detection, resizing only")
        aligned = img.resize((output_size, output_size), Image.LANCZOS)

    # ── full alignment ────────────────────────────────────────────────────────
    else:
        img_np = np.array(img)
        lm = _get_landmarks(img_np)

        if lm is None:
            raise RuntimeError(
                f"No face detected in {image_path.name}.\n"
                "If the image is already aligned, re-run with no_align=True."
            )

        aligned = _align_from_landmarks(img, lm, output_size=output_size)
        log.info(
            "Face aligned: %s  →  %dx%d",
            image_path.name, output_size, output_size,
        )

    # ── optional save ─────────────────────────────────────────────────────────
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        aligned.save(str(save_path))
        log.info("Aligned image saved → %s", save_path)

    return aligned


def align_directory(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    output_size: int = OUTPUT_SIZE,
    no_align: bool = False,
    extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp"),
) -> list[Path]:
    """
    Align all face images in a directory.

    Useful for batch-preprocessing AffectNet images before encoding them
    for direction training (scripts/find_directions.py).

    Parameters
    ----------
    input_dir   : folder containing raw face images
    output_dir  : folder to write aligned images into
    output_size : output resolution (default 256)
    no_align    : bypass alignment for all images
    extensions  : file extensions to process

    Returns
    -------
    list of Path objects for every successfully aligned image

    Example
    -------
        aligned_paths = align_directory(
            "affectnet/smile",
            "affectnet_aligned/smile",
        )
    """
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        p for p in sorted(input_dir.iterdir())
        if p.suffix.lower() in extensions
    ]

    if not paths:
        log.warning("No images found in %s", input_dir)
        return []

    log.info("Aligning %d images from %s …", len(paths), input_dir)

    success, failed = [], []
    for p in paths:
        out_path = output_dir / (p.stem + ".png")
        try:
            align_face(p, output_size=output_size,
                       no_align=no_align, save_path=out_path)
            success.append(out_path)
        except (RuntimeError, Exception) as exc:
            log.warning("Skipping %s: %s", p.name, exc)
            failed.append(p)

    log.info(
        "Alignment complete: %d succeeded, %d skipped",
        len(success), len(failed),
    )
    return success