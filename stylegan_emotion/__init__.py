"""
stylegan_emotion
================
StyleGAN2 latent-space emotion editing.

Edits a face image's expression (smile, frown, shocked, …) by walking
a pre-computed InterfaceGAN boundary vector inside the W+ latent space.
No age logic.  No SAM router.  Pure expression control.

Pipeline
--------
image  ──►  PSP encoder  ──►  W+ codes (18 × 512)
                                    │
                    emotion boundary (.npy)
                                    │
                              composer.py
                          (layer mask  +  norm clamp)
                                    │
                         frozen StyleGAN2 G
                                    │
                              output image

Public API (import from here)
------------------------------
    from stylegan_emotion import encode, compose, generate, dial

    # encode
    w = encode.get_codes(image, encoder, device)          # (1, 18, 512)

    # edit
    w_edit = compose.apply_emotion(
        codes         = w,
        boundary      = boundary,          # (1, 512) unit vector
        strength      = 2.0,
        layers        = (4, 8),            # expression layers
        delta_max     = 0.35,
        preserve_id   = False,
    )

    # decode
    img = generate.decode(w_edit, G, device)              # PIL.Image

    # sweep
    frames = dial.sweep(w, boundary, G, device, steps=10)

Supported emotions (pre-computed boundaries in data/)
------------------------------------------------------
    smile     frown     shocked

    Pass the loaded boundary tensor to compose.apply_emotion().

Layer convention (StyleGAN2 FFHQ 1024px, 18 layers)
-----------------------------------------------------
    0 – 3   coarse  (identity, bone structure)   ← frozen by default
    4 – 7   mid     (expression, mouth, eyes)    ← emotion lives here
    8 – 17  fine    (skin, colour, texture)      ← untouched

Version
-------
    0.1.0  —  initial release (emotion editing, no aging)
"""

__version__ = "0.1.0"
__author__  = "stylegan-emotion-project"

# ── lazy imports so the package loads even without heavy deps installed ──────
# (useful for unit tests and CI that don't have torch available)

def _lazy(module_name: str):
    """Return a module proxy that imports on first attribute access."""
    import importlib, types

    class _Proxy(types.ModuleType):
        _mod = None

        def _load(self):
            if self._mod is None:
                self._mod = importlib.import_module(module_name)
            return self._mod

        def __getattr__(self, name):
            return getattr(self._load(), name)

        def __repr__(self):
            return f"<lazy module '{module_name}'>"

    proxy = _Proxy(module_name)
    return proxy


align    = _lazy("stylegan_emotion.align")
encode   = _lazy("stylegan_emotion.encode")
composer = _lazy("stylegan_emotion.composer")
generate = _lazy("stylegan_emotion.generate")
dial     = _lazy("stylegan_emotion.dial")
utils    = _lazy("stylegan_emotion.utils")

# ── convenience re-exports ────────────────────────────────────────────────────
# These names are importable directly:
#   from stylegan_emotion import EMOTIONS, EXPRESSION_LAYERS

EMOTIONS: tuple = ("smile", "frown", "shocked")

# Layers that carry expression information in StyleGAN2-FFHQ.
# composer.py uses this as the default range when no explicit layers arg
# is passed.  Override per-call if needed.
EXPRESSION_LAYERS: tuple = (4, 8)   # slice(4, 8)  →  layers 4, 5, 6, 7

__all__ = [
    "__version__",
    "__author__",
    "align",
    "encode",
    "composer",
    "generate",
    "dial",
    "utils",
    "EMOTIONS",
    "EXPRESSION_LAYERS",
]