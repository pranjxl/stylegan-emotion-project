"""
scripts/edit_emotion.py
=======================
The main command-line interface for the stylegan-emotion-project.
Runs a single image through the complete pipeline.
"""

import argparse
import sys
from pathlib import Path
import torch

# --- THE FIX: Tell Python to look in the root folder for our package ---
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
# -----------------------------------------------------------------------

# Import our custom package modules
from stylegan_emotion.utils import get_device, get_logger, load_boundary, save_image
from stylegan_emotion.align import align_face
from stylegan_emotion.encode import load_encoder, get_codes
from stylegan_emotion.composer import LatentComposer
from stylegan_emotion.generate import load_generator, decode

log = get_logger("edit_emotion")

def main():
    parser = argparse.ArgumentParser(description="Edit facial expressions using StyleGAN2.")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to raw input image")
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to save the edited image")
    parser.add_argument("-b", "--boundary", type=str, default="data/smile_boundary.npy", help="Path to boundary vector (.npy)")
    parser.add_argument("-s", "--strength", type=float, default=2.0, help="Edit strength (positive for smile, negative for frown)")
    parser.add_argument("--no_align", action="store_true", help="Skip dlib alignment if image is already a 256x256 FFHQ crop")
    
    args = parser.parse_args()
    
    # 1. Setup Engine
    device = get_device()
    log.info("--- Starting Emotion Edit Pipeline ---")
    
    # 2. Alignment Pre-processing
    aligned_pil = align_face(args.input, no_align=args.no_align)
    
    # 3. Latent Inversion (Image -> Math)
    encoder = load_encoder("pretrained/psp_ffhq_encode.pt", device)
    w_latent = get_codes(aligned_pil, encoder, device)
    
    # Free up VRAM by deleting the encoder before loading the generator
    del encoder 
    torch.cuda.empty_cache()
    
    # 4. Latent Composition (The Math Edit)
    boundary = load_boundary(args.boundary, device)
    comp = LatentComposer(device=device)
    w_edit = comp.apply_emotion(w_latent, boundary, args.strength)
    
    # 5. Image Generation (Math -> Image)
    generator = load_generator("pretrained/stylegan2-ffhq-config-f.pt", device)
    img_tensor = decode(w_edit, generator, device)
    
    # 6. Save Output
    save_image(img_tensor, args.output)
    log.info("--- Pipeline Complete ---")

if __name__ == "__main__":
    main()