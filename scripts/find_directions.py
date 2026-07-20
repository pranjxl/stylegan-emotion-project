"""
scripts/find_directions.py
==========================
Trains a Linear SVM to find custom semantic boundaries in the W+ latent space.
"""

import argparse
import sys
import os
from pathlib import Path
import torch
import numpy as np
from sklearn.svm import SVC

# Tell Python to look in the root folder for our engine
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from stylegan_emotion.utils import get_device, get_logger
from stylegan_emotion.align import align_face
from stylegan_emotion.encode import load_encoder, get_codes

log = get_logger("find_directions")

def encode_folder(folder_path: str, encoder, device) -> np.ndarray:
    """Aligns and encodes all images in a folder into W+ latent codes."""
    latent_codes = []
    valid_paths = [p for p in Path(folder_path).glob("*") if p.suffix.lower() in [".jpg", ".png", ".jpeg"]]
    
    log.info("Encoding %d images from %s...", len(valid_paths), folder_path)
    
    for img_path in valid_paths:
        try:
            # 1. Dlib Alignment
            aligned_pil = align_face(str(img_path))
            
            # 2. pSp Latent Inversion
            w_latent = get_codes(aligned_pil, encoder, device)
            
            # W+ is shape (1, 18, 512). We strip the batch dimension and save it.
            latent_codes.append(w_latent.detach().cpu().numpy().squeeze(0))
        except Exception as e:
            log.warning("Skipping %s: %s", img_path.name, str(e))
            
    return np.array(latent_codes)

def main():
    parser = argparse.ArgumentParser(description="Train a custom semantic boundary using a Linear SVM.")
    parser.add_argument("--neutral", type=str, required=True, help="Path to folder containing neutral face images")
    parser.add_argument("--emotion", type=str, required=True, help="Path to folder containing the target emotion faces")
    parser.add_argument("-o", "--output", type=str, required=True, help="Output path for the .npy boundary file")
    
    args = parser.parse_args()

    device = get_device()
    log.info("--- Starting Latent Boundary Training ---")
    
    encoder = load_encoder("pretrained/psp_ffhq_encode.pt", device)
    
    # 1. Encode both datasets into math
    neutral_latents = encode_folder(args.neutral, encoder, device)
    emotion_latents = encode_folder(args.emotion, encoder, device)
    
    if len(neutral_latents) == 0 or len(emotion_latents) == 0:
        log.error("CRITICAL: One or both image folders are empty or failed to encode.")
        return
        
    # Free up VRAM
    del encoder
    torch.cuda.empty_cache()

    # 2. Data Preparation for the SVM
    # We flatten the (18, 512) latent vectors into a single 9216-length array for training
    X_neutral = neutral_latents.reshape(neutral_latents.shape[0], -1)
    y_neutral = np.zeros(X_neutral.shape[0])  # Class 0: Neutral
    
    X_emotion = emotion_latents.reshape(emotion_latents.shape[0], -1)
    y_emotion = np.ones(X_emotion.shape[0])   # Class 1: Target Emotion
    
    X = np.vstack((X_neutral, X_emotion))
    y = np.concatenate((y_neutral, y_emotion))
    
    # 3. Train the Linear Support Vector Machine
    log.info("Training Linear SVM on %d total latent vectors...", X.shape[0])
    svm = SVC(kernel='linear')
    svm.fit(X, y)
    
    accuracy = svm.score(X, y) * 100
    log.info("SVM Training Accuracy: %.2f%%", accuracy)
    
    # 4. Extract and format the normal vector
    # The normal of the SVM decision boundary becomes our semantic editing direction
    raw_boundary = svm.coef_.reshape(1, 18, 512)
    
    # We average the boundary across the 18 layers to create a unified (1, 1, 512) vector
    # This allows it to plug directly into our composer.py masking logic
    unified_boundary = np.mean(raw_boundary, axis=1, keepdims=True)
    
    # Normalize the vector so strength adjustments (like -2.0 or 2.0) are mathematically consistent
    unified_boundary = unified_boundary / np.linalg.norm(unified_boundary)
    
    # 5. Save the output
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    np.save(args.output, unified_boundary)
    log.info("--- Training Complete ---")
    log.info("New semantic boundary saved to: %s", args.output)

if __name__ == "__main__":
    main()