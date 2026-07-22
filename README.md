# 🎭 StyleGAN2 Emotion Editing via Latent Space Manipulation

A generative machine learning pipeline that embeds real facial images into the extended StyleGAN2 latent space ($W+$) and mathematically manipulates their emotional states. This project leverages a pixel2style2pixel (pSp) encoder for image inversion and custom Support Vector Machine (SVM) boundaries to control complex facial expressions.




## 🧠 Core Architecture

*   **Latent Encoder:** Utilizes the pretrained pSp network (`psp_ffhq_encode.pt`) to bypass traditional, slow optimization methods, instantly projecting real-world facial images into the StyleGAN2 $W+$ latent space.
*   **Generative Engine:** Uses a pretrained StyleGAN2 (FFHQ) generator to reconstruct the latent codes back into high-fidelity, photorealistic images.
*   **Semantic Emotion Boundaries:** Custom latent boundary vectors (`.npy`) trained from scratch to mathematically separate specific emotional states (Smile, Shock, Anger, Sadness).

*   

## 📊 Dataset & Training

Because standard StyleGAN2 distributions heavily skew towards smiling and neutral faces, custom vectors were required for granular emotion control.
*   **Dataset:** FER-2013 (Facial Expression Recognition 2013).
*   **Alignment:** Utilizes `dlib` for strict facial landmark detection and automatic alignment/cropping before encoding.
*   **SVM Calculations:** Linear SVMs map the encoded $W+$ vectors to discover the optimal separating hyperplanes between neutral faces and target emotions, achieving >99% mathematical separation accuracy during training.

*   

## ⚙️ Environment Setup & Workflow


This project is optimized for a dual-compute workflow:

1. **Heavy Training (Kaggle / Cloud GPU):** 
   Batch encoding thousands of FER-2013 images and calculating the SVM boundaries is highly compute-intensive. Use the provided training scripts on a Tesla T4 (or equivalent) environment.
   ```bash
   python scripts/find_directions.py \
     --neutral /path/to/fer2013/train/neutral \
     --emotion /path/to/fer2013/train/sad \
     -o sad_boundary.npy


   
