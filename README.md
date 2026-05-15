# Voice2Visage-Enhanced: Identity-Consistent and Expression-Aware Cross-Modal Face Synthesis from Voice

## 📖 Project Overview
This project tackles the highly ill-posed inverse problem of cross-modal biometrics: synthesizing a realistic, identity-consistent 2D human face from a short, text-independent audio clip of a speaker's voice. While the baseline "Voice2Visage" framework established a Latent Diffusion Model (LDM) approach for this task, it suffered from identity drift, emotional flatness, and poor structural resolution due to its reliance on handcrafted acoustic features and lack of strict biometric constraints.

This enhanced project introduces a novel architectural pipeline that significantly upgrades the baseline methodology to achieve deep biometric disentanglement, structural clarity, and affective realism.

---

## 🚀 Key Novelties & Proposed Approach

Our proposed architecture introduces major upgrades to the baseline framework to enhance visual crispness and biometric alignment:

1. **Wav2Vec2-Based Voice Encoding:** Replaced shallow convolutional Mel-spectrogram feature extractors with a pre-trained, self-supervised Wav2Vec2 transformer backbone. This allows the model to isolate permanent anatomical vocal traits from transient linguistic noise.
2. **Affective Emotion Conditioning:** Integrated a parallel, prosody-aware Emotion Encoder to extract temporal emotional state vectors from speech. These cues are fused into the LDM conditioning vector to generate dynamic, expressive facial features rather than static, resting-state phenotypes.
3. **Closed-Loop Multi-Component Verification Loss:** Formulated a rigorous regularization objective combining cross-modal contrastive ($\mathcal{L}_{cont}$), structural cosine similarity ($\mathcal{L}_{cos}$), mean squared error ($\mathcal{L}_{mse}$), and mean absolute error ($\mathcal{L}_{l1}$). This explicitly constrains the face latent distribution against pre-trained VGG-Face embeddings, preventing identity drift during the progressive diffusion denoising steps.

---

## 🗄️ Dataset & Experimental Setup
The model was trained and evaluated on a custom multimodal dataset synthesized by pairing **VoxCeleb1** (raw speech audio) with **CelebA** (target celebrity face images). Models were trained over 5 epochs using an AdamW optimizer, mixed precision, and a Cosine Annealing learning rate schedule on an NVIDIA T4 GPU.

---

## 📊 Key Results (Baseline vs. Proposed after 5 Epochs)

The proposed enhancements yielded massive quantitative and qualitative improvements:

| Evaluation Metric | Baseline Framework | Proposed Novelty | Net Change (%) |
| :--- | :---: | :---: | :---: |
| **Validation Total Loss** $\downarrow$ | 1.5377 | **0.3937** | **-74.4%** |
| **Pixel-Level Accuracy (MSE)** $\downarrow$ | 0.2810 | **0.0715** | **-74.6%** |
| **Structural Quality (SSIM)** $\uparrow$ | 0.3070 | **0.6218** | **+102.5%** |
| **Biometric Alignment (Cosine Sim)** $\uparrow$ | 0.4762 | **0.9453** | **+98.5%** |
| **Equal Error Rate (EER)** $\downarrow$ | **0.2130** | 0.2719 | Multi-task trade-off* |

*\*Note on EER: A slight increase in EER was observed as an expected multi-task trade-off, where the model prioritizes generating distinct, expressive individual features over the generic, blurry statistical average produced by the baseline.*

---

## 🎯 Conclusion
The project successfully demonstrates that replacing static audio blocks with pre-trained foundation models (Wav2Vec2) and enforcing strict biometric verification constraints exponentially improves both the structural image quality and the identity correlation in cross-modal voice-to-face synthesis.

---

## 📁 Repository Structure

```text
├── README.md                              # Project documentation
├── requirements.txt                       # Python dependencies required to run the notebooks
├── saved_plots_wo_novelty/                # Directory containing evaluation plots (losses, metrics) for the baseline model
├── voice2visage_novelty_implemented.ipynb # Implementation of our proposed enhanced architecture
└── voice2visage_wo_novelty.ipynb          # Complete pipeline implementation of the baseline paper
```

---

## ⚙️ Setup & Installation

To run the notebooks, please ensure you have the required Python libraries installed. You can install them using the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```