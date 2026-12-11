[microdefect_x_readme.md](https://github.com/user-attachments/files/36203535/microdefect_x_readme.md)
# Anomaly-detection-# MicroDefect-X: Self-Supervised Industrial Anomaly Detection & Localization

**MicroDefect-X** is an end-to-end computer vision pipeline built in PyTorch for unsupervised surface defect detection and pixel-level anomaly localization on the **MVTec Anomaly Detection (MVTec AD)** benchmark.

By training exclusively on defect-free ("good") samples, the model learns normal visual representations and flags structural deviations, scratches, dents, and contamination during inference without requiring labeled defect examples.

---

## Key Features

* **Automated Dataset Pipeline:** Automatically downloads, verifies, and extracts the MVTec AD dataset (`mvtec_anomaly_detection.tar.xz`) into an organized directory structure.
* **Self-Supervised Representation Learning:** Trains purely on normal manufacturing samples using image reconstruction and perceptual/structural loss objectives.
* **Pixel-Level Defect Localization:** Generates spatial anomaly heatmaps and binary segmentation masks to pinpoint exact defect boundaries.
* **Quantitative Evaluation & Visualization:** Computes image-level and pixel-level AUROC metrics alongside loss convergence plots (`math_losses.png`) and visual overlays of input images, ground-truth masks, and predicted anomaly maps.

---

## Project Structure

```text
MicroDefect-X/
├── MicroDefect_X.ipynb      # Main Google Colab / Jupyter Notebook pipeline
├── results/
│   └── figures/             # Saved training curves and anomaly localization heatmaps
├── data/                    # (Ignored in Git) MVTec AD dataset directory
├── runs/                    # (Ignored in Git) Saved PyTorch model checkpoints (*.pt)
├── .gitignore               # Excludes heavy datasets and model weights from version control
└── README.md                # Project documentation
```

---

## Getting Started

### 1. Run in Google Colab (Recommended)
1. Open `MicroDefect_X.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Enable GPU acceleration via **Runtime** > **Change runtime type** > **T4 GPU** (or better).
3. Run all cells sequentially to download the MVTec AD category data, train the model, and generate evaluation figures.

### 2. Run Locally
Clone the repository and install the required dependencies:

```bash
git clone https://github.com/jasmineghalyan-beep/MicroDefect-X.git
cd MicroDefect-X
pip install torch torchvision numpy matplotlib scikit-learn pillow tqdm jupyter
jupyter notebook MicroDefect_X.ipynb
```

---

## Dataset

This project uses the **MVTec AD** dataset introduced by Bergmann et al. (*CVPR 2019*), which contains high-resolution industrial inspection images across object and texture categories (such as `bottle`, `cable`, `capsule`, `metal_nut`, `screw`, `tile`, `wood`, etc.).

* **Training Split:** Contains only defect-free (`good`) images.
* **Test Split:** Contains both defect-free images and multiple defect types paired with pixel-accurate ground-truth masks.

---

## Results & Outputs

Running the notebook automatically populates `results/figures/` with:
* **Loss Convergence Curves:** Tracks training loss components across epochs.
* **Anomaly Heatmaps:** Side-by-side comparisons of original test samples, ground-truth defect masks, predicted anomaly score maps, and thresholded overlays.

---

## License

This project is open-source and available under the [MIT License](https://opensource.org/licenses/MIT).
