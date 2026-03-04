# Semantic Segmentation of Pets using U-Net with ResNet34 Encoder

**Course:** Advanced Deep Learning Models  
**Author:** Sidharth Gupta  
**Date:** February 2026

---

## Overview

This project implements a binary semantic segmentation model that separates pets from their background in images. It uses a U-Net architecture with a pretrained ResNet34 encoder, trained on the Oxford-IIIT Pet Dataset using a two-phase transfer learning strategy.

**Final Results:**
| Metric | Target | Achieved |
|--------|--------|----------|
| Validation IoU | ≥ 0.75 | **0.8419** |
| Validation Dice Score | ≥ 0.80 | **0.9077** |

---

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- NumPy
- Pillow (PIL)
- Matplotlib
- scikit-learn
- JupyterLab

Install all dependencies with:

```bash
pip install torch torchvision numpy pillow matplotlib scikit-learn jupyterlab
```

---

## Dataset Setup

1. Download the **Oxford-IIIT Pet Dataset** from [https://www.robots.ox.ac.uk/~vgg/data/pets/](https://www.robots.ox.ac.uk/~vgg/data/pets/)
2. Extract both `images.tar.gz` and `annotations.tar.gz`
3. Place the extracted folders so the structure looks like this:

```
project/
├── oxford-iiit-pet/
│   ├── images/          # .jpg images
│   └── annotations/
│       └── trimaps/     # .png segmentation masks
└── segmentation.ipynb
```

> The notebook must be placed **outside** the `oxford-iiit-pet/` folder, at the same level as it.

---

## How to Run

1. Launch JupyterLab from the project folder:

```bash
cd project/
jupyter lab
```

2. Open `segmentation.ipynb`

3. Run all cells **in order** from top to bottom. The notebook is divided into clearly labelled sections:

| Section | Description |
|---------|-------------|
| Cell 1 | Imports and config |
| Cell 2 | Dataset class |
| Cell 3 | DataLoaders + sanity check plot |
| Cell 4 | U-Net model definition |
| Cell 5 | Model instantiation + shape check |
| Cell 6 | Loss functions (BCE + Dice) |
| Cell 7 | Evaluation metrics (IoU, Dice Score) |
| Cell 8 | Training loop functions |
| Cell 9 | Phase 1 training (encoder frozen) |
| Cell 10 | Phase 2 training (encoder fine-tuned) |
| Cell 11 | Training curve plots |
| Cell 12 | Prediction visualisation |

---

## Training Details

Training is done in two phases:

- **Phase 1** — ResNet34 encoder is frozen. Only the decoder is trained for 5 epochs using Adam with `lr=1e-3`. This protects pretrained encoder weights early in training.
- **Phase 2** — The two deepest encoder stages (`layer3`, `layer4`) are unfrozen. Full model is fine-tuned for 5 epochs using Adam with `lr=1e-4`.

The best model checkpoint (based on validation IoU) is saved as `unet_best.pth`.

> **Note:** Training was conducted on CPU. Each epoch takes approximately 10–15 minutes depending on hardware. Total training time is within the 8-hour project budget.

---

## Output Files

After running the full notebook, the following files will be saved in the project directory:

| File | Description |
|------|-------------|
| `unet_phase1.pth` | Model checkpoint after Phase 1 |
| `unet_best.pth` | Best model checkpoint from Phase 2 |
| `training_curves.png` | Loss, IoU, and Dice score plots across all epochs |
| `predictions.png` | Visualisation of predictions on 4 validation samples |

---

## Project Structure

```
project/
├── oxford-iiit-pet/
│   ├── images/
│   └── annotations/
│       └── trimaps/
├── segmentation.ipynb       # Main notebook
├── unet_phase1.pth          # Generated after running
├── unet_best.pth            # Generated after running
├── training_curves.png      # Generated after running
├── predictions.png          # Generated after running
└── README.md
```
