# Perceptual Uncertainty Maps for NeRF Reconstruction

> Built on [Nerfstudio](https://www.nerf.studio/) — specifically extending the **Nerfacto** model. All modifications related to perceptual uncertainty weighting and frequency-splitting were implemented for this project.

---

## Overview

Standard NeRF training relies on pixel-wise reconstruction loss, which can miss perceptually salient artifacts like blur and edge inconsistencies. This project improves reconstruction quality by explicitly guiding training toward **perceptually weak regions** of rendered images.

Two contributions are introduced:

1. **Perceptual Uncertainty Maps** — identify regions likely to contain noticeable errors and reweight the training loss accordingly.
2. **Frequency-Splitting Extension** — separates coarse and fine feature representations within a multi-resolution hash-grid and applies frequency-specific uncertainty weighting.

---

## Method

### Perceptual Uncertainty Maps

The uncertainty map combines two complementary signals:

| Signal | Description |
|--------|-------------|
| **Blur Map** | Measures relative sharpness differences between rendered and ground-truth images using Laplacian responses |
| **Edge Map** | Detects strong image boundaries using Sobel filtering |

The normalized maps are fused into a single per-pixel uncertainty map, which is converted into loss weights. Regions with higher uncertainty receive greater training emphasis.

### Frequency-Splitting Extension

A modified Nerfacto architecture splits hash-grid features into two branches:

- **Low-frequency branch** — captures coarse structure
- **High-frequency branch** — captures fine detail

Each branch independently predicts RGB output and receives supervision through frequency-specific uncertainty-weighted losses.

---

## Results

Experiments were conducted on scenes from the **LLFF dataset**.

### Key Findings

- **Uncertainty weighting** improved qualitative sharpness in several regions — most notably fine structures such as the fern trunk in the LLFF *Fern* scene.
- **Quantitative results** were scene-dependent: some scenes showed improved LPIPS scores; others showed minor degradation.
- **Frequency-splitting** produced noticeably blurrier renderings and underperformed both the baseline and uncertainty-only models, indicating that further architectural and loss-design refinements are needed.

---

## Acknowledgments

This project builds on the [Nerfstudio](https://www.nerf.studio/) framework and the Nerfacto model. The perceptual uncertainty weighting methods and frequency-splitting extensions were developed as part of this research project.
