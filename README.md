# FaceSwap Studio Kit

<p align="center"><img src="assets/social_preview.png" alt="FaceSwap-Studio-Kit banner" width="100%" /></p>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![CI](https://img.shields.io/badge/Tests-unittest-22c55e)](.github/workflows/ci.yml)

**Dataset quality auditor, perceptual-hash duplicate detector, GPU/VRAM advisor, and CLI command planner** for [deepfakes/faceswap](https://github.com/deepfakes/faceswap) — authored by **Muhammad Zeeshan**.

> Most failed FaceSwap runs come from **bad training data** (blurry frames, dark lighting, near-duplicate video frames) or mismatched VRAM settings. `FaceSwap Studio Kit` catches those problems *before* you spend hours training.

![Audit Preview Layout](assets/audit_preview.svg)

## Architecture

```mermaid
flowchart LR
    A["Raw Face Folder"] --> B["quality.py (Blur, Exposure, dHash)"]
    B --> C["report.py (JSON + Dark HTML Audit)"]
    D["Host System"] --> E["hardware.py (GPU/VRAM Probe)"]
    E --> F["Recommended Model, Batch & CLI Commands"]
```

## Features
- **Quality Scoring (0–100):** Flags low-res, blurry (Laplacian variance), dark, overexposed, and clipped frames.
- **Perceptual-Hash Deduplication (`dHash`):** Clusters near-duplicate frames and keeps the sharpest frame in each group.
- **Standalone HTML + JSON Report:** Clean dark-mode dashboard with per-frame breakdown and readiness rating (`insufficient` / `minimal` / `good` / `excellent`).
- **Hardware Advisor & Command Planner:** Detects NVIDIA (`nvidia-smi`), Apple Silicon, or CPU fallback and outputs ready-to-run `extract`, `train`, and `convert` commands.

## Quick Start

```bash
pip install -e .
fs-kit audit ./faces_a --out ./audit_a
fs-kit hardware
fs-kit plan --src-a person_a.mp4 --src-b person_b.mp4 --model-dir models/run1
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap
- [ ] Face-count & bounding-box centering check
- [ ] Automatic move/quarantine mode (`--quarantine`) for blurry & duplicate frames
- [ ] Google Colab / RunPod turnkey launcher notebook

## Ethics & Upstream Attribution
This is an independent MIT-licensed companion toolkit written by **Muhammad Zeeshan**. It does **not** redistribute `deepfakes/faceswap` source code. Use face-swapping tools ethically and only with explicit consent. See [NOTICE.md](NOTICE.md).

## Author
**Muhammad Zeeshan** — MIT License
