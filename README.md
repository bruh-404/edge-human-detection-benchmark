<div align="center">

# Edge Human Detection Benchmark: YOLOv5n–YOLO11n & SSD-MobileNetV2 for Real-Time Surveillance

[![English](https://img.shields.io/badge/Language-English-1F4E78?style=for-the-badge)](README.md)
[![Deutsch](https://img.shields.io/badge/Sprache-Deutsch-2F855A?style=for-the-badge)](README.de.md)
[![Persian](https://img.shields.io/badge/Language-Persian%20(Farsi)-C53030?style=for-the-badge)](README.fa.md)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Models](https://img.shields.io/badge/Models-6%20Architectures%20(12%20Checkpoints)-orange.svg)](#4-model-architectures--training-specifications)
[![Dataset](https://img.shields.io/badge/Dataset-19%2C488%20Images%20%7C%201%20Class%20(person)-brightgreen.svg)](#3-surveillance-human-detection-dataset)
[![Edge Hardware](https://img.shields.io/badge/Edge%20Hardware-Jetson%20Nano%202GB%20%7C%20Raspberry%20Pi%204B-purple.svg)](#8-edge-hardware-inference-speed-benchmarks)

</div>

---

## 1. Overview & Motivation

Conventional closed-circuit television (CCTV) systems primarily record video for post-incident review and lack real-time autonomous alerting. Enabling instant human detection alarms directly on low-power edge hardware preserves privacy, eliminates continuous raw-video upload bandwidth, and reduces response latency, yet imposes strict compute, memory, and software-stack constraints.

This repository provides the reproducible benchmark suite, trained single-class (`person`) weights, COCO pretrained baselines, surveillance dataset release, comprehensive Excel/CSV tables, evaluation and plotting scripts, and 300 DPI publication figures comparing **five successive lightweight YOLO generations** (`YOLOv5n`, `YOLOv8n`, `YOLOv9t`, `YOLOv10n`, `YOLO11n`) against **`SSD-MobileNetV2`** across **10 deployment formats** on **NVIDIA Jetson Nano 2GB** and **Raspberry Pi 4B (4GB)**.

<p align="center">
  <img src="figures/fig_retrofit_arch_en.png" alt="Conceptual Edge AI Retrofit Architecture for Legacy CCTV" width="94%"/>
</p>

### Authors
* **Saeed Rezaei Nour**: M.Sc. Student in Artificial Intelligence, School of Computer Engineering, University of Tehran
* **Amirhossein Eslami**: B.Sc. in Computer Engineering, Faculty of Technical & Engineering of Miyaneh, University of Tabriz
* **Reza Afrouzian**: Professor, Faculty of Electrical & Computer Engineering, University of Tabriz

### Key Highlights
* **Impact of Surveillance Domain Retraining:** Fine-tuning on the 19,488-image single-class surveillance dataset improves `mAP@0.50` by **+18.4% to +35.0%** across YOLO models (from `0.468–0.597` to `0.631–0.721`) and **+102.1% (`2.02×`)** for `SSD-MobileNetV2` (from `0.275` to `0.556`), with every gain statistically significant (`p < 0.001`, 1,000 paired bootstrap resamples).
* **Top-Down Indoor & Night Gains:** On challenging wide-angle overhead indoor CCTV (`CAVIAR 384×288`), pretrained COCO models collapse (`0.015–0.248` `mAP@0.50`), whereas retraining boosts YOLO accuracy by **2.25×–4.15×** (`0.494–0.567`) and `SSD-MobileNetV2` by **28.6×** (`0.015 → 0.441`).
* **Highest Accuracy Winner (`YOLOv9t`):** `YOLOv9t` achieves the highest `mAP@0.50` (**`0.721`**, 95% CI `[0.696, 0.744]`), `mAP@0.50:0.95` (**`0.428`**), and optimal `F1-Score` (**`0.719`**), statistically outperforming all other architectures (`p < 0.001` after Bonferroni correction).
* **Second Tier (`YOLOv8n` & `YOLOv10n`):** `YOLOv8n` (`0.690` `mAP@0.50`, `0.397` `mAP@0.50:0.95`) and `YOLOv10n` (`0.686` `mAP@0.50`, `0.405` `mAP@0.50:0.95`) are statistically tied (`p = 0.400`) and both significantly outperform `YOLO11n` (`0.664`), `YOLOv5n` (`0.631`), and `SSD-MobileNetV2` (`0.556`).
* **Edge Deployment Pareto Winners:**
  * **NVIDIA Jetson Nano 2GB (TensorRT FP16):** `YOLOv9t` (**`0.721` @ `12.78 FPS`**) for maximum accuracy; `YOLOv8n` (**`0.690` @ `14.11 FPS`**) for the best accuracy–speed balance (Pareto-dominating `YOLO11n` at `0.664` / `13.97 FPS`).
  * **Raspberry Pi 4B 4GB (CPU Only):** `OpenVINO` delivers peak YOLO speed (`2.47–3.18 FPS`); `YOLOv9t` (`2.47 FPS`), `YOLOv8n` (`3.16 FPS`), `YOLOv10n` (`3.18 FPS`), and `SSD-MobileNetV2` GraphDef (`3.77 FPS`) form the Pareto frontier, though no model reaches 4 FPS on CPU-only hardware.

---

## 2. Repository Structure

```text
edge-human-detection-benchmark/
├── README.md                              # Complete documentation (English)
├── README.de.md                           # Vollständige Dokumentation (Deutsch)
├── README.fa.md                           # مستندات کامل (فارسی)
├── LICENSE                                # GNU GPLv3 License
├── requirements.txt                       # Python dependencies
├── dataset/
│   ├── data.yaml                          # Single-class (nc=1, person) YOLO dataset config
│   ├── gt_test.coco.json                  # Exact COCO-format ground truth for 482 test images
│   └── (images/ & labels/)                # Downloadable from GitHub Releases v1.0.0 (1.74 GiB ZIP)
├── weights/
│   ├── pretrained/                        # Official COCO 80-class baseline checkpoints
│   │   ├── yolov5n.pt                     # Classic anchor-based YOLOv5n (matched baseline)
│   │   ├── yolov5nu.pt                    # Supplementary Ultralytics YOLOv5nu checkpoint
│   │   ├── yolov8n.pt
│   │   ├── yolov9t.pt
│   │   ├── yolov10n.pt
│   │   ├── yolo11n.pt
│   │   ├── ssd_mobilenet_v2_pretrained.tflite   # 300x300, max_det=10
│   │   └── ssd_labelmap.txt
│   └── retrained/                         # Single-class (person) surveillance fine-tuned weights
│       ├── yolov5n_retrained.pt
│       ├── yolov8n_retrained.pt
│       ├── yolov9t_retrained.pt
│       ├── yolov10n_retrained.pt
│       ├── yolo11n_retrained.pt
│       ├── ssd_mobilenet_v2_retrained.tflite    # 416x416, max_det=100
│       └── ssd_labelmap.txt
├── results/
│   ├── benchmark_results_complete.xlsx    # 12-sheet formatted Excel workbook with ALL metrics
│   ├── accuracy_metrics.csv               # Full COCO & threshold metrics for all 13 checkpoints
│   ├── summary_comparison.csv             # Pretrained vs. Retrained gains + best edge FPS
│   ├── resolution_breakdown.csv           # Per-subset metrics (CCTV 640, LLVIP, CAVIAR, Other)
│   ├── detection_outcomes.csv             # TP / FP / FN at τ=0.25, τ*, and τ=0.50
│   ├── fp_error_analysis.csv              # FP error taxonomy (A1, A2, B, C) at τ=0.50 & τ=0.25
│   ├── bootstrap_pairwise.csv             # 1,000-iteration paired bootstrap & Bonferroni tests
│   ├── model_specs.csv                    # Exact fused params, GFLOPs, sizes, training config
│   ├── dataset_statistics.csv             # Split & subset counts, crowd stats, scale breakdowns
│   ├── speed_benchmarks.csv               # Full 10-format FPS benchmarks on Jetson Nano & RPi 4B
│   ├── pr_curves_data.csv                 # 101-point Precision-Recall curves for all models
│   ├── threshold_sweep_f1.csv             # Confidence sweep (0.01–0.95) for all models
│   ├── per_image_metrics.csv              # Per-image TP/FP/FN across all 482 test images
│   ├── test_image_manifest.csv            # Metadata & scale counts per test image
│   └── predictions/                       # Cached raw COCO-format JSON detections per model
├── scripts/                               # Evaluation, benchmarking, and plotting scripts
│   ├── evaluate_all_models.py             # End-to-end inference, COCO eval, bootstrap & Excel
│   ├── benchmark_inference_speed.py       # Frame-by-frame edge hardware FPS benchmark runner
│   ├── plot_dataset_stats.py              # Generates fig1_dataset_stats
│   ├── plot_pr_curves.py                  # Generates fig2_pr_curves
│   ├── plot_pretrained_vs_retrained.py    # Generates fig3_pretrained_vs_retrained
│   ├── plot_f1_confidence.py              # Generates fig4_f1_confidence
│   ├── plot_fp_analysis.py                # Generates fig5_fp_analysis
│   ├── plot_detection_outcomes.py         # Generates fig6_detection_outcomes
│   ├── plot_speed_accuracy_pareto.py      # Generates fig7_speed_accuracy_pareto
│   ├── plot_fps_heatmap.py                # Generates fig8_fps_heatmap
│   ├── plot_qualitative_samples.py        # Generates fig9_qualitative_comparison + 4 scenarios
│   ├── plot_top_fp_audit.py               # Generates visual Category-C FP audit grids
│   └── run_all_plots.py                   # Master plotting orchestrator
├── figures/                               # All publication figures (300 DPI PDF & PNG)
├── samples/                               # Qualitative scenario comparisons & FP visual audits
├── deploy/                                # Production Edge-Guard service, CLI menu & 1-click installer
│   ├── install.sh                         # One-click installer (Ubuntu / Debian / RPi OS / Jetson)
│   ├── edge-guard                         # Interactive terminal management panel & CLI
│   ├── edge-guard.service                 # Systemd unit for power-loss auto-recovery
│   ├── config.yaml                        # Modular configuration with toggles for every feature
│   ├── service.py                         # Main RTSP / USB inference & event orchestration service
│   ├── detectors.py                       # Multi-format backend (.pt, .engine, OpenVINO, ONNX, TFLite, NCNN)
│   ├── recorder.py                        # Event-only (pre/post buffer) & continuous recorder + retention
│   ├── notifier.py                        # Async Telegram, Webhook, MQTT, GPIO relay & CSV/SQLite logger
│   ├── web_ui.py                          # Optional zero-dependency local LAN dashboard
│   ├── cli_helper.py                      # Safe YAML reader/toggler helper for edge-guard CLI
│   └── requirements-deploy.txt            # Lightweight deployment dependencies
└── docs/                                  # Complete zero-to-hero technician deployment manuals
    ├── Edge_Guard_Technician_Manual_EN.pdf / .docx
    ├── Edge_Guard_Technician_Manual_FA.pdf / .docx
    └── Edge_Guard_Technician_Manual_DE.pdf / .docx
```

---

## 3. Surveillance Human Detection Dataset

The curated single-class (`0: person`) dataset combines real-world surveillance and human-centric sources: **CCTV Curation**, **COCO Limited (person-only)**, **Human Dataset v2**, **LLVIP** (night low-light street CCTV), **CAVIAR** (indoor overhead wide-angle CCTV), plus custom hard-negative training additions, followed by manual quality filtering and bounding-box refinement.

> **Download the Full Dataset (19,488 Images + YOLO Labels):**  
> Download `surveillance_human_detection_dataset.zip` (~1.74 GiB / 1.87 GB) from the [**Releases (`v1.0.0`)**](https://github.com/bruh-404/edge-human-detection-benchmark/releases/tag/v1.0.0) page and extract it directly into `dataset/`.

### Split & Test Subset Statistics

| Split / Test Subset | Images | Person-Positive (%) | Valid Person Boxes | Mean Persons/Img | Max Crowd | Small (`<32²`) | Medium (`32²–96²`) | Large (`≥96²`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 15,402 | 15,402 (100%) | 50,806 | 3.30 | 66 | 7,923 (15.6%) | 19,387 (38.2%) | 23,496 (46.3%) |
| **Validation** | 3,604 | 3,604 (100%) | 14,362 | 3.99 | 74 | 2,247 (15.7%) | 6,251 (43.5%) | 5,864 (40.8%) |
| **Test (Total)** | **482** | **482 (100%)** | **2,517** | **5.22** | **23** | **379 (15.1%)** | **1,209 (48.0%)** | **929 (36.9%)** |
|: Surveillance `640×640` | 204 | 204 (100%) | 1,878 | 9.21 | 23 | 271 (14.4%) | 1,043 (55.5%) | 564 (30.0%) |
|: LLVIP Night `1280×1024` | 140 | 140 (100%) | 342 | 2.44 | 8 | 0 (0.0%) | 20 (5.8%) | 322 (94.2%) |
|: CAVIAR Indoor `384×288` | 100 | 100 (100%) | 186 | 1.86 | 4 | 107 (57.5%) | 79 (42.5%) | 0 (0.0%) |
|: Other Surveillance Resolutions | 38 | 38 (100%) | 111 | 2.92 | 14 | 1 (0.9%) | 67 (60.4%) | 43 (38.7%) |
| **Grand Total** | **19,488** | **19,488 (100%)** | **67,685** | **3.47** | **74** | **10,549 (15.6%)** | **26,847 (39.7%)** | **30,289 (44.8%)** |

*(Note: Train and Validation splits also include LLVIP night frames [1,953 train / 482 valid] and CAVIAR indoor frames [1,061 train / 247 valid] alongside `416×416` and `640×640` CCTV/human scenes. 4 exact duplicate label lines across the raw 67,689 annotations (1 in train, 2 in validation, 1 in test) are deduplicated during evaluation.)*

<p align="center">
  <img src="figures/fig1_dataset_stats.png" width="90%" alt="Dataset Statistics">
</p>

---

## 4. Model Architectures & Training Specifications

All retrained models are single-class (`nc = 1`) detectors initialized from official COCO pretrained checkpoints. Parameter counts and GFLOPs below are fused inference values directly extracted from the deployed checkpoints (`file size` in decimal MB).

| Model Architecture | Input Size | Max Det. | Params (M) | GFLOPs | File Size (MB) | Batch Size | Epochs (Best) | Optimizer (LR) | Mosaic |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SSD-MobileNetV2** | `416×416` | 100 | 4.59 | 2.34 | 18.49 | 32 | 109 (-) | Momentum (0.07) |: |
| **YOLOv5n** | `640×640` | 300 | 1.76 | 4.13 | 3.91 | 30 | 60 (-) | SGD (0.01) | 1.0 |
| **YOLOv8n** | `640×640` | 300 | 3.01 | 8.08 | 6.25 | 7 | 60 (60) | Auto (0.01) |: |
| **YOLOv9t** | `640×640` | 300 | 1.97 | 7.60 | 4.65 | 192 | 117 (97) | SGD (0.01) | 1.0 |
| **YOLOv10n** | `640×640` | 300 | 2.27 | 6.59 | 5.77 | 192 | 159 (139) | SGD (0.01) | 1.0 |
| **YOLO11n** | `640×640` | 300 | 2.58 | 6.37 | 5.49 | 192 | 182 (142) | Auto (0.01) | 1.0 |

*(Pretrained `SSD-MobileNetV2` uses `300×300` input, `6.05 M` params, `1.55 GFLOPs`, `24.29 MB`, and `max_det = 10`.)*

---

## 5. Detection Accuracy Results (482 Test Images)

Evaluated uniformly using `pycocotools` (`conf >= 0.001`, YOLO NMS `IoU = 0.70`, `max_det = 300` with COCO `maxDets = 100`; SSD RGB `[-1, 1]` normalization). `Precision`, `Recall`, and `F1-Score` are reported at each model's optimal confidence threshold `τ*`.

| Model | State | `mAP@0.50` [95% CI] | `mAP@0.50:0.95` | `AP_S` | `AP_M` | `AP_L` | Precision | Recall | F1-Score | Optimal `τ*` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv5n** | Pretrained | 0.468 [0.442, 0.493] | 0.235 | 0.034 | 0.195 | 0.370 | 0.615 | 0.423 | 0.501 | 0.141 |
| **YOLOv5n** | Retrained | 0.631 [0.607, 0.657] | 0.327 | 0.081 | 0.296 | 0.466 | 0.765 | 0.536 | 0.630 | 0.197 |
| **YOLOv8n** | Pretrained | 0.537 [0.509, 0.565] | 0.301 | 0.046 | 0.259 | 0.456 | 0.677 | 0.465 | 0.552 | 0.118 |
| **YOLOv8n** | Retrained | 0.690 [0.667, 0.714] | 0.397 | 0.109 | 0.373 | 0.536 | 0.836 | 0.584 | 0.687 | 0.182 |
| **YOLOv9t** | Pretrained | 0.597 [0.571, 0.622] | 0.346 | 0.057 | 0.298 | 0.516 | 0.700 | 0.523 | 0.599 | 0.104 |
| **YOLOv9t** | **Retrained** | **0.721 [0.696, 0.744]** | **0.428** | 0.111 | **0.410** | **0.567** | 0.812 | **0.645** | **0.719** | **0.162** |
| **YOLOv10n** | Pretrained | 0.578 [0.548, 0.607] | 0.328 | 0.050 | 0.285 | 0.491 | 0.740 | 0.485 | 0.586 | 0.121 |
| **YOLOv10n** | Retrained | 0.686 [0.661, 0.712] | 0.405 | **0.127** | 0.370 | 0.557 | **0.836** | 0.588 | 0.690 | 0.199 |
| **YOLO11n** | Pretrained | 0.561 [0.530, 0.590] | 0.320 | 0.047 | 0.261 | 0.493 | 0.703 | 0.482 | 0.571 | 0.151 |
| **YOLO11n** | Retrained | 0.664 [0.638, 0.692] | 0.374 | 0.087 | 0.358 | 0.510 | 0.827 | 0.575 | 0.679 | 0.184 |
| **SSD-MNv2** | Pretrained | 0.275 [0.250, 0.298] | 0.110 | 0.005 | 0.051 | 0.225 | 0.508 | 0.322 | 0.394 | 0.417 |
| **SSD-MNv2** | Retrained | 0.556 [0.528, 0.587] | 0.242 | 0.032 | 0.184 | 0.395 | 0.751 | 0.489 | 0.592 | 0.466 |

*(Supplementary pretrained `YOLOv5nu` achieves `0.572` `mAP@0.50` / `0.319` `mAP@0.50:0.95` and is included in `results/benchmark_results_complete.xlsx`.)*

### Performance Across Surveillance Subsets (`mAP@0.50`: Pretrained → Retrained)

| Model | All 482 Images (Gain) | CCTV `640×640` (204) | LLVIP Night `1280×1024` (140) | CAVIAR Indoor `384×288` (100) | Other Resolutions (38) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLOv5n** | 0.468 → **0.631** (+35.0%) | 0.479 → 0.622 | 0.517 → 0.701 | 0.119 → **0.494** (4.15×) | 0.802 → 0.827 |
| **YOLOv8n** | 0.537 → **0.690** (+28.5%) | 0.555 → 0.691 | 0.581 → 0.728 | 0.183 → **0.550** (3.00×) | 0.814 → 0.794 |
| **YOLOv9t** | 0.597 → **0.721** (+20.7%) | 0.612 → **0.735** | 0.642 → 0.710 | 0.233 → **0.525** (2.25×) | 0.845 → 0.861 |
| **YOLOv10n** | 0.578 → **0.686** (+18.7%) | 0.592 → 0.679 | 0.680 → **0.737** | 0.248 → **0.567** (2.29×) | 0.829 → **0.869** |
| **YOLO11n** | 0.561 → **0.664** (+18.4%) | 0.581 → 0.674 | 0.670 → 0.673 | 0.124 → **0.508** (4.10×) | 0.867 → 0.822 |
| **SSD-MNv2** | 0.275 → **0.556** (+102.1%) | 0.274 → 0.542 | 0.392 → 0.662 | 0.015 → **0.441** (28.6×) | 0.534 → 0.746 |

<p align="center">
  <img src="figures/fig2_pr_curves.png" width="49%" alt="PR Curves">
  <img src="figures/fig3_pretrained_vs_retrained.png" width="49%" alt="Pretrained vs Retrained">
</p>

---

## 6. Statistical Significance (Paired Bootstrap Analysis)

Using 1,000 paired bootstrap resamples over the 482 test images with Bonferroni correction (`α/10 = 0.005` for the 10 pairwise YOLO comparisons):

* **`YOLOv9t` is significantly #1** over every rival: vs. `YOLOv8n` (`Δ = +0.0306`, 95% CI `[+0.0188, +0.0422]`, `p < 0.001`), vs. `YOLOv10n` (`Δ = +0.0352`, `p < 0.001`), vs. `YOLO11n` (`Δ = +0.0571`, `p < 0.001`), vs. `YOLOv5n` (`Δ = +0.0895`, `p < 0.001`), and vs. `SSD-MobileNetV2` (`Δ = +0.1647`, `p < 0.001`).
* **`YOLOv8n` vs. `YOLOv10n`** shows no statistically significant difference in either `mAP@0.50` (`Δ = +0.0046`, `p = 0.400`) or `mAP@0.50:0.95` (`Δ = -0.0082`, `p = 0.092`).
* **All other pairwise differences** among retrained models, as well as all 6 **Retrained vs. Pretrained** improvements, are statistically significant even after Bonferroni correction (`p < 0.001`).

---

## 7. False Positive Error Analysis (`A1 / A2 / B / C`) & Calibration

High-confidence false positives (`τ ≥ 0.50`) on all 482 test images are categorized into four diagnostic buckets:
* **A1 (Duplicate Detection):** Unmatched box overlapping an already-matched person with `IoU ≥ 0.50`.
* **A2 (Localization Mismatch):** Box on a real person with `0.30 ≤ IoU < 0.50` (typically full-body prediction vs. upper-body ground truth).
* **B (Containment Error):** `IoU < 0.30` with ≥50% containment inside/around a ground-truth person.
* **C (Background / Unlabeled Person):** Box with no substantial overlap with any labeled person.

| Retrained Model | Total FP (`τ≥0.50`) | A1 Duplicate | A2 Localization | B Containment | C Background | C Share (%) | A2 Median Area Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv5n** | 41 | 9 | 19 | 3 | 10 | 24.4% | 2.20 |
| **YOLOv8n** | **39** | 6 | 25 | 1 | 7 | 18.0% | 1.60 |
| **YOLOv9t** | 54 | 5 | 32 | 5 | 12 | 22.2% | 2.18 |
| **YOLOv10n** | 54 | 16 | 27 | 5 | **6** | **11.1%** | 1.94 |
| **YOLO11n** | 66 | 6 | 35 | 4 | 21 | 31.8% | 2.18 |
| **SSD-MobileNetV2** | 282 | 27 | 158 | 44 | 53 | 18.8% | 1.20 |

Visual inspection of all Category-C boxes (`samples/error_analysis/`) confirms that remaining high-confidence FPs stem primarily from two sources: (1) genuinely unlabeled or frame-edge-cropped real humans missed during annotation, and (2) static recurring background fixtures across sequential frames from fixed CCTV cameras (e.g., a reception kiosk or street bollard), which can be easily filtered during deployment via temporal tracking or static background masking.

<p align="center">
  <img src="figures/fig4_f1_confidence.png" width="49%" alt="F1 Confidence">
  <img src="figures/fig5_fp_analysis.png" width="49%" alt="FP Breakdown">
</p>

---

## 8. Edge Hardware Inference Speed Benchmarks

End-to-end frame-by-frame throughput (**preprocessing + inference + NMS**, `batch_size = 1`, 10 warm-up frames excluded) measured on a ~1-minute surveillance video across 10 deployment formats (`*` denotes GPU execution on Jetson Nano; all other values ran on CPU).

| Hardware | Model (Retrained) | PT | ONNX | OpenVINO | TensorRT | NCNN | MNN | SavedModel | GraphDef | TorchScript | TFLite |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Jetson Nano 2GB** | SSD-MNv2 |: | 1.43 | 1.66 |: |: |: |: | 2.97 |: | 2.87 |
| **Jetson Nano 2GB** | YOLOv5n | 9.30* | 10.10* | 3.30 | **14.20*** |: |: | 2.70 |: | 8.30* | 1.60 |
| **Jetson Nano 2GB** | YOLOv8n | 5.68* | 6.79* | 2.57 | 14.11* | 3.71 | 1.72 | 1.53 | 1.51 | 4.76* | 0.96 |
| **Jetson Nano 2GB** | YOLOv9t | 4.42* | 6.29* | 1.69 | 12.78* | 2.83 | 1.58 | 1.28 | 1.28 | 3.47* | 0.92 |
| **Jetson Nano 2GB** | YOLOv10n | 6.84* | 2.14 | 3.18 | Failed | Failed | 1.89 | 1.53 | 1.54 | 5.46* | 1.03 |
| **Jetson Nano 2GB** | YOLO11n | 6.96* | 6.29* | 1.90 | 13.97* | 3.24 | 1.70 | 1.56 | 1.56 | 5.71* | 1.08 |
| **Raspberry Pi 4B** | SSD-MNv2 |: | 1.61 | 1.72 |: |: |: |: | **3.77** |: | 3.47 |
| **Raspberry Pi 4B** | YOLOv5n | 1.66 | 1.92 | 2.34 |: |: |: | 2.80 |: | 2.00 | 1.80 |
| **Raspberry Pi 4B** | YOLOv8n | 1.83 | 2.16 | 3.16 |: | 2.77 | 2.09 | 1.78 | 1.78 | 1.39 | 1.06 |
| **Raspberry Pi 4B** | YOLOv9t | 1.27 | 1.89 | 2.47 |: | 2.29 | 2.08 | 1.38 | 1.43 | 1.05 | 1.06 |
| **Raspberry Pi 4B** | YOLOv10n | 1.61 | 2.17 | **3.18** |: | Failed | 2.17 | 1.63 | 1.69 | 1.28 | 1.14 |
| **Raspberry Pi 4B** | YOLO11n | 1.56 | 2.23 | 3.05 |: | 2.69 | 2.15 | 1.72 | 1.74 | 1.24 | 1.21 |

* **TensorRT FP16 Compatibility Note:** `YOLOv10n` exports ONNX with `Opset 17`, which exceeds the `Opset 13` ceiling of JetPack 4.6's `TensorRT 8.0` ONNX parser (and NCNN lacks its `TopK` operator). It still runs on GPU via PyTorch (`6.84 FPS`).
* **TensorFlow / TFLite Note:** Under our JetPack 4.6 configuration, standard TF/TFLite builds executed on CPU rather than CUDA GPU; hence `SSD-MobileNetV2` FPS on Jetson Nano reflects CPU execution and is not directly comparable against GPU-accelerated TensorRT YOLO numbers.

<p align="center">
  <img src="figures/fig7_speed_accuracy_pareto.png" width="49%" alt="Speed-Accuracy Pareto">
  <img src="figures/fig8_fps_heatmap.png" width="49%" alt="FPS Heatmap">
</p>

---

## 9. Qualitative Surveillance Comparisons

<p align="center">
  <img src="figures/fig9_qualitative_comparison.png" width="95%" alt="Qualitative Surveillance Comparison">
</p>

Additional scenarios are included in `samples/`:
* `samples/sample1_cctv_surveillance.png`: Overhead railway corridor CCTV (`640×640`, 8 pedestrians)
* `samples/sample2_night_llvip.png`: Low-light street surveillance (`LLVIP 1280×1024`)
* `samples/sample3_indoor_caviar.png`: Wide-angle indoor overhead lobby (`CAVIAR 384×288`)
* `samples/sample4_crowded_scene.png`: Dense 23-person indoor scene (`640×640`)
* `samples/error_analysis/`: Visual Category-C FP audit grids for `YOLOv9t` and `YOLOv8n`

---

## 10. Comprehensive Excel Workbook (`results/benchmark_results_complete.xlsx`)

The workbook contains **12 formatted tabs** covering every computed number:
1. `Summary_Overview`: Side-by-side pretrained vs. retrained gains & peak edge speeds
2. `Accuracy_Metrics`: All 13 checkpoints (`mAP`, 95% CIs, `AP_S/M/L`, `AP50_S/M/L`, `AR`, optimal & fixed thresholds)
3. `Resolution_Breakdown`: Performance across All 482, CCTV 640×640, LLVIP Night, CAVIAR Indoor, and Other
4. `Detection_Outcomes`: Exact `TP`, `FP`, `FN`, Precision, Recall, F1, and `FP/image` at `τ = 0.25`, `τ*`, and `τ = 0.50`
5. `FP_Error_Taxonomy`: Full `A1`, `A2`, `B`, `C` breakdowns at `τ = 0.50` and `τ = 0.25`
6. `Bootstrap_Tests`: All 15 retrained pairs + 6 pretrained-vs-retrained paired bootstrap tests with Bonferroni flags
7. `Model_Specs`: Exact parameters, GFLOPs, decimal MB / binary MiB sizes, and training settings
8. `Dataset_Statistics`: Train/Val/Test + test subset counts, crowd statistics, and scale distributions
9. `Speed_Benchmarks`: Complete 10-format FPS records on Jetson Nano 2GB & Raspberry Pi 4B
10. `Threshold_Sweep_F1`: Full confidence sweep (`0.01–0.95`) for all 12 primary checkpoints
11. `Top16_FP_Audit`: Coordinates, confidences, and image IDs for top Category-C false positives
12. `Per_Image_Summary`: Per-image `TP/FP/FN` across all 482 test images

---

## 11. Step-by-Step Reproducibility Guide

```bash
git clone https://github.com/bruh-404/edge-human-detection-benchmark.git
cd edge-human-detection-benchmark
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

1. **Download & Extract Dataset:** Download `surveillance_human_detection_dataset.zip` from [Releases `v1.0.0`](https://github.com/bruh-404/edge-human-detection-benchmark/releases/tag/v1.0.0) and unpack into `dataset/` so `dataset/images/{train,valid,test}` and `dataset/labels/{train,valid,test}` exist.
2. **Run Full Evaluation & Rebuild Excel/CSV Tables:**
   ```bash
   python scripts/evaluate_all_models.py
   ```
   *(Pass `--reuse-predictions` to instantly recompute statistics and Excel from cached `results/predictions/*.json`.)*
3. **Regenerate All 300 DPI Figures & Qualitative Audits:**
   ```bash
   python scripts/run_all_plots.py
   ```
4. **Run Edge Hardware Speed Benchmark:**
   ```bash
   python scripts/benchmark_inference_speed.py --mode benchmark --weight weights/retrained/yolov9t_retrained.pt --source /path/to/video.mp4 --device 0
   ```

---

## 12. Production Edge Deployment Service (`edge-guard`)

To bridge the gap between academic benchmarking and field deployment on legacy CCTV infrastructure, this repository includes **`deploy/`**, a modular, power-resilient edge service that runs on **Ubuntu, Debian, Raspberry Pi OS, and NVIDIA Jetson Linux**.

* **Every Feature Toggleable:** Independently enable or disable human-only event recording (`event_only` with RAM pre/post-event buffer) vs. `continuous` recording, disk auto-retention, multi-frame temporal confirmation, motion gate, ROI polygon zone, active schedule, privacy masks, Telegram/Webhook/MQTT/GPIO relay alerts, CSV/SQLite logging, RTSP auto-reconnect, and an optional local LAN web dashboard.
* **Plug-in Custom / Future Weights:** Supports `.pt`, `.engine` (TensorRT FP16), `OpenVINO` (`*_openvino_model` / `.xml`), `.onnx`, `.tflite`, `.torchscript`, and `NCNN` with automatic backend detection (`backend: auto`).
* **Power-Loss Recovery:** Managed via `systemd` (`Restart=always`) with exponential-backoff RTSP reconnection after power or network outages.

### One-Click Installation (Linux / Ubuntu / Debian / Raspberry Pi OS / Jetson)

```bash
sudo bash -c "$(curl -Ls https://raw.githubusercontent.com/bruh-404/edge-human-detection-benchmark/main/deploy/install.sh)"
```

After installation, manage the service, switch models, and toggle any feature ON/OFF from the interactive terminal menu:

```bash
sudo edge-guard
```

### Manual Installation Summary

```bash
sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip git curl ffmpeg libglib2.0-0 libgl1
git clone https://github.com/bruh-404/edge-human-detection-benchmark.git && cd edge-human-detection-benchmark/deploy
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-deploy.txt
python3 service.py --config config.yaml
```

### Complete Technician Deployment Manuals (Zero-to-Hero Guides)

Full step-by-step hardware wiring, DVR/NVR RTSP setup, GPIO relay pinout, manual setup, TensorRT/OpenVINO export commands, `config.yaml` reference, and field troubleshooting are documented in our trilingual technician manuals:

* **English:** [PDF Manual](docs/Edge_Guard_Technician_Manual_EN.pdf) | [Word DOCX](docs/Edge_Guard_Technician_Manual_EN.docx)
* **Persian (فارسی):** [PDF Manual](docs/Edge_Guard_Technician_Manual_FA.pdf) | [Word DOCX](docs/Edge_Guard_Technician_Manual_FA.docx)
* **Deutsch (German):** [PDF Manual](docs/Edge_Guard_Technician_Manual_DE.pdf) | [Word DOCX](docs/Edge_Guard_Technician_Manual_DE.docx)

---

## 13. Citation & License

If you use this dataset, trained weights, or benchmark results in your research, please cite:

```bibtex
@misc{rezaeinour2026edgehumandetection,
  author       = {Saeed Rezaei Nour and Amirhossein Eslami and Reza Afrouzian},
  title        = {Comparative Performance Evaluation of YOLOv5--v11 and SSD-MobileNetV2 Architectures on Edge Hardware for Real-Time Human Detection in Smart Surveillance Systems},
  year         = {2026},
  howpublished = {\url{https://github.com/bruh-404/edge-human-detection-benchmark}}
}
```

Released under the [GNU General Public License v3.0](LICENSE).
