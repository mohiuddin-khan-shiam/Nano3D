# Nano3D: An Explainable Ultra-Lightweight Deep Learning Model for Surveillance Video Anomaly Detection

Official source code, reproducible experiment notebooks, explainability audit scripts, and benchmark results for the manuscript:

> **Nano3D: An Explainable Ultra-Lightweight Deep Learning Model for Surveillance Video Anomaly Detection**  
> S. M. Mohiuddin Khan Shiam, Azwad Aziz, Md Tanzim Reza, Amitabha Chakrabarty, and Md. Golam Rabiul Alam  
> Department of Computer Science and Engineering, BRAC University, Dhaka 1212, Bangladesh

---

## Key Highlights

- **VAD-Binary Benchmark:** A unified, class-balanced surveillance video anomaly detection (VAD) dataset of **4,534 clips** (2,267 Normal / 2,267 Anomaly) curated from five public datasets (UCF-Crime, XD-Violence, RWF-2000, UBI-Fights, and SCVD).
- **Controlled 19-Architecture Benchmark:** Systematic evaluation of 16 baseline architectures spanning six architectural families alongside three proposed **Nano3D** variants across four augmentation regimes (*No Augmentation*, *CutMix*, *MixUp*, and *Temporally Consistent Augmentation*).
- **Ultra-Lightweight Edge Viability:**
  - **Nano3D (Ours):** **486 K** parameters (**1.86 MB**), highest overall VAD-Binary accuracy (**90.9%**) and AUC (**0.954**), and #1 from-scratch 5-dataset mean generalization (**0.876** mean AUC).
  - **Nano3D-Edge (Ours):** **16 K** parameters (**0.06 MB / 61 KB** FP32, fitting directly inside microcontroller SRAM cache), achieving **90.0%** accuracy and **0.948** AUC on VAD-Binary under CutMix, and Pareto-dominating SlowFast across both parameter footprint (8.6x smaller) and predictive accuracy.
  - **Nano3D-Turbo (Ours):** **197 K** parameters (**0.75 MB**), fastest overall inference (**5.28 ms/clip**, **189.55 samples/s**), and #1 AUC (**0.965**) across all 19 models on SCVD.
- **Five-Perspective Explainability Audit:** 3D Grad-CAM, 3D Score-CAM, causal erase-and-test perturbation, temporal confidence trajectories, and UMAP latent-space projections.

---

## Main Results Summary

### 1. Unified VAD-Binary Benchmark (RTX 4070 Ti SUPER, Batch Size = 4)

| Model | Params | FP32 Size | Best Acc | Best AUC | Best Latency (ms) | Throughput (samples/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| C3D (Modernized) | 28.19 M | 107.54 MB | 90.0% | 0.952 | 11.74 | 85.18 |
| X3D-M | 1.75 M | 6.67 MB | 88.7% | 0.946 | 12.17 | 82.17 |
| SlowFast (Micro) | 138 K | 0.53 MB | 88.5% | 0.945 | 5.47 | 182.96 |
| **Nano3D (Ours)** | 486 K | 1.86 MB | **90.9%** | **0.954** | 6.89 | 145.18 |
| **Nano3D-Edge (Ours)** | **16 K** | **0.06 MB** | 90.0% | 0.948 | 6.82 | 146.53 |
| **Nano3D-Turbo (Ours)** | 197 K | 0.75 MB | 87.8% | 0.933 | **5.28** | **189.55** |

### 2. Per-Dataset Generalization Across Five Constituent Benchmarks (No Augmentation, Clip-Level Binary)

Full verified logs are stored in [`results/per_dataset_summary_noaug.csv`](results/per_dataset_summary_noaug.csv).

| Model | SCVD (Acc / AUC) | UBI-Fights (Acc / AUC) | RWF-2000 (Acc / AUC) | UCF-Crime (Acc / AUC) | XD-Violence (Acc / AUC) | Mean Acc / AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNeXt3D | 0.792 / 0.892 | **0.940** / 0.932 | 0.705 / 0.788 | 0.755 / 0.838 | 0.702 / 0.695 | 0.779 / 0.829 |
| EffNet3D | 0.833 / 0.913 | 0.910 / 0.907 | 0.705 / 0.799 | 0.713 / 0.790 | 0.708 / 0.776 | 0.774 / 0.837 |
| SlowFast | 0.750 / 0.849 | 0.910 / 0.934 | 0.785 / 0.839 | 0.793 / 0.886 | 0.684 / 0.733 | 0.784 / 0.848 |
| CNN-Trans | **0.875** / 0.920 | 0.920 / 0.868 | 0.685 / 0.746 | **0.856** / **0.918** | 0.687 / 0.741 | 0.805 / 0.839 |
| MobileNet-LSTM* | 0.833 / 0.932 | 0.930 / 0.893 | **0.795** / 0.839 | **0.856** / 0.916 | **0.819** / **0.866** | **0.847** / **0.889** |
| **Nano3D (Ours)** | 0.792 / 0.872 | 0.910 / 0.946 | 0.790 / **0.868** | 0.803 / 0.885 | 0.783 / 0.808 | 0.816 / 0.876 |
| **Nano3D-Edge (Ours)** | 0.833 / 0.889 | **0.940** / **0.961** | 0.760 / 0.840 | 0.777 / 0.874 | 0.651 / 0.701 | 0.792 / 0.853 |
| **Nano3D-Turbo (Ours)** | **0.875** / **0.965** | 0.930 / 0.943 | 0.735 / 0.782 | 0.793 / 0.872 | 0.645 / 0.686 | 0.795 / 0.850 |

*\*ImageNet-pretrained 2D backbone (3.86 M parameters); all other models were trained from scratch.*

---

## Repository Structure

```text
Nano3D/
├── README.md
├── LICENSE
├── requirements.txt
├── dataset/
│   ├── README.md                                     # Kaggle links & VAD-Binary documentation
│   └── create_vad_binary.ipynb                       # Binary curation, deduplication & balancing pipeline
├── experiments/
│   ├── vad_binary/                                   # Primary 19-model VAD-Binary experiments (4 regimes + XAI)
│   │   ├── 01_no_augmentation.ipynb
│   │   ├── 02_cutmix.ipynb                           # Includes recovered TL_ResNet50_Attention (AUC 0.8812)
│   │   ├── 03_mixup.ipynb
│   │   ├── 04_temporally_consistent.ipynb
│   │   └── 05_explainability_xai.ipynb
│   └── per_dataset_generalization/                   # Individual-dataset dual-GPU Kaggle & Colab notebooks
│       ├── build_dual_gpu_selective.py
│       ├── 01_kaggle_scvd_19models_noaug.ipynb
│       ├── 02a_kaggle_ubi_fights_baselines_noaug.ipynb
│       ├── 02b_kaggle_ubi_fights_nano3d_noaug.ipynb
│       ├── 03_kaggle_rwf_2000_noaug.ipynb
│       ├── 04_kaggle_ucf_crime_noaug.ipynb
│       ├── 05_kaggle_xd_violence_noaug.ipynb
│       └── colab_individual_datasets_noaug.ipynb
└── results/                                          # Verified per-dataset generalization CSV outputs
    ├── per_dataset_summary_noaug.csv
    ├── scvd_19models_noaug.csv
    ├── ubi_fights_18models_noaug.csv
    ├── rwf_2000_noaug.csv
    ├── ucf_crime_noaug.csv
    └── xd_violence_noaug.csv
```

---

## Reproducibility

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the preprocessed datasets from Kaggle (links in [`dataset/README.md`](dataset/README.md)).
3. Run the primary VAD-Binary notebooks in `experiments/vad_binary/` or the per-dataset generalization notebooks in `experiments/per_dataset_generalization/` (all notebooks enforce `SEED = 42`, `16 x 224 x 224 x 3` clip tensors, and `BATCH_SIZE = 4`).

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
