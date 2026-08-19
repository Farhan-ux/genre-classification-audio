# 🎵 Song Genre Classification from Audio Features

> Classifying music into 10 genres using MFCCs, spectral features, chroma, and rhythm — all wrapped in a dark-theme visual experience.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Dark%20Theme-11557C?style=for-the-badge&logo=matplotlib&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-00ff88?style=for-the-badge)

---

## 🎶 Genres

| 🎸 Blues | 🎻 Classical | 🤠 Country | 🕺 Disco | 🎤 Hip-Hop |
|----------|-------------|-----------|----------|------------|
| 🎷 Jazz | 🎸 Metal | 🎹 Pop | 🎵 Reggae | 🥁 Rock |

## 📊 Project Architecture

```
genre-classification-audio/
├── models/
│   ├── __init__.py
│   ├── classifiers.py          # 6 classifiers with cross-validation
│   └── feature_extractor.py     # Synthetic GTZAN-style data generation
├── utils/
│   ├── __init__.py
│   ├── viz.py                  # Dark-theme visualisation helpers
│   └── metrics.py              # Per-class F1, normalised CM, similarity
├── data/
│   └── gtzan_features.csv       # 1000 records × 33 features
├── plots/                       # 14 dark-theme visualisations
├── results/
│   └── classification_results.json
├── main.py                      # Entry point
├── config.py                    # All hyperparameters & constants
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## 🔬 Features (33 per track)

| Group | Features |
|-------|----------|
| **MFCC** (13) | `mfcc_1` – `mfcc_13` |
| **Spectral** (5) | centroid, bandwidth, rolloff, contrast, flatness |
| **Chroma** (12) | `chroma_1` – `chroma_12` |
| **Rhythm** (3) | tempo, zero_crossing_rate, rms_energy |

## 🤖 Models

| Model | Type |
|-------|------|
| Logistic Regression | Linear |
| Random Forest | Ensemble (bagging) |
| Gradient Boosting | Ensemble (boosting) |
| SVM (RBF) | Kernel method |
| KNN | Instance-based |
| MLP | Neural network |

All models use 5-fold stratified cross-validation with `StandardScaler` pipelines.

## 📈 14 Visualisations (Dark Theme)

| # | File | Description |
|---|------|-------------|
| 01 | `01_genre_pca_3d.png` | 3-D PCA scatter of genre clusters |
| 02 | `02_mfcc_heatmap.png` | Average MFCC heatmap per genre |
| 03 | `03_genre_feature_radar.png` | Radar: Classical vs Metal vs Jazz |
| 04 | `04_tempo_distribution.png` | Violin plots of tempo by genre |
| 05 | `05_spectral_analysis.png` | Spectral feature box plots |
| 06 | `06_feature_network.png` | Feature correlation network (networkx) |
| 07 | `07_tsne_clusters.png` | t-SNE genre clusters |
| 08 | `08_model_accuracy.png` | Horizontal bar: CV vs test accuracy |
| 09 | `09_confusion_best.png` | Best-model confusion matrix |
| 10 | `10_per_class_f1.png` | Per-class F1 scores |
| 11 | `11_feature_importance.png` | Top-20 Random Forest feature importance |
| 12 | `12_learning_curves.png` | Learning curves for top 3 models |
| 13 | `13_genre_similarity.png` | Inter-genre cosine similarity matrix |
| 14 | `14_dashboard.png` | Final overview dashboard |

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python main.py
```

## 📄 License

MIT © 2024 Farhan Ch
