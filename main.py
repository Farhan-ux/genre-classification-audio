"""
main.py - Entry point: generate data, train models, evaluate, plot.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import config as cfg
from models.feature_extractor import generate_synthetic_data
from models.classifiers import build_classifiers, train_and_evaluate, get_learning_curves
from utils.viz import apply_dark_theme, save_fig
from utils.metrics import per_class_f1, normalized_confusion_matrix, genre_similarity

# ── Setup ────────────────────────────────────────────────────────────────────
apply_dark_theme()
os.makedirs(cfg.PLOTS_DIR, exist_ok=True)
os.makedirs(cfg.RESULTS_DIR, exist_ok=True)


def load_or_generate_data() -> pd.DataFrame:
    """Load CSV if it exists, else generate and save."""
    if os.path.exists(cfg.DATA_PATH):
        print(f"[data] Loading {cfg.DATA_PATH}")
        return pd.read_csv(cfg.DATA_PATH)
    print("[data] Generating synthetic GTZAN-style features …")
    df = generate_synthetic_data()
    os.makedirs(cfg.DATA_DIR, exist_ok=True)
    df.to_csv(cfg.DATA_PATH, index=False)
    print(f"[data] Saved {len(df)} records → {cfg.DATA_PATH}")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 14 PLOTS
# ═══════════════════════════════════════════════════════════════════════════

def plot_01_pca_3d(X_pca, y):
    """3-D PCA scatter."""
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(cfg.AXES_BG)
    for genre in cfg.GENRES:
        mask = y == genre
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
            c=cfg.GENRE_COLOR_MAP[genre], label=genre, s=18, alpha=0.7, edgecolors="none",
        )
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
    ax.set_title("3-D PCA  ·  Genre Clusters", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="upper left", fontsize=7, framealpha=0.5, ncol=2)
    fig.patch.set_facecolor(cfg.PLOT_BG)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    save_fig(fig, "01_genre_pca_3d.png")


def plot_02_mfcc_heatmap(df):
    """Average MFCC per genre heatmap."""
    mfcc_means = df.groupby("genre")[cfg.MFCC_COLS].mean()
    fig, ax = plt.subplots(figsize=(14, 7), constrained_layout=True)
    sns.heatmap(mfcc_means, cmap="magma", ax=ax, annot=True, fmt=".1f",
                linewidths=0.5, linecolor=cfg.GRID_COLOR,
                cbar_kws={"label": "Mean coefficient value"})
    ax.set_title("Average MFCC Coefficients per Genre", fontsize=14, fontweight="bold")
    ax.set_xlabel("MFCC Coefficient")
    ax.set_ylabel("Genre")
    save_fig(fig, "02_mfcc_heatmap.png")


def plot_03_radar(df):
    """Radar chart comparing 3 genres."""
    selected = ["classical", "metal", "jazz"]
    # Use first 6 MFCCs + 3 spectral + tempo + rms for radar
    radar_features = cfg.MFCC_COLS[:6] + ["spectral_centroid", "spectral_contrast", "tempo", "rms_energy"]
    n = len(radar_features)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True), constrained_layout=True)
    for genre in selected:
        vals = df[df["genre"] == genre][radar_features].mean().values.tolist()
        # Normalise each feature across the 3 genres for comparability
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=2, label=genre.title(),
                color=cfg.GENRE_COLOR_MAP[genre])
        ax.fill(angles, vals, alpha=0.15, color=cfg.GENRE_COLOR_MAP[genre])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f.replace("_", " ").title() for f in radar_features], fontsize=8)
    ax.set_title("Genre Feature Radar  ·  Classical vs Metal vs Jazz",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), framealpha=0.6)
    save_fig(fig, "03_genre_feature_radar.png")


def plot_04_tempo_violin(df):
    """Violin plots of tempo by genre."""
    order = cfg.GENRES
    fig, ax = plt.subplots(figsize=(14, 7), constrained_layout=True)
    palette = [cfg.GENRE_COLOR_MAP[g] for g in order]
    sns.violinplot(data=df, x="genre", y="tempo", order=order,
                   hue="genre", palette=palette, ax=ax, inner="box", alpha=0.8, legend=False)
    ax.set_title("Tempo Distribution by Genre", fontsize=14, fontweight="bold")
    ax.set_xlabel("Genre")
    ax.set_ylabel("Tempo (BPM)")
    ax.tick_params(axis="x", rotation=35)
    save_fig(fig, "04_tempo_distribution.png")


def plot_05_spectral_box(df):
    """Spectral feature box plots."""
    fig, axes = plt.subplots(1, len(cfg.SPECTRAL_COLS), figsize=(20, 7), constrained_layout=True)
    for ax, feat in zip(axes, cfg.SPECTRAL_COLS):
        data = [df[df["genre"] == g][feat].values for g in cfg.GENRES]
        bp = ax.boxplot(data, patch_artist=True, tick_labels=cfg.GENRES, widths=0.6)
        for patch, color in zip(bp["boxes"], cfg.COLOR_PALETTE):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(feat.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.grid(True, axis="y", alpha=0.2)
    fig.suptitle("Spectral Feature Distribution by Genre", fontsize=14, fontweight="bold", y=1.02)
    save_fig(fig, "05_spectral_analysis.png")


def plot_06_feature_network(X_df):
    """Feature correlation as a network graph (networkx)."""
    corr = X_df.corr().abs()
    # Keep edges where |corr| > 0.5
    G = nx.Graph()
    for col in X_df.columns:
        G.add_node(col)
    for i, c1 in enumerate(X_df.columns):
        for j, c2 in enumerate(X_df.columns):
            if i < j and corr.loc[c1, c2] > 0.5:
                G.add_edge(c1, c2, weight=round(corr.loc[c1, c2], 2))

    fig, ax = plt.subplots(figsize=(14, 14), constrained_layout=True)
    pos = nx.spring_layout(G, seed=cfg.RANDOM_SEED, k=0.9)
    edges = G.edges(data=True)
    weights = [e[2]["weight"] for e in edges]
    nx.draw_networkx_nodes(G, pos, node_size=200, node_color="#4ecdc4", alpha=0.85, ax=ax)
    nx.draw_networkx_edges(G, pos, width=weights, alpha=0.4,
                           edge_color="#ffe66d", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=6, ax=ax)
    ax.set_title("Feature Correlation Network  (|r| > 0.5)", fontsize=14, fontweight="bold")
    ax.axis("off")
    save_fig(fig, "06_feature_network.png")


def plot_07_tsne(X, y):
    """t-SNE genre clusters."""
    tsne = TSNE(n_components=2, perplexity=30, random_state=cfg.RANDOM_SEED, init="pca")
    X_tsne = tsne.fit_transform(X)
    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
    for genre in cfg.GENRES:
        mask = y == genre
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                   c=cfg.GENRE_COLOR_MAP[genre], label=genre, s=20, alpha=0.7, edgecolors="none")
    ax.set_title("t-SNE  ·  Genre Clusters", fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.legend(fontsize=7, framealpha=0.4, ncol=2, loc="best")
    save_fig(fig, "07_tsne_clusters.png")


def plot_08_model_accuracy(results):
    """Horizontal bar of model accuracies."""
    names = [r["name"] for r in results]
    cv_means = [r["cv_mean"] for r in results]
    cv_stds = [r["cv_std"] for r in results]
    test_accs = [r["test_accuracy"] for r in results]

    # Sort by CV mean
    sorted_idx = np.argsort(cv_means)
    names = [names[i] for i in sorted_idx]
    cv_means = [cv_means[i] for i in sorted_idx]
    cv_stds = [cv_stds[i] for i in sorted_idx]
    test_accs = [test_accs[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    y_pos = np.arange(len(names))
    bars_cv = ax.barh(y_pos + 0.15, cv_means, 0.3, xerr=cv_stds,
                      label="CV Mean ± std", color="#4ecdc4", alpha=0.85, capsize=3)
    bars_test = ax.barh(y_pos - 0.15, test_accs, 0.3,
                        label="Test Accuracy", color="#ff6b6b", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel("Accuracy")
    ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.5)
    ax.set_xlim(0, 1.05)
    save_fig(fig, "08_model_accuracy.png")


def plot_09_confusion_best(results):
    """Best-model confusion matrix."""
    best = max(results, key=lambda r: r["cv_mean"])
    cm = normalized_confusion_matrix(best["y_test"], best["y_pred"], labels=cfg.GENRES)
    fig, ax = plt.subplots(figsize=(10, 9), constrained_layout=True)
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="magma", ax=ax,
                xticklabels=cfg.GENRES, yticklabels=cfg.GENRES,
                linewidths=0.5, linecolor=cfg.GRID_COLOR,
                cbar_kws={"label": "Row-normalised rate"})
    ax.set_title(f"Confusion Matrix  ·  {best['name']}  (CV {best['cv_mean']:.3f})",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.tick_params(axis="x", rotation=40, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    save_fig(fig, "09_confusion_best.png")


def plot_10_per_class_f1(results):
    """Per-class F1 heatmap for best model."""
    best = max(results, key=lambda r: r["cv_mean"])
    f1 = per_class_f1(best["y_test"], best["y_pred"], labels=cfg.GENRES)
    df_f1 = f1.to_frame("F1 Score")
    fig, ax = plt.subplots(figsize=(8, 10), constrained_layout=True)
    colors = [cfg.GENRE_COLOR_MAP[g] for g in df_f1.index]
    bars = ax.barh(df_f1.index, df_f1["F1 Score"], color=colors, alpha=0.85, edgecolor="none")
    for bar, val in zip(bars, df_f1["F1 Score"]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_title(f"Per-Class F1  ·  {best['name']}", fontsize=14, fontweight="bold")
    ax.set_xlabel("F1 Score")
    ax.axvline(0.9, color="#ffe66d", ls="--", alpha=0.4, label="0.9 threshold")
    ax.legend(loc="lower right", framealpha=0.4)
    save_fig(fig, "10_per_class_f1.png")


def plot_11_feature_importance(results, X_df):
    """Top-20 feature importance from Random Forest."""
    rf_result = next(r for r in results if r["name"] == "Random Forest")
    clf = rf_result["model"]["clf"]
    importances = pd.Series(clf.feature_importances_, index=X_df.columns)
    top20 = importances.sort_values(ascending=True).tail(20)
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    colors = ["#4ecdc4" if v > top20.median() else "#a855f7" for v in top20]
    ax.barh(top20.index, top20.values, color=colors, alpha=0.85, edgecolor="none")
    ax.set_title("Top-20 Feature Importance  ·  Random Forest", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    save_fig(fig, "11_feature_importance.png")


def plot_12_learning_curves(results):
    """Learning curves for top-3 models."""
    top3 = sorted(results, key=lambda r: r["cv_mean"], reverse=True)[:3]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    for ax, r in zip(axes, top3):
        name, sizes, train, val = get_learning_curves(r["model"], r["X_train"], r["y_train"], r["name"])
        ax.plot(sizes, train.mean(axis=1), "o-", color="#00ff88", label="Train", alpha=0.85)
        ax.fill_between(sizes, train.mean(axis=1) - train.std(axis=1),
                        train.mean(axis=1) + train.std(axis=1), alpha=0.15, color="#00ff88")
        ax.plot(sizes, val.mean(axis=1), "o-", color="#ff6b6b", label="Validation", alpha=0.85)
        ax.fill_between(sizes, val.mean(axis=1) - val.std(axis=1),
                        val.mean(axis=1) + val.std(axis=1), alpha=0.15, color="#ff6b6b")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Samples")
        ax.set_ylabel("Accuracy")
        ax.legend(framealpha=0.4)
        ax.grid(True, alpha=0.15)
    fig.suptitle("Learning Curves  ·  Top 3 Models", fontsize=14, fontweight="bold", y=1.02)
    save_fig(fig, "12_learning_curves.png")


def plot_13_genre_similarity(X, y):
    """Genre similarity matrix (cosine)."""
    sim = genre_similarity(X, y, labels=cfg.GENRES)
    fig, ax = plt.subplots(figsize=(10, 9), constrained_layout=True)
    sns.heatmap(sim, annot=True, fmt=".2f", cmap="viridis", ax=ax,
                linewidths=0.5, linecolor=cfg.GRID_COLOR,
                cbar_kws={"label": "Cosine Similarity"})
    ax.set_title("Genre Similarity Matrix  ·  Cosine of Mean Features",
                 fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=40, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)
    save_fig(fig, "13_genre_similarity.png")


def plot_14_dashboard(results, df):
    """Final dashboard: mini-versions of key plots."""
    best = max(results, key=lambda r: r["cv_mean"])

    fig = plt.figure(figsize=(22, 16), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.35)

    # (0,0) - genre counts
    ax0 = fig.add_subplot(gs[0, 0])
    genre_counts = df["genre"].value_counts().reindex(cfg.GENRES)
    ax0.bar(genre_counts.index, genre_counts.values, color=cfg.COLOR_PALETTE, alpha=0.85)
    ax0.set_title("Tracks per Genre", fontsize=11, fontweight="bold")
    ax0.tick_params(axis="x", rotation=45, labelsize=7)

    # (0,1) - model accuracy
    ax1 = fig.add_subplot(gs[0, 1])
    names = [r["name"] for r in results]
    accs = [r["cv_mean"] for r in results]
    ax1.barh(names, accs, color=cfg.COLOR_PALETTE[:len(names)], alpha=0.85)
    ax1.set_xlim(0, 1.05)
    ax1.set_title("Model CV Accuracy", fontsize=11, fontweight="bold")
    ax1.tick_params(labelsize=8)

    # (0,2) - tempo distribution
    ax2 = fig.add_subplot(gs[0, 2])
    for g in cfg.GENRES:
        ax2.hist(df[df["genre"] == g]["tempo"], bins=15, alpha=0.5,
                 color=cfg.GENRE_COLOR_MAP[g], label=g)
    ax2.set_title("Tempo Overlap", fontsize=11, fontweight="bold")
    ax2.set_xlabel("BPM", fontsize=8)
    ax2.legend(fontsize=5, ncol=2, framealpha=0.3)

    # (0,3) - RMS distribution
    ax3 = fig.add_subplot(gs[0, 3])
    for g in cfg.GENRES:
        ax3.hist(df[df["genre"] == g]["rms_energy"], bins=15, alpha=0.5,
                 color=cfg.GENRE_COLOR_MAP[g], label=g)
    ax3.set_title("RMS Energy Overlap", fontsize=11, fontweight="bold")
    ax3.set_xlabel("RMS", fontsize=8)

    # (1,0:2) - confusion matrix
    ax4 = fig.add_subplot(gs[1, :2])
    cm = normalized_confusion_matrix(best["y_test"], best["y_pred"], labels=cfg.GENRES)
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="magma", ax=ax4,
                xticklabels=cfg.GENRES, yticklabels=cfg.GENRES,
                linewidths=0.3, linecolor=cfg.GRID_COLOR, cbar_kws={"shrink": 0.6})
    ax4.set_title(f"Best: {best['name']}  (CV {best['cv_mean']:.3f})",
                  fontsize=11, fontweight="bold")
    ax4.tick_params(labelsize=7)

    # (1,2:4) - per-class F1
    ax5 = fig.add_subplot(gs[1, 2:])
    f1 = per_class_f1(best["y_test"], best["y_pred"], labels=cfg.GENRES)
    ax5.barh(f1.index, f1.values, color=[cfg.GENRE_COLOR_MAP[g] for g in f1.index], alpha=0.85)
    ax5.set_xlim(0, 1.15)
    ax5.set_title(f"Per-Class F1  ·  {best['name']}", fontsize=11, fontweight="bold")
    ax5.tick_params(labelsize=8)

    fig.suptitle("♫  Genre Classification Dashboard  ♫", fontsize=18, fontweight="bold", y=1.02)
    save_fig(fig, "14_dashboard.png")


# ═══════════════════════════════════════════════════════════════════════════
# RESULTS JSON
# ═══════════════════════════════════════════════════════════════════════════

def save_results(results):
    """Save classification results to JSON."""
    best = max(results, key=lambda r: r["cv_mean"])
    payload = {
        "best_model": best["name"],
        "best_cv_accuracy": round(best["cv_mean"], 4),
        "best_test_accuracy": round(best["test_accuracy"], 4),
        "models": [
            {
                "name": r["name"],
                "cv_mean": round(r["cv_mean"], 4),
                "cv_std": round(r["cv_std"], 4),
                "test_accuracy": round(r["test_accuracy"], 4),
            }
            for r in results
        ],
        "per_class_f1_best": per_class_f1(
            best["y_test"], best["y_pred"], labels=cfg.GENRES
        ).round(4).to_dict(),
    }
    with open(cfg.RESULTS_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[results] Saved → {cfg.RESULTS_PATH}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    # 1. Data
    df = load_or_generate_data()
    X_df = df[cfg.FEATURE_COLS]
    y = df["genre"]

    # Scale for PCA / t-SNE
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df)

    # 2. PCA
    pca = PCA(n_components=3, random_state=cfg.RANDOM_SEED)
    X_pca = pca.fit_transform(X_scaled)
    print(f"[pca] Explained variance (3 PCs): {pca.explained_variance_ratio_.round(3)}")

    # 3. Models
    classifiers = build_classifiers()
    results, best_name, _ = train_and_evaluate(classifiers, X_df, y)
    print("\n[model] Results:")
    for r in results:
        marker = " ★" if r["name"] == best_name else ""
        print(f"  {r['name']:25s}  CV={r['cv_mean']:.4f}±{r['cv_std']:.4f}  Test={r['test_accuracy']:.4f}{marker}")

    # 4. Plots
    print("\n[plots] Generating visualizations …")
    plot_01_pca_3d(X_pca, y.values)
    print("  ✓ 01_genre_pca_3d.png")

    plot_02_mfcc_heatmap(df)
    print("  ✓ 02_mfcc_heatmap.png")

    plot_03_radar(df)
    print("  ✓ 03_genre_feature_radar.png")

    plot_04_tempo_violin(df)
    print("  ✓ 04_tempo_distribution.png")

    plot_05_spectral_box(df)
    print("  ✓ 05_spectral_analysis.png")

    plot_06_feature_network(X_df)
    print("  ✓ 06_feature_network.png")

    plot_07_tsne(X_scaled, y.values)
    print("  ✓ 07_tsne_clusters.png")

    plot_08_model_accuracy(results)
    print("  ✓ 08_model_accuracy.png")

    plot_09_confusion_best(results)
    print("  ✓ 09_confusion_best.png")

    plot_10_per_class_f1(results)
    print("  ✓ 10_per_class_f1.png")

    plot_11_feature_importance(results, X_df)
    print("  ✓ 11_feature_importance.png")

    plot_12_learning_curves(results)
    print("  ✓ 12_learning_curves.png")

    plot_13_genre_similarity(X_scaled, y.values)
    print("  ✓ 13_genre_similarity.png")

    plot_14_dashboard(results, df)
    print("  ✓ 14_dashboard.png")

    # 5. Results JSON
    save_results(results)

    print("\n✅  All 14 plots generated.  Project complete.")


if __name__ == "__main__":
    main()
