"""Visualisation helpers - dark-theme defaults."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import config as cfg


def apply_dark_theme():
    """Apply the project-wide dark theme to matplotlib."""
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor": cfg.PLOT_BG,
        "axes.facecolor": cfg.AXES_BG,
        "axes.edgecolor": cfg.TEXT_COLOR,
        "text.color": cfg.TEXT_COLOR,
        "axes.labelcolor": cfg.TEXT_COLOR,
        "xtick.color": cfg.TEXT_COLOR,
        "ytick.color": cfg.TEXT_COLOR,
        "grid.color": cfg.GRID_COLOR,
        "grid.alpha": 0.3,
        "font.family": "sans-serif",
        "font.size": 10,
    })


def save_fig(fig, filename: str):
    """Save figure to plots/ directory."""
    os.makedirs(cfg.PLOTS_DIR, exist_ok=True)
    path = os.path.join(cfg.PLOTS_DIR, filename)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
