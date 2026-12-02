from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_COLORS = {
    "YOLOv9t": "#1F77B4",
    "YOLO11n": "#2CA02C",
    "YOLOv10n": "#FF7F0E",
    "YOLOv8n": "#9467BD",
    "YOLOv5n": "#8C564B",
    "SSD-MobileNetV2": "#D62728",
}


def main():
    df_sweep = pd.read_csv(RESULTS_DIR / "threshold_sweep_f1.csv")
    df_acc = pd.read_csv(RESULTS_DIR / "accuracy_metrics.csv")
    df_ret = df_acc[(df_acc["primary"] == True) & (df_acc["state"] == "Retrained")].sort_values(
        "f1_opt", ascending=False
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(8.6, 5.1), dpi=300)

    for row in df_ret.itertuples(index=False):
        m = row.model
        sub = df_sweep[(df_sweep["key"] == row.key)].sort_values("threshold")
        color = MODEL_COLORS[m]
        lbl = f"{m} (max F1 = {row.f1_opt:.4f} @ τ* = {row.opt_threshold:.3f})"
        ax.plot(sub["threshold"], sub["f1"], color=color, linewidth=2.1, label=lbl)
        ax.scatter(
            [row.opt_threshold],
            [row.f1_opt],
            color=color,
            s=46,
            zorder=5,
            edgecolors="white",
            linewidth=0.9,
        )

    ax.axvline(0.25, color="#4A5568", linestyle=":", linewidth=1.1, alpha=0.85)
    ax.text(0.26, 0.06, "Operating τ = 0.25", fontsize=8.4, color="#4A5568")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, min(1.0, float(df_ret["f1_opt"].max()) + 0.12))
    ax.set_xlabel("Confidence Threshold (τ)")
    ax.set_ylabel("F1-Score (Person Class — 482 Test Images)")
    ax.set_title("F1-Score vs. Confidence Threshold for Retrained Models")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
        fontsize=8.3,
    )

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_f1_confidence.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_f1_confidence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
