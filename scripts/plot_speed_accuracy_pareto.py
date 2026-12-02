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

SPEED_MAP = {
    "YOLOv5n": "YOLOv5n",
    "YOLOv8n": "YOLOv8n",
    "YOLOv9t": "YOLOv9t",
    "YOLOv10n": "YOLOv10n",
    "YOLO11n": "YOLO11n",
    "SSD-MobileNetV2": "SSD_MobileNetV2",
}


def compute_pareto_frontier(points):
    pts_sorted = sorted(points, key=lambda p: (-p[0], -p[1]))
    frontier = []
    max_y = -1.0
    for px, py, name in pts_sorted:
        if py > max_y:
            frontier.append((px, py, name))
            max_y = py
    frontier.sort(key=lambda p: p[0])
    return frontier


def main():
    df_acc = pd.read_csv(RESULTS_DIR / "accuracy_metrics.csv")
    df_speed = pd.read_csv(RESULTS_DIR / "speed_benchmarks.csv")
    df_ret = df_acc[(df_acc["primary"] == True) & (df_acc["state"] == "Retrained")].set_index("model")

    models = ["YOLOv9t", "YOLO11n", "YOLOv10n", "YOLOv8n", "YOLOv5n", "SSD-MobileNetV2"]

    jetson_pts = []
    rpi_pts = []
    for m in models:
        sp = df_speed[(df_speed["model"] == SPEED_MAP[m]) & (df_speed["state"] == "retrained")]
        j_row = sp.loc[sp["jetson_nano_fps"].idxmax()]
        r_row = sp.loc[sp["rpi4b_fps"].idxmax()]
        y_val = float(df_ret.loc[m, "mAP_50"])
        y_lo = y_val - float(df_ret.loc[m, "mAP_50_ci_lo"])
        y_hi = float(df_ret.loc[m, "mAP_50_ci_hi"]) - y_val

        j_fmt = str(j_row["format"]).replace(" (.engine)", "").replace(" (.pt)", " GPU").replace(" (pb)", "")
        r_fmt = str(r_row["format"]).replace(" (pb)", "")
        jetson_pts.append((float(j_row["jetson_nano_fps"]), y_val, y_lo, y_hi, m, j_fmt))
        rpi_pts.append((float(r_row["rpi4b_fps"]), y_val, y_lo, y_hi, m, r_fmt))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.1), dpi=300, sharey=True)

    y_min = max(0.0, min(p[1] - p[2] for p in jetson_pts) - 0.08)
    y_max = min(1.02, max(p[1] + p[3] for p in jetson_pts) + 0.09)

    j_offsets = {
        "YOLOv9t": (-4.1, 0.048),
        "YOLOv8n": (-5.3, 0.022),
        "YOLO11n": (-5.3, -0.022),
        "YOLOv10n": (-1.8, -0.068),
        "YOLOv5n": (-4.4, -0.062),
        "SSD-MobileNetV2": (0.7, -0.012),
    }

    r_offsets = {
        "YOLOv9t": (-0.15, 0.042),
        "YOLO11n": (-0.62, 0.026),
        "YOLOv10n": (0.08, 0.036),
        "YOLOv8n": (0.10, -0.048),
        "YOLOv5n": (-0.45, -0.062),
        "SSD-MobileNetV2": (-0.88, -0.015),
    }

    for ax, pts, offsets, title_txt, xlim in (
        (ax1, jetson_pts, j_offsets, "(a) NVIDIA Jetson Nano 2GB (Best Retrained Format)", (1.5, 16.0)),
        (ax2, rpi_pts, r_offsets, "(b) Raspberry Pi 4B 4GB (Best Retrained Format)", (2.0, 4.15)),
    ):
        frontier = compute_pareto_frontier([(p[0], p[1], p[4]) for p in pts])
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(fx, fy, color="#4A5568", linestyle="--", linewidth=1.4, zorder=2, label="Pareto Frontier")

        for px, py, ylo, yhi, m, fmt in pts:
            col = MODEL_COLORS[m]
            ax.errorbar(
                px, py, yerr=[[ylo], [yhi]], fmt="o", color=col,
                markersize=7.5, capsize=3, elinewidth=1.2, zorder=4, label=m,
            )
            dx, dy = offsets.get(m, (0.0, 0.02))
            ax.annotate(
                f"{m}\n({px:.2f} FPS, {fmt})",
                xy=(px, py),
                xytext=(px + dx, py + dy),
                fontsize=7.6,
                fontweight="bold",
                color="#1A202C",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, alpha=0.92, linewidth=0.9),
                arrowprops=dict(arrowstyle="-", color=col, lw=0.85, alpha=0.8),
                zorder=5,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("Inference Throughput (FPS)")
        ax.set_title(title_txt)
        ax.grid(True, linestyle=":", alpha=0.55)

    ax1.set_ylabel("mAP@0.50 (Person Class, with 95% Bootstrap CI)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=7, frameon=True, fontsize=8.0)

    plt.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig7_speed_accuracy_pareto.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig7_speed_accuracy_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
