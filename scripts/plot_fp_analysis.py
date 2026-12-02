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

MODEL_ORDER = [
    "YOLOv5n",
    "YOLOv8n",
    "YOLOv9t",
    "YOLOv10n",
    "YOLO11n",
    "SSD-MobileNetV2",
]


def main():
    df_fp = pd.read_csv(RESULTS_DIR / "fp_error_analysis.csv")
    df_out = pd.read_csv(RESULTS_DIR / "detection_outcomes.csv")
    df_fp = df_fp[df_fp["primary"] == True]
    df_out = df_out[df_out["primary"] == True]

    fp50 = df_fp[(df_fp["state"] == "Retrained") & (df_fp["conf_threshold"] == 0.50)].set_index("model")
    out25 = df_out[df_out["threshold_mode"] == "Fixed_0.25"].set_index(["model", "state"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)
    x = np.arange(len(MODEL_ORDER))

    a1 = np.array([int(fp50.loc[m, "a1_duplicate"]) for m in MODEL_ORDER])
    a2 = np.array([int(fp50.loc[m, "a2_localization"]) for m in MODEL_ORDER])
    b_c = np.array([int(fp50.loc[m, "b_containment"]) for m in MODEL_ORDER])
    c_bg = np.array([int(fp50.loc[m, "c_background"]) for m in MODEL_ORDER])
    tot = a1 + a2 + b_c + c_bg

    ax1.bar(x, a1, 0.55, color="#805AD5", label="A1: Duplicate (IoU ≥ 0.50)")
    ax1.bar(x, a2, 0.55, bottom=a1, color="#DD6B20", label="A2: Localization (0.30 ≤ IoU < 0.50)")
    ax1.bar(x, b_c, 0.55, bottom=a1 + a2, color="#319795", label="B: Containment (IoU < 0.30)")
    ax1.bar(x, c_bg, 0.55, bottom=a1 + a2 + b_c, color="#E53E3E", label="C: Background / Unlabeled")

    for i, t in enumerate(tot):
        ax1.text(x[i], t + max(tot) * 0.02, f"{t}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(MODEL_ORDER, rotation=22, ha="right")
    ax1.set_ylim(0, max(tot) * 1.18 + 5)
    ax1.set_ylabel("High-Confidence FP Box Count (τ ≥ 0.50)")
    ax1.set_title("(a) High-Confidence FP Breakdown (Retrained, τ ≥ 0.50)")
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper left", frameon=True, fontsize=7.9)

    w = 0.36
    pre_fpi = [float(out25.loc[(m, "Pretrained"), "fp_per_image"]) for m in MODEL_ORDER]
    ret_fpi = [float(out25.loc[(m, "Retrained"), "fp_per_image"]) for m in MODEL_ORDER]

    ax2.bar(x - w / 2, pre_fpi, w, color="#ED8936", edgecolor="#9C4221", linewidth=0.6, label="Pretrained (482 Images)")
    ax2.bar(x + w / 2, ret_fpi, w, color="#38A169", edgecolor="#22543D", linewidth=0.6, label="Retrained (482 Images)")

    for i in range(len(MODEL_ORDER)):
        ax2.text(x[i] - w / 2, pre_fpi[i] + max(pre_fpi + ret_fpi) * 0.02, f"{pre_fpi[i]:.2f}", ha="center", va="bottom", fontsize=7.8)
        ax2.text(x[i] + w / 2, ret_fpi[i] + max(pre_fpi + ret_fpi) * 0.02, f"{ret_fpi[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(MODEL_ORDER, rotation=22, ha="right")
    ax2.set_ylim(0, max(pre_fpi + ret_fpi) * 1.18 + 0.1)
    ax2.set_ylabel("Mean False Positives per Image (τ = 0.25)")
    ax2.set_title("(b) Mean FP Rate per Image at τ = 0.25")
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.3)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig5_fp_analysis.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_fp_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
