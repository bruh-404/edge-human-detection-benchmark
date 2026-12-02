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
    df_acc = pd.read_csv(RESULTS_DIR / "accuracy_metrics.csv")
    df_sub = pd.read_csv(RESULTS_DIR / "resolution_breakdown.csv")
    df_acc = df_acc[df_acc["primary"] == True]
    df_sub = df_sub[df_sub["primary"] == True]

    acc_idx = df_acc.set_index(["model", "state"])
    sub_idx = df_sub.set_index(["model", "state", "subset"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)

    x = np.arange(len(MODEL_ORDER))
    w = 0.36

    pre_vals = [float(acc_idx.loc[(m, "Pretrained"), "mAP_50"]) for m in MODEL_ORDER]
    pre_lo = [pre_vals[i] - float(acc_idx.loc[(m, "Pretrained"), "mAP_50_ci_lo"]) for i, m in enumerate(MODEL_ORDER)]
    pre_hi = [float(acc_idx.loc[(m, "Pretrained"), "mAP_50_ci_hi"]) - pre_vals[i] for i, m in enumerate(MODEL_ORDER)]

    ret_vals = [float(acc_idx.loc[(m, "Retrained"), "mAP_50"]) for m in MODEL_ORDER]
    ret_lo = [ret_vals[i] - float(acc_idx.loc[(m, "Retrained"), "mAP_50_ci_lo"]) for i, m in enumerate(MODEL_ORDER)]
    ret_hi = [float(acc_idx.loc[(m, "Retrained"), "mAP_50_ci_hi"]) - ret_vals[i] for i, m in enumerate(MODEL_ORDER)]

    b1 = ax1.bar(
        x - w / 2, pre_vals, w, yerr=[pre_lo, pre_hi], capsize=3,
        color="#A0AEC0", edgecolor="#4A5568", linewidth=0.7,
        label="Pretrained (COCO Weights)", error_kw={"elinewidth": 1.0},
    )
    b2 = ax1.bar(
        x + w / 2, ret_vals, w, yerr=[ret_lo, ret_hi], capsize=3,
        color="#2B6CB0", edgecolor="#1A365D", linewidth=0.7,
        label="Retrained (Surveillance Dataset)", error_kw={"elinewidth": 1.0},
    )

    for i in range(len(MODEL_ORDER)):
        ax1.text(x[i] - w / 2, pre_vals[i] + pre_hi[i] + 0.015, f"{pre_vals[i]:.3f}", ha="center", va="bottom", fontsize=7.6, color="#4A5568")
        gain_pct = 100.0 * (ret_vals[i] - pre_vals[i]) / pre_vals[i] if pre_vals[i] > 0 else 0.0
        ax1.text(x[i] + w / 2, ret_vals[i] + ret_hi[i] + 0.015, f"{ret_vals[i]:.3f}\n(+{gain_pct:.0f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1A365D")

    ax1.set_xticks(x)
    ax1.set_xticklabels(MODEL_ORDER, rotation=22, ha="right")
    ax1.set_ylim(0.0, min(1.08, max(ret_vals) + 0.19))
    ax1.set_ylabel("mAP@0.50 (with 95% Bootstrap CI)")
    ax1.set_title("(a) Overall Test Set (482 Images): Pretrained vs. Retrained")
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.3)

    subsets = [
        ("Surveillance_640x640", "CCTV 640×640 (204)", "#2B6CB0"),
        ("LLVIP_Night_1280x1024", "LLVIP Night (140)", "#DD6B20"),
        ("CAVIAR_Indoor_384x288", "CAVIAR Indoor (100)", "#2F855A"),
    ]
    w2 = 0.25
    offsets = [-w2, 0.0, w2]
    for (sub_key, sub_lbl, col), off in zip(subsets, offsets):
        vals = [float(sub_idx.loc[(m, "Retrained", sub_key), "mAP_50"]) for m in MODEL_ORDER]
        ax2.bar(x + off, vals, w2, color=col, alpha=0.88, edgecolor="white", linewidth=0.5, label=sub_lbl)
        for i, v in enumerate(vals):
            ax2.text(x[i] + off, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels(MODEL_ORDER, rotation=22, ha="right")
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("mAP@0.50 (Retrained Models)")
    ax2.set_title("(b) Retrained Model Accuracy Across Surveillance Subsets")
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig3_pretrained_vs_retrained.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_pretrained_vs_retrained.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
