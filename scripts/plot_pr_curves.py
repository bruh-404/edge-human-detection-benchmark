from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    df_pr = pd.read_csv(RESULTS_DIR / "pr_curves_data.csv")
    df_acc = pd.read_csv(RESULTS_DIR / "accuracy_metrics.csv")
    df_pr = df_pr[df_pr["primary"] == True]
    df_acc = df_acc[df_acc["primary"] == True]

    ret_order = (
        df_acc[df_acc["state"] == "Retrained"]
        .sort_values("mAP_50", ascending=False)["model"]
        .tolist()
    )
    acc_lookup = df_acc.set_index(["model", "state"]).to_dict(orient="index")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=300)

    for m in ret_order:
        sub = df_pr[(df_pr["model"] == m) & (df_pr["state"] == "Retrained")].sort_values("recall")
        info = acc_lookup[(m, "Retrained")]
        max_r = info["max_recall"]
        sub_valid = sub[sub["recall"] <= max_r + 0.005]
        lbl = f"{m} Retrained (AP50={info['mAP_50']:.3f})"
        ax.plot(
            sub_valid["recall"],
            sub_valid["precision"],
            color=MODEL_COLORS[m],
            linewidth=2.2,
            linestyle="-",
            label=lbl,
        )

    for m in ret_order:
        sub = df_pr[(df_pr["model"] == m) & (df_pr["state"] == "Pretrained")].sort_values("recall")
        info = acc_lookup[(m, "Pretrained")]
        max_r = info["max_recall"]
        sub_valid = sub[sub["recall"] <= max_r + 0.005]
        extra = f", cap R={max_r:.2f}" if m == "SSD-MobileNetV2" else ""
        lbl = f"{m} Pretrained (AP50={info['mAP_50']:.3f}{extra})"
        ax.plot(
            sub_valid["recall"],
            sub_valid["precision"],
            color=MODEL_COLORS[m],
            linewidth=1.35,
            linestyle="--",
            alpha=0.78,
            label=lbl,
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Recall (Person Class — 482 Surveillance Test Images)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curves: Retrained (Solid) vs. Pretrained COCO (Dashed)")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=True,
        fontsize=8.2,
        handlelength=2.4,
    )

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_pr_curves.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
