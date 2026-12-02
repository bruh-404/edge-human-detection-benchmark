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


def main():
    df_acc = pd.read_csv(RESULTS_DIR / "accuracy_metrics.csv")
    df_out = pd.read_csv(RESULTS_DIR / "detection_outcomes.csv")
    df_acc = df_acc[df_acc["primary"] == True]
    df_out = df_out[df_out["primary"] == True]

    top2 = (
        df_acc[df_acc["state"] == "Retrained"]
        .sort_values("mAP_50", ascending=False)["model"]
        .head(2)
        .tolist()
    )

    pairs = [
        (top2[0], "Pretrained"),
        (top2[0], "Retrained"),
        (top2[1], "Pretrained"),
        (top2[1], "Retrained"),
    ]

    out_idx = df_out.set_index(["model", "state", "threshold_mode"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=300, sharey=True)
    x = np.arange(len(pairs))
    w = 0.25

    for ax, mode_key, title_txt in (
        (ax1, "Fixed_0.25", "(a) Fixed Operating Threshold (τ = 0.25)"),
        (ax2, "Optimal_F1", "(b) Model-Optimal F1 Threshold (τ*)"),
    ):
        tps = [int(out_idx.loc[(m, s, mode_key), "tp"]) for m, s in pairs]
        fns = [int(out_idx.loc[(m, s, mode_key), "fn"]) for m, s in pairs]
        fps = [int(out_idx.loc[(m, s, mode_key), "fp"]) for m, s in pairs]
        thrs = [float(out_idx.loc[(m, s, mode_key), "threshold"]) for m, s in pairs]

        ax.bar(x - w, tps, w, color="#2F855A", label="True Positives (TP)")
        ax.bar(x, fns, w, color="#ED8936", label="False Negatives (FN)")
        ax.bar(x + w, fps, w, color="#E53E3E", label="False Positives (FP)")

        ymax = max(tps + fns + fps)
        for i in range(len(pairs)):
            ax.text(x[i] - w, tps[i] + ymax * 0.018, f"{tps[i]:,}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
            ax.text(x[i], fns[i] + ymax * 0.018, f"{fns[i]:,}", ha="center", va="bottom", fontsize=7.8)
            ax.text(x[i] + w, fps[i] + ymax * 0.018, f"{fps[i]:,}", ha="center", va="bottom", fontsize=7.8)

        if mode_key == "Optimal_F1":
            xlabels = [f"{m}\n{s}\n(τ*={thrs[i]:.3f})" for i, (m, s) in enumerate(pairs)]
        else:
            xlabels = [f"{m}\n{s}" for m, s in pairs]
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.4)
        ax.set_ylim(0, ymax * 1.18)
        ax.set_title(title_txt)
        ax.grid(axis="y", linestyle=":", alpha=0.55)

    total_gt = int(out_idx.loc[(top2[0], "Retrained", "Fixed_0.25"), "tp"]) + int(out_idx.loc[(top2[0], "Retrained", "Fixed_0.25"), "fn"])
    ax1.set_ylabel(f"Instance Count (across 482 Test Images, {total_gt:,} GT Persons)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=True, fontsize=8.8)

    plt.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig6_detection_outcomes.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig6_detection_outcomes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
