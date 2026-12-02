import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    gt = json.loads((DATASET_DIR / "gt_test.coco.json").read_text(encoding="utf-8"))
    df_manifest = pd.read_csv(RESULTS_DIR / "test_image_manifest.csv")

    sqrt_areas = np.array([np.sqrt(a["area"]) for a in gt["annotations"]], dtype=np.float64)
    n_total = len(sqrt_areas)
    n_small = int((sqrt_areas < 32.0).sum())
    n_med = int(((sqrt_areas >= 32.0) & (sqrt_areas < 96.0)).sum())
    n_large = int((sqrt_areas >= 96.0).sum())

    counts = df_manifest["person_count"].to_numpy()
    mean_c = float(counts.mean())
    med_c = float(np.median(counts))
    max_c = int(counts.max())
    n_max = int((counts == max_c).sum())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

    bins_a = np.linspace(0, min(420, float(np.percentile(sqrt_areas, 99.5)) + 20), 38)
    ax1.hist(sqrt_areas, bins=bins_a, color="#2B6CB0", alpha=0.82, edgecolor="white", linewidth=0.5)
    ax1.axvline(32.0, color="#C53030", linestyle="--", linewidth=1.3)
    ax1.axvline(96.0, color="#2F855A", linestyle="--", linewidth=1.3)

    ymax1 = ax1.get_ylim()[1]
    ax1.set_ylim(0, ymax1 * 1.18)
    ax1.text(
        0.55, 0.91,
        f"Small (< 32² px²): {100.0 * n_small / n_total:.1f}% ({n_small:,} boxes)",
        transform=ax1.transAxes, fontsize=8.4, color="#9B2C2C",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F5", edgecolor="#FEB2B2"),
    )
    ax1.text(
        0.55, 0.77,
        f"Medium (32²–96² px²): {100.0 * n_med / n_total:.1f}% ({n_med:,} boxes)",
        transform=ax1.transAxes, fontsize=8.4, color="#2A4365",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EBF8FF", edgecolor="#90CDF4"),
    )
    ax1.text(
        0.55, 0.63,
        f"Large (≥ 96² px²): {100.0 * n_large / n_total:.1f}% ({n_large:,} boxes)",
        transform=ax1.transAxes, fontsize=8.4, color="#22543D",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FFF4", edgecolor="#9AE6B4"),
    )
    ax1.set_xlabel("Person Bounding Box Effective Size √(w × h) [native px]")
    ax1.set_ylabel("Number of Person Boxes")
    ax1.set_title(f"(a) Person Box Scale Distribution ({n_total:,} Boxes, Test Split)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    bins_c = np.arange(0.5, max_c + 1.5, 1.0)
    ax2.hist(counts, bins=bins_c, color="#3182CE", alpha=0.84, edgecolor="white", linewidth=0.6)
    ax2.axvline(mean_c, color="#C53030", linestyle="--", linewidth=1.3, label=f"Mean = {mean_c:.2f}")
    ax2.axvline(med_c, color="#2F855A", linestyle="-.", linewidth=1.3, label=f"Median = {med_c:.1f}")
    ax2.set_xticks(range(1, max_c + 1, 2))
    ymax2 = ax2.get_ylim()[1]
    ax2.set_ylim(0, ymax2 * 1.18)

    sub_counts = df_manifest["subset"].value_counts()
    info_lines = [
        f"Total Test Images: {len(counts)} (100% person-positive)",
        f"Surveillance 640×640: {sub_counts.get('Surveillance_640x640', 0)} imgs",
        f"LLVIP Night 1280×1024: {sub_counts.get('LLVIP_Night_1280x1024', 0)} imgs",
        f"CAVIAR Indoor 384×288: {sub_counts.get('CAVIAR_Indoor_384x288', 0)} imgs",
        f"Other Resolutions: {sub_counts.get('Other_Surveillance', 0)} imgs",
        f"Max Crowd: {max_c} persons ({n_max} img)",
    ]
    ax2.text(
        0.43, 0.56,
        "\n".join(info_lines),
        transform=ax2.transAxes, fontsize=8.0, color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F7FAFC", edgecolor="#CBD5E0"),
    )
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax2.set_xlabel("Annotated Persons per Image")
    ax2.set_ylabel("Number of Images")
    ax2.set_title("(b) Person Count per Image (482 Test Images)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_dataset_stats.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_dataset_stats.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
