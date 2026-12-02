import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
RESULTS_DIR = ROOT_DIR / "results"
ERR_DIR = ROOT_DIR / "samples" / "error_analysis"
ERR_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df_acc = pd.read_csv(RESULTS_DIR / "accuracy_metrics.csv")
    df_fp = pd.read_csv(ERR_DIR / "top16_fp_manifest.csv")
    gt = json.loads((DATASET_DIR / "gt_test.coco.json").read_text(encoding="utf-8"))
    gt_by_img = {}
    for ann in gt["annotations"]:
        gt_by_img.setdefault(ann["image_id"], []).append(ann["bbox"])

    top2_keys = (
        df_acc[(df_acc["primary"] == True) & (df_acc["state"] == "Retrained")]
        .sort_values("mAP_50", ascending=False)["key"]
        .head(2)
        .tolist()
    )

    for mkey in top2_keys:
        sub = df_fp[df_fp["model_key"] == mkey].sort_values("rank").head(16)
        if sub.empty:
            continue
        ncols = 4
        nrows = max(1, math.ceil(len(sub) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 3.0 * nrows + 0.5), dpi=250)
        axes_flat = np.atleast_1d(axes).flatten()
        for idx, ax in enumerate(axes_flat):
            if idx >= len(sub):
                ax.axis("off")
                continue
            r = sub.iloc[idx]
            img_path = DATASET_DIR / "images" / "test" / r["file_name"]
            img_arr = np.array(Image.open(img_path).convert("RGB"))
            ax.imshow(img_arr)
            for gx, gy, gw, gh in gt_by_img.get(int(r["image_id"]), []):
                ax.add_patch(patches.Rectangle((gx, gy), gw, gh, linewidth=1.1, edgecolor="#22C55E", facecolor="none"))
            ax.add_patch(
                patches.Rectangle(
                    (r["x"], r["y"]), r["w"], r["h"],
                    linewidth=2.0, edgecolor="#EF4444", facecolor="none",
                )
            )
            ax.set_title(
                f"#{int(r['rank'])} {r['file_name']} | conf={r['confidence']:.3f}",
                fontsize=7.6, fontweight="bold", pad=3,
            )
            ax.axis("off")

        fig.suptitle(
            f"Top-{len(sub)} Highest-Confidence Category-C FPs: {mkey} (Red=FP, Green=GT)",
            fontsize=11.5, fontweight="bold", y=0.995,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        fig.savefig(ERR_DIR / f"{mkey}_top16_fp_grid.pdf", bbox_inches="tight")
        fig.savefig(ERR_DIR / f"{mkey}_top16_fp_grid.png", dpi=250, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
