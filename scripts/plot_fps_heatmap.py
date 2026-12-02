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

ROW_SPECS = [
    ("YOLOv5n", "pretrained", "YOLOv5n (Pre)"),
    ("YOLOv5n", "retrained", "YOLOv5n (Retrained)"),
    ("YOLOv8n", "pretrained", "YOLOv8n (Pre)"),
    ("YOLOv8n", "retrained", "YOLOv8n (Retrained)"),
    ("YOLOv9t", "pretrained", "YOLOv9t (Pre)"),
    ("YOLOv9t", "retrained", "YOLOv9t (Retrained)"),
    ("YOLOv10n", "pretrained", "YOLOv10n (Pre)"),
    ("YOLOv10n", "retrained", "YOLOv10n (Retrained)"),
    ("YOLO11n", "pretrained", "YOLO11n (Pre)"),
    ("YOLO11n", "retrained", "YOLO11n (Retrained)"),
    ("SSD_MobileNetV2", "pretrained", "SSD-MobileNetV2 (Pre)"),
    ("SSD_MobileNetV2", "retrained", "SSD-MobileNetV2 (Retrained)"),
]

COL_SPECS = [
    ("PyTorch (.pt)", "PyTorch"),
    ("TorchScript", "TorchScript"),
    ("ONNX", "ONNX"),
    ("TensorRT (.engine)", "TensorRT"),
    ("OpenVINO", "OpenVINO"),
    ("NCNN", "NCNN"),
    ("MNN", "MNN"),
    ("SavedModel", "SavedModel"),
    ("GraphDef (pb)", "GraphDef"),
    ("TFLite", "TFLite"),
]


def build_matrix(df, value_col):
    mat = np.full((len(ROW_SPECS), len(COL_SPECS)), np.nan, dtype=np.float64)
    idx = df.set_index(["model", "state", "format"])
    for ri, (m, st, _) in enumerate(ROW_SPECS):
        for ci, (fmt, _) in enumerate(COL_SPECS):
            if (m, st, fmt) in idx.index:
                val = idx.loc[(m, st, fmt), value_col]
                if pd.notna(val):
                    mat[ri, ci] = float(val)
    return mat


def main():
    df_speed = pd.read_csv(RESULTS_DIR / "speed_benchmarks.csv")
    mat_j = build_matrix(df_speed, "jetson_nano_fps")
    mat_r = build_matrix(df_speed, "rpi4b_fps")

    row_labels = [r[2] for r in ROW_SPECS]
    col_labels = [c[1] for c in COL_SPECS]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300)

    for ax, mat, title_txt, vmax, show_y in (
        (ax1, mat_j, "(a) NVIDIA Jetson Nano 2GB Throughput (FPS)", 15.5, True),
        (ax2, mat_r, "(b) Raspberry Pi 4B 4GB Throughput (FPS)", 5.2, False),
    ):
        cmap = plt.cm.YlGnBu.copy()
        cmap.set_bad(color="#F1F5F9")
        im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, aspect="auto", vmin=0.0, vmax=vmax)

        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                v = mat[r, c]
                if np.isnan(v):
                    ax.text(c, r, "—", ha="center", va="center", fontsize=7.5, color="#94A3B8")
                else:
                    txt_col = "white" if v > vmax * 0.58 else "#0F172A"
                    ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7.1, fontweight="bold" if v > vmax * 0.55 else "normal", color=txt_col)

        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=38, ha="right", fontsize=8.0)
        ax.set_yticks(range(len(row_labels)))
        if show_y:
            ax.set_yticklabels(row_labels, fontsize=8.0)
        else:
            ax.set_yticklabels([])
        ax.set_title(title_txt, pad=10)

        for edge in range(1, len(row_labels), 2):
            ax.axhline(edge + 0.5, color="white", linewidth=1.6)

        cbar = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
        cbar.set_label("FPS", fontsize=8.5)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig8_fps_heatmap.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig8_fps_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
