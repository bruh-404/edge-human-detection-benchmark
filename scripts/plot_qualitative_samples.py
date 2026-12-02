import json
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
PRED_DIR = RESULTS_DIR / "predictions"
FIG_DIR = ROOT_DIR / "figures"
SAMPLES_DIR = ROOT_DIR / "samples"

FIG_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def compute_iou(box_a, box_b):
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax1 + aw, bx1 + bw)
    iy2 = min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_predictions(gt_boxes, preds, conf_thr=0.25):
    ps = sorted([p for p in preds if p["score"] >= conf_thr], key=lambda x: -x["score"])
    matched = [False] * len(gt_boxes)
    out = []
    tp = 0
    fp = 0
    for p in ps:
        best_i = -1
        best_iou = 0.50 - 1e-10
        for gi, gb in enumerate(gt_boxes):
            if not matched[gi]:
                v = compute_iou(p["bbox"], gb)
                if v >= best_iou:
                    best_iou = v
                    best_i = gi
        if best_i >= 0:
            matched[best_i] = True
            tp += 1
            out.append((p["bbox"], p["score"], True))
        else:
            fp += 1
            out.append((p["bbox"], p["score"], False))
    fn = len(gt_boxes) - tp
    return out, tp, fp, fn


def draw_panel(ax, img_arr, boxes_info, title, is_gt=False):
    ax.imshow(img_arr)
    ax.set_title(title, fontsize=8.5, fontweight="bold", pad=10)
    ax.axis("off")
    h, w = img_arr.shape[:2]
    lw = max(1.4, min(2.4, w / 360.0))
    top_margin = max(16.0, h * 0.045)
    if is_gt:
        for bx, by, bw, bh in boxes_info:
            rect = patches.Rectangle((bx, by), bw, bh, linewidth=lw, edgecolor="#22C55E", facecolor="none")
            ax.add_patch(rect)
            inside = by < top_margin
            ty = by + 2 if inside else by - 2
            va = "top" if inside else "bottom"
            ax.text(
                max(2, bx), ty, "GT", color="white", fontsize=6.4, fontweight="bold",
                va=va, clip_on=True,
                bbox=dict(facecolor="#16A34A", edgecolor="none", pad=1.0, alpha=0.85),
            )
    else:
        for (bx, by, bw, bh), sc, is_tp in boxes_info:
            col = "#3B82F6" if is_tp else "#EF4444"
            lbl = f"TP {sc:.2f}" if is_tp else f"FP {sc:.2f}"
            rect = patches.Rectangle((bx, by), bw, bh, linewidth=lw, edgecolor=col, facecolor="none")
            ax.add_patch(rect)
            inside = by < top_margin
            ty = by + 2 if inside else by - 2
            va = "top" if inside else "bottom"
            ax.text(
                max(2, bx), ty, lbl, color="white", fontsize=6.1, fontweight="bold",
                va=va, clip_on=True,
                bbox=dict(facecolor=col, edgecolor="none", pad=0.9, alpha=0.85),
            )


def render_comparison(img_meta, gt_boxes, model_specs, preds_map, out_stem, conf_thr=0.25):
    img_path = DATASET_DIR / "images" / "test" / img_meta["file_name"]
    img_arr = np.array(Image.open(img_path).convert("RGB"))

    fig, axes = plt.subplots(2, 4, figsize=(13.8, 7.8), dpi=300)
    draw_panel(
        axes[0, 0], img_arr, gt_boxes,
        f"Ground Truth ({img_meta['subset'].replace('_', ' ')})\nPersons: {len(gt_boxes)}",
        is_gt=True,
    )
    draw_panel(
        axes[1, 0], img_arr, gt_boxes,
        f"Ground Truth Reference\n{img_meta['width']}×{img_meta['height']} | Boxes: {len(gt_boxes)}",
        is_gt=True,
    )

    for col_i, (m_label, pre_key, ret_key) in enumerate(model_specs, start=1):
        pre_matched, p_tp, p_fp, p_fn = match_predictions(gt_boxes, preds_map[pre_key], conf_thr)
        ret_matched, r_tp, r_fp, r_fn = match_predictions(gt_boxes, preds_map[ret_key], conf_thr)
        draw_panel(
            axes[0, col_i], img_arr, pre_matched,
            f"{m_label} (Pretrained, τ={conf_thr:.2f})\nTP: {p_tp} | FP: {p_fp} | FN: {p_fn}",
        )
        draw_panel(
            axes[1, col_i], img_arr, ret_matched,
            f"{m_label} (Retrained, τ={conf_thr:.2f})\nTP: {r_tp} | FP: {r_fp} | FN: {r_fn}",
        )

    plt.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.02, wspace=0.06, hspace=0.24)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def pick_best_image(df_pi, subset, top1_pre, top1_ret, min_gt=3, max_gt=10):
    sub = df_pi[(df_pi["subset"] == subset) & (df_pi["gt_count"] >= min_gt) & (df_pi["gt_count"] <= max_gt)].copy()
    if sub.empty:
        sub = df_pi[df_pi["subset"] == subset].copy()
    sub["gain_score"] = (
        (sub[f"{top1_ret}_tp"] - sub[f"{top1_pre}_tp"]) * 2.5
        + (sub[f"{top1_pre}_fp"] - sub[f"{top1_ret}_fp"]) * 1.2
        - sub[f"{top1_ret}_fp"] * 1.5
        - sub[f"{top1_ret}_fn"] * 0.8
    )
    return int(sub.sort_values("gain_score", ascending=False).iloc[0]["image_id"])


def main():
    gt = json.loads((DATASET_DIR / "gt_test.coco.json").read_text(encoding="utf-8"))
    df_acc = pd.read_csv(RESULTS_DIR / "accuracy_metrics.csv")
    df_pi = pd.read_csv(RESULTS_DIR / "per_image_metrics.csv")

    top2_rows = (
        df_acc[(df_acc["primary"] == True) & (df_acc["state"] == "Retrained")]
        .sort_values("mAP_50", ascending=False)
        .head(2)
    )
    top2_models = top2_rows["model"].tolist()

    key_lookup = df_acc[df_acc["primary"] == True].set_index(["model", "state"])["key"].to_dict()
    model_specs = [
        (top2_models[0], key_lookup[(top2_models[0], "Pretrained")], key_lookup[(top2_models[0], "Retrained")]),
        (top2_models[1], key_lookup[(top2_models[1], "Pretrained")], key_lookup[(top2_models[1], "Retrained")]),
        ("SSD-MobileNetV2", key_lookup[("SSD-MobileNetV2", "Pretrained")], key_lookup[("SSD-MobileNetV2", "Retrained")]),
    ]

    needed_keys = {k for _, pk, rk in model_specs for k in (pk, rk)}
    preds_by_key_img = {}
    for k in needed_keys:
        raw = json.loads((PRED_DIR / f"{k}.json").read_text(encoding="utf-8"))
        mp = {}
        for p in raw:
            mp.setdefault(p["image_id"], []).append(p)
        preds_by_key_img[k] = mp

    img_meta_by_id = {im["id"]: im for im in gt["images"]}
    gt_by_img = {}
    for ann in gt["annotations"]:
        gt_by_img.setdefault(ann["image_id"], []).append(ann["bbox"])

    t1_pre, t1_ret = model_specs[0][1], model_specs[0][2]

    scenarios = [
        ("sample1_cctv_surveillance", "Surveillance_640x640", 3, 8, True),
        ("sample2_night_llvip", "LLVIP_Night_1280x1024", 3, 9, False),
        ("sample3_indoor_caviar", "CAVIAR_Indoor_384x288", 2, 7, False),
        ("sample4_crowded_scene", "Surveillance_640x640", 9, 25, False),
    ]

    manifest_rows = []
    for fname, subset, min_g, max_g, is_main_fig in scenarios:
        iid = pick_best_image(df_pi, subset, t1_pre, t1_ret, min_g, max_g)
        meta = img_meta_by_id[iid]
        gboxes = gt_by_img.get(iid, [])
        pmap = {k: preds_by_key_img[k].get(iid, []) for k in needed_keys}
        render_comparison(meta, gboxes, model_specs, pmap, str(SAMPLES_DIR / fname))
        if is_main_fig:
            render_comparison(meta, gboxes, model_specs, pmap, str(FIG_DIR / "fig9_qualitative_comparison"))

        row = {
            "sample_name": fname,
            "image_id": iid,
            "file_name": meta["file_name"],
            "subset": subset,
            "resolution": f"{meta['width']}x{meta['height']}",
            "gt_persons": len(gboxes),
        }
        for m_lbl, pk, rk in model_specs:
            _, ptp, pfp, pfn = match_predictions(gboxes, pmap[pk], 0.25)
            _, rtp, rfp, rfn = match_predictions(gboxes, pmap[rk], 0.25)
            row[f"{m_lbl}_pre_TP_FP_FN"] = f"{ptp}/{pfp}/{pfn}"
            row[f"{m_lbl}_ret_TP_FP_FN"] = f"{rtp}/{rfp}/{rfn}"
        manifest_rows.append(row)

    pd.DataFrame(manifest_rows).to_csv(SAMPLES_DIR / "qualitative_samples_manifest.csv", index=False)


if __name__ == "__main__":
    main()
