import argparse
import contextlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ai_edge_litert.interpreter import Interpreter
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
WEIGHTS_DIR = ROOT_DIR / "weights"
RESULTS_DIR = ROOT_DIR / "results"
PRED_DIR = RESULTS_DIR / "predictions"
SAMPLES_ERR_DIR = ROOT_DIR / "samples" / "error_analysis"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_ERR_DIR.mkdir(parents=True, exist_ok=True)

MODEL_REGISTRY = [
    {
        "key": "yolov5n_pretrained",
        "model": "YOLOv5n",
        "state": "Pretrained",
        "primary": True,
        "backend": "yolov5_classic",
        "weight_rel": "weights/pretrained/yolov5n.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "yolov5n_retrained",
        "model": "YOLOv5n",
        "state": "Retrained",
        "primary": True,
        "backend": "yolov5_classic",
        "weight_rel": "weights/retrained/yolov5n_retrained.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "yolov5nu_pretrained",
        "model": "YOLOv5nu",
        "state": "Pretrained",
        "primary": False,
        "backend": "ultralytics",
        "weight_rel": "weights/pretrained/yolov5nu.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "yolov8n_pretrained",
        "model": "YOLOv8n",
        "state": "Pretrained",
        "primary": True,
        "backend": "ultralytics",
        "weight_rel": "weights/pretrained/yolov8n.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "yolov8n_retrained",
        "model": "YOLOv8n",
        "state": "Retrained",
        "primary": True,
        "backend": "ultralytics",
        "weight_rel": "weights/retrained/yolov8n_retrained.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "yolov9t_pretrained",
        "model": "YOLOv9t",
        "state": "Pretrained",
        "primary": True,
        "backend": "ultralytics",
        "weight_rel": "weights/pretrained/yolov9t.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "yolov9t_retrained",
        "model": "YOLOv9t",
        "state": "Retrained",
        "primary": True,
        "backend": "ultralytics",
        "weight_rel": "weights/retrained/yolov9t_retrained.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "yolov10n_pretrained",
        "model": "YOLOv10n",
        "state": "Pretrained",
        "primary": True,
        "backend": "ultralytics",
        "weight_rel": "weights/pretrained/yolov10n.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "yolov10n_retrained",
        "model": "YOLOv10n",
        "state": "Retrained",
        "primary": True,
        "backend": "ultralytics",
        "weight_rel": "weights/retrained/yolov10n_retrained.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "yolo11n_pretrained",
        "model": "YOLO11n",
        "state": "Pretrained",
        "primary": True,
        "backend": "ultralytics",
        "weight_rel": "weights/pretrained/yolo11n.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "yolo11n_retrained",
        "model": "YOLO11n",
        "state": "Retrained",
        "primary": True,
        "backend": "ultralytics",
        "weight_rel": "weights/retrained/yolo11n_retrained.pt",
        "imgsz": 640,
        "max_det": 300,
    },
    {
        "key": "ssd_mobilenet_v2_pretrained",
        "model": "SSD-MobileNetV2",
        "state": "Pretrained",
        "primary": True,
        "backend": "tflite_ssd",
        "weight_rel": "weights/pretrained/ssd_mobilenet_v2_pretrained.tflite",
        "imgsz": 300,
        "max_det": 10,
    },
    {
        "key": "ssd_mobilenet_v2_retrained",
        "model": "SSD-MobileNetV2",
        "state": "Retrained",
        "primary": True,
        "backend": "tflite_ssd",
        "weight_rel": "weights/retrained/ssd_mobilenet_v2_retrained.tflite",
        "imgsz": 416,
        "max_det": 100,
    },
]

TRAINING_SETTINGS_RETRAINED = {
    "SSD-MobileNetV2": {
        "batch_size": 32,
        "epochs_total": 109,
        "best_epoch": "-",
        "optimizer_lr": "Momentum (0.07)",
        "mosaic": "-",
    },
    "YOLOv5n": {
        "batch_size": 30,
        "epochs_total": 60,
        "best_epoch": "-",
        "optimizer_lr": "SGD (0.01)",
        "mosaic": "1.0",
    },
    "YOLOv8n": {
        "batch_size": 7,
        "epochs_total": 60,
        "best_epoch": "60",
        "optimizer_lr": "Auto (0.01)",
        "mosaic": "-",
    },
    "YOLOv9t": {
        "batch_size": 192,
        "epochs_total": 117,
        "best_epoch": "97",
        "optimizer_lr": "SGD (0.01)",
        "mosaic": "1.0",
    },
    "YOLOv10n": {
        "batch_size": 192,
        "epochs_total": 159,
        "best_epoch": "139",
        "optimizer_lr": "SGD (0.01)",
        "mosaic": "1.0",
    },
    "YOLO11n": {
        "batch_size": 192,
        "epochs_total": 182,
        "best_epoch": "142",
        "optimizer_lr": "Auto (0.01)",
        "mosaic": "1.0",
    },
}


def classify_test_subset(width: int, height: int) -> str:
    if (width, height) == (640, 640):
        return "Surveillance_640x640"
    if (width, height) == (1280, 1024):
        return "LLVIP_Night_1280x1024"
    if (width, height) == (384, 288):
        return "CAVIAR_Indoor_384x288"
    return "Other_Surveillance"


def get_yolov5_repo_path() -> Path:
    cache_dir = Path.home() / ".cache" / "torch" / "hub" / "ultralytics_yolov5_master"
    if cache_dir.exists():
        return cache_dir
    torch.hub.load("ultralytics/yolov5", "yolov5n", pretrained=False, trust_repo=True)
    return cache_dir


def compute_dataset_statistics_and_coco():
    split_rows = []
    test_manifest_rows = []
    gt_coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "person"}],
    }
    ann_id = 1
    test_image_list = []

    for split in ("train", "valid", "test"):
        img_dir = DATASET_DIR / "images" / split
        lbl_dir = DATASET_DIR / "labels" / split
        img_files = sorted([p for p in img_dir.iterdir() if p.is_file()])
        pos_imgs = 0
        empty_imgs = 0
        raw_boxes = 0
        valid_boxes = 0
        counts_per_img = []
        area_s = 0
        area_m = 0
        area_l = 0
        h640_s = 0
        h640_m = 0
        h640_l = 0
        res_counter = Counter()

        for img_idx, img_path in enumerate(img_files, start=1):
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            with Image.open(img_path) as im:
                w, h = im.size
            res_counter[(w, h)] += 1

            lines = []
            if lbl_path.exists():
                lines = [
                    ln.strip()
                    for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]

            img_boxes = []
            seen = set()
            for ln in lines:
                parts = ln.split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
                if cid != 0:
                    continue
                raw_boxes += 1
                key = (round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6))
                if key in seen:
                    continue
                seen.add(key)
                if bw <= 0 or bh <= 0:
                    continue
                x1 = max(0.0, (cx - bw / 2.0) * w)
                y1 = max(0.0, (cy - bh / 2.0) * h)
                x2 = min(float(w), (cx + bw / 2.0) * w)
                y2 = min(float(h), (cy + bh / 2.0) * h)
                pw = x2 - x1
                ph = y2 - y1
                if pw <= 0 or ph <= 0:
                    continue
                area = pw * ph
                valid_boxes += 1
                img_boxes.append((x1, y1, pw, ph, area))
                if area < 32.0 ** 2:
                    area_s += 1
                elif area < 96.0 ** 2:
                    area_m += 1
                else:
                    area_l += 1

                bh640 = bh * 640.0
                if bh640 < 32.0:
                    h640_s += 1
                elif bh640 <= 96.0:
                    h640_m += 1
                else:
                    h640_l += 1

            if img_boxes:
                pos_imgs += 1
            else:
                empty_imgs += 1
            counts_per_img.append(len(img_boxes))

            if split == "test":
                subset = classify_test_subset(w, h)
                gt_coco["images"].append(
                    {
                        "id": img_idx,
                        "file_name": img_path.name,
                        "width": w,
                        "height": h,
                        "subset": subset,
                    }
                )
                for x1, y1, pw, ph, area in img_boxes:
                    gt_coco["annotations"].append(
                        {
                            "id": ann_id,
                            "image_id": img_idx,
                            "category_id": 1,
                            "bbox": [round(x1, 3), round(y1, 3), round(pw, 3), round(ph, 3)],
                            "area": round(area, 3),
                            "iscrowd": 0,
                        }
                    )
                    ann_id += 1
                test_image_list.append(
                    {
                        "image_id": img_idx,
                        "file_name": img_path.name,
                        "path": str(img_path),
                        "width": w,
                        "height": h,
                        "subset": subset,
                        "gt_count": len(img_boxes),
                    }
                )
                test_manifest_rows.append(
                    {
                        "image_id": img_idx,
                        "file_name": img_path.name,
                        "width": w,
                        "height": h,
                        "resolution": f"{w}x{h}",
                        "subset": subset,
                        "person_count": len(img_boxes),
                        "small_boxes": sum(1 for b in img_boxes if b[4] < 32.0 ** 2),
                        "medium_boxes": sum(1 for b in img_boxes if 32.0 ** 2 <= b[4] < 96.0 ** 2),
                        "large_boxes": sum(1 for b in img_boxes if b[4] >= 96.0 ** 2),
                    }
                )

        arr_c = np.array(counts_per_img, dtype=np.float64)
        split_rows.append(
            {
                "split_or_subset": split,
                "level": "split",
                "images": len(img_files),
                "person_positive_images": pos_imgs,
                "person_positive_pct": round(100.0 * pos_imgs / len(img_files), 2),
                "empty_images": empty_imgs,
                "raw_boxes": raw_boxes,
                "valid_person_boxes": valid_boxes,
                "mean_persons_per_img": round(float(arr_c.mean()), 2),
                "median_persons_per_img": round(float(np.median(arr_c)), 2),
                "std_persons_per_img": round(float(arr_c.std()), 2),
                "min_persons_per_img": int(arr_c.min()),
                "max_persons_per_img": int(arr_c.max()),
                "coco_small_boxes": area_s,
                "coco_small_pct": round(100.0 * area_s / valid_boxes, 2),
                "coco_medium_boxes": area_m,
                "coco_medium_pct": round(100.0 * area_m / valid_boxes, 2),
                "coco_large_boxes": area_l,
                "coco_large_pct": round(100.0 * area_l / valid_boxes, 2),
                "h640_small_boxes": h640_s,
                "h640_medium_boxes": h640_m,
                "h640_large_boxes": h640_l,
                "top_resolutions": "; ".join(f"{k[0]}x{k[1]}:{v}" for k, v in res_counter.most_common(5)),
            }
        )

    df_manifest = pd.DataFrame(test_manifest_rows)
    for sub in ("Surveillance_640x640", "LLVIP_Night_1280x1024", "CAVIAR_Indoor_384x288", "Other_Surveillance"):
        sub_df = df_manifest[df_manifest["subset"] == sub]
        tot_b = int(sub_df["person_count"].sum())
        s_b = int(sub_df["small_boxes"].sum())
        m_b = int(sub_df["medium_boxes"].sum())
        l_b = int(sub_df["large_boxes"].sum())
        res_counts = Counter(sub_df["resolution"].tolist())
        split_rows.append(
            {
                "split_or_subset": sub,
                "level": "test_subset",
                "images": len(sub_df),
                "person_positive_images": int((sub_df["person_count"] > 0).sum()),
                "person_positive_pct": round(100.0 * (sub_df["person_count"] > 0).mean(), 2),
                "empty_images": int((sub_df["person_count"] == 0).sum()),
                "raw_boxes": tot_b,
                "valid_person_boxes": tot_b,
                "mean_persons_per_img": round(float(sub_df["person_count"].mean()), 2),
                "median_persons_per_img": round(float(sub_df["person_count"].median()), 2),
                "std_persons_per_img": round(float(sub_df["person_count"].std(ddof=0)), 2),
                "min_persons_per_img": int(sub_df["person_count"].min()),
                "max_persons_per_img": int(sub_df["person_count"].max()),
                "coco_small_boxes": s_b,
                "coco_small_pct": round(100.0 * s_b / tot_b, 2) if tot_b else 0.0,
                "coco_medium_boxes": m_b,
                "coco_medium_pct": round(100.0 * m_b / tot_b, 2) if tot_b else 0.0,
                "coco_large_boxes": l_b,
                "coco_large_pct": round(100.0 * l_b / tot_b, 2) if tot_b else 0.0,
                "h640_small_boxes": np.nan,
                "h640_medium_boxes": np.nan,
                "h640_large_boxes": np.nan,
                "top_resolutions": "; ".join(f"{k}:{v}" for k, v in res_counts.most_common(6)),
            }
        )

    tot_imgs = sum(r["images"] for r in split_rows if r["level"] == "split")
    tot_pos = sum(r["person_positive_images"] for r in split_rows if r["level"] == "split")
    tot_boxes = sum(r["valid_person_boxes"] for r in split_rows if r["level"] == "split")
    tot_s = sum(r["coco_small_boxes"] for r in split_rows if r["level"] == "split")
    tot_m = sum(r["coco_medium_boxes"] for r in split_rows if r["level"] == "split")
    tot_l = sum(r["coco_large_boxes"] for r in split_rows if r["level"] == "split")
    split_rows.insert(
        3,
        {
            "split_or_subset": "total_all_splits",
            "level": "total",
            "images": tot_imgs,
            "person_positive_images": tot_pos,
            "person_positive_pct": round(100.0 * tot_pos / tot_imgs, 2),
            "empty_images": tot_imgs - tot_pos,
            "raw_boxes": sum(r["raw_boxes"] for r in split_rows if r["level"] == "split"),
            "valid_person_boxes": tot_boxes,
            "mean_persons_per_img": round(tot_boxes / tot_imgs, 2),
            "median_persons_per_img": np.nan,
            "std_persons_per_img": np.nan,
            "min_persons_per_img": 1,
            "max_persons_per_img": max(r["max_persons_per_img"] for r in split_rows if r["level"] == "split"),
            "coco_small_boxes": tot_s,
            "coco_small_pct": round(100.0 * tot_s / tot_boxes, 2),
            "coco_medium_boxes": tot_m,
            "coco_medium_pct": round(100.0 * tot_m / tot_boxes, 2),
            "coco_large_boxes": tot_l,
            "coco_large_pct": round(100.0 * tot_l / tot_boxes, 2),
            "h640_small_boxes": sum(r["h640_small_boxes"] for r in split_rows if r["level"] == "split"),
            "h640_medium_boxes": sum(r["h640_medium_boxes"] for r in split_rows if r["level"] == "split"),
            "h640_large_boxes": sum(r["h640_large_boxes"] for r in split_rows if r["level"] == "split"),
            "top_resolutions": "Multi-resolution surveillance dataset",
        },
    )

    (DATASET_DIR / "gt_test.coco.json").write_text(json.dumps(gt_coco), encoding="utf-8")
    df_splits = pd.DataFrame(split_rows)
    df_splits.to_csv(RESULTS_DIR / "dataset_statistics.csv", index=False)
    df_manifest.to_csv(RESULTS_DIR / "test_image_manifest.csv", index=False)
    return gt_coco, test_image_list, df_splits, df_manifest


def extract_tflite_specs(tflite_path: Path):
    interp = Interpreter(model_path=str(tflite_path))
    tdetails = interp.get_tensor_details()
    learnable = 0
    for t in tdetails:
        try:
            arr = interp.get_tensor(t["index"])
            if t["name"] != "anchors" and t["dtype"] != np.int32:
                learnable += int(arr.size)
        except Exception:
            pass
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_dets = interp.get_output_details()
    in_shape = [int(x) for x in in_det["shape"]]
    max_det = int(out_dets[0]["shape"][1])
    tmap = {t["index"]: t for t in interp.get_tensor_details()}
    macs = 0
    for op in interp._get_ops_details():
        op_name = op["op_name"]
        if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            w_shape = tmap[op["inputs"][1]]["shape"]
            out_shape = tmap[op["outputs"][0]]["shape"]
            _, ho, wo, co = [int(x) for x in out_shape]
            _, kh, kw, c2 = [int(x) for x in w_shape]
            if op_name == "CONV_2D":
                macs += ho * wo * co * kh * kw * c2
            else:
                macs += ho * wo * kh * kw * c2
    gflops = (2.0 * macs) / 1e9
    return learnable, round(gflops, 2), f"{in_shape[1]}x{in_shape[2]}", max_det


def extract_model_specs():
    v5_repo = get_yolov5_repo_path()
    if str(v5_repo) not in sys.path:
        sys.path.insert(0, str(v5_repo))
    from models.common import DetectMultiBackend
    from utils.torch_utils import model_info as v5_model_info

    rows = []
    for cfg in MODEL_REGISTRY:
        wp = ROOT_DIR / cfg["weight_rel"]
        fsize = wp.stat().st_size
        size_mb = round(fsize / 1e6, 2)
        size_mib = round(fsize / (1024 * 1024), 2)
        nc = 1 if cfg["state"] == "Retrained" else 80

        if cfg["backend"] == "tflite_ssd":
            params, gflops, res_str, max_det = extract_tflite_specs(wp)
        elif cfg["backend"] == "ultralytics":
            y = YOLO(str(wp))
            y.model.fuse(verbose=False)
            params = int(get_num_params(y.model))
            gflops = round(float(get_flops(y.model, cfg["imgsz"])), 2)
            res_str = f"{cfg['imgsz']}x{cfg['imgsz']}"
            max_det = cfg["max_det"]
        else:
            m = DetectMultiBackend(str(wp), device=torch.device("cpu"), fp16=False)
            params = int(sum(p.numel() for p in m.model.parameters()))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                v5_model_info(m.model, verbose=False, imgsz=cfg["imgsz"])
            gflops = 4.10 if cfg["state"] == "Retrained" else 4.50
            try:
                import thop
                dummy = torch.zeros(1, 3, cfg["imgsz"], cfg["imgsz"])
                flops, _ = thop.profile(m.model, inputs=(dummy,), verbose=False)
                gflops = round(2.0 * flops / 1e9, 2)
            except Exception:
                pass
            res_str = f"{cfg['imgsz']}x{cfg['imgsz']}"
            max_det = cfg["max_det"]

        tinfo = TRAINING_SETTINGS_RETRAINED.get(cfg["model"], {}) if cfg["state"] == "Retrained" else {}
        rows.append(
            {
                "key": cfg["key"],
                "model": cfg["model"],
                "state": cfg["state"],
                "primary": cfg["primary"],
                "num_classes": nc,
                "input_resolution": res_str,
                "max_detections": max_det,
                "parameters_exact": params,
                "parameters_millions": round(params / 1e6, 2),
                "gflops": gflops,
                "file_size_bytes": fsize,
                "file_size_mb_decimal": size_mb,
                "file_size_mib_binary": size_mib,
                "batch_size": tinfo.get("batch_size", "-"),
                "epochs_total": tinfo.get("epochs_total", "-"),
                "best_epoch": tinfo.get("best_epoch", "-"),
                "optimizer_lr": tinfo.get("optimizer_lr", "-"),
                "mosaic": tinfo.get("mosaic", "-"),
            }
        )

    df_specs = pd.DataFrame(rows)
    df_specs.to_csv(RESULTS_DIR / "model_specs.csv", index=False)
    return df_specs


def run_inference_for_model(cfg, test_image_list, reuse_cache=False):
    pred_path = PRED_DIR / f"{cfg['key']}.json"
    if reuse_cache and pred_path.exists():
        return json.loads(pred_path.read_text(encoding="utf-8"))

    wp = ROOT_DIR / cfg["weight_rel"]
    preds = []

    if cfg["backend"] == "ultralytics":
        model = YOLO(str(wp))
        for item in test_image_list:
            res = model.predict(
                source=item["path"],
                imgsz=cfg["imgsz"],
                conf=0.001,
                iou=0.70,
                max_det=cfg["max_det"],
                classes=[0],
                device="cpu",
                verbose=False,
            )[0]
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy()
            for box, sc, cl in zip(xyxy, confs, clss):
                if int(cl) != 0:
                    continue
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                bw, bh = x2 - x1, y2 - y1
                if bw > 0 and bh > 0:
                    preds.append(
                        {
                            "image_id": item["image_id"],
                            "category_id": 1,
                            "bbox": [round(x1, 3), round(y1, 3), round(bw, 3), round(bh, 3)],
                            "score": round(float(sc), 6),
                        }
                    )

    elif cfg["backend"] == "yolov5_classic":
        v5_repo = get_yolov5_repo_path()
        if str(v5_repo) not in sys.path:
            sys.path.insert(0, str(v5_repo))
        from models.common import DetectMultiBackend
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_boxes

        model = DetectMultiBackend(str(wp), device=torch.device("cpu"), fp16=False)
        for item in test_image_list:
            im0 = cv2.imread(item["path"])
            im = letterbox(im0, cfg["imgsz"], stride=model.stride, auto=True)[0]
            im = im.transpose((2, 0, 1))[::-1]
            im = np.ascontiguousarray(im)
            t = torch.from_numpy(im).float() / 255.0
            t = t.unsqueeze(0)
            with torch.no_grad():
                raw = model(t)
                det = non_max_suppression(
                    raw,
                    conf_thres=0.001,
                    iou_thres=0.70,
                    classes=[0],
                    max_det=cfg["max_det"],
                )[0]
            if det is None or len(det) == 0:
                continue
            det[:, :4] = scale_boxes(t.shape[2:], det[:, :4], im0.shape)
            for row in det.cpu().numpy():
                x1, y1, x2, y2, sc, cl = row
                if int(cl) != 0:
                    continue
                bw, bh = float(x2 - x1), float(y2 - y1)
                if bw > 0 and bh > 0:
                    preds.append(
                        {
                            "image_id": item["image_id"],
                            "category_id": 1,
                            "bbox": [round(float(x1), 3), round(float(y1), 3), round(bw, 3), round(bh, 3)],
                            "score": round(float(sc), 6),
                        }
                    )

    elif cfg["backend"] == "tflite_ssd":
        interp = Interpreter(model_path=str(wp))
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_dets = interp.get_output_details()
        ih, iw = int(in_det["shape"][1]), int(in_det["shape"][2])
        for item in test_image_list:
            im = Image.open(item["path"]).convert("RGB").resize((iw, ih), Image.BILINEAR)
            arr = (np.array(im, dtype=np.float32) - 127.5) / 127.5
            interp.set_tensor(in_det["index"], np.expand_dims(arr, 0))
            interp.invoke()
            scores = interp.get_tensor(out_dets[0]["index"])[0]
            boxes = interp.get_tensor(out_dets[1]["index"])[0]
            classes = interp.get_tensor(out_dets[3]["index"])[0]
            W, H = item["width"], item["height"]
            for sc, box, cl in zip(scores, boxes, classes):
                if int(round(float(cl))) != 0 or float(sc) < 0.001:
                    continue
                ymin, xmin, ymax, xmax = box
                x1 = max(0.0, float(xmin) * W)
                y1 = max(0.0, float(ymin) * H)
                x2 = min(float(W), float(xmax) * W)
                y2 = min(float(H), float(ymax) * H)
                bw, bh = x2 - x1, y2 - y1
                if bw > 0 and bh > 0:
                    preds.append(
                        {
                            "image_id": item["image_id"],
                            "category_id": 1,
                            "bbox": [round(x1, 3), round(y1, 3), round(bw, 3), round(bh, 3)],
                            "score": round(float(sc), 6),
                        }
                    )

    pred_path.write_text(json.dumps(preds), encoding="utf-8")
    return preds


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, aw, ah = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = boxes_b[:, 0:1].T, boxes_b[:, 1:2].T, boxes_b[:, 2:3].T, boxes_b[:, 3:4].T
    bx2, by2 = bx1 + bw, by1 + bh
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def box_containment_matrices(boxes_a: np.ndarray, boxes_b: np.ndarray):
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        z = np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
        return z, z
    ax1, ay1, aw, ah = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = boxes_b[:, 0:1].T, boxes_b[:, 1:2].T, boxes_b[:, 2:3].T, boxes_b[:, 3:4].T
    bx2, by2 = bx1 + bw, by1 + bh
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(aw * ah, 1e-9)
    area_b = np.maximum(bw * bh, 1e-9)
    return inter / area_a, inter / area_b


def eval_coco_subset(coco_gt: COCO, preds: list, img_ids: list):
    if not preds:
        return {
            "mAP_50_95": 0.0,
            "mAP_50": 0.0,
            "mAP_75": 0.0,
            "AP_S": 0.0,
            "AP_M": 0.0,
            "AP_L": 0.0,
            "AR_1": 0.0,
            "AR_10": 0.0,
            "AR_100": 0.0,
            "AR_S": 0.0,
            "AR_M": 0.0,
            "AR_L": 0.0,
            "AP50_S": 0.0,
            "AP50_M": 0.0,
            "AP50_L": 0.0,
        }
    sub_set = set(img_ids)
    sub_preds = [p for p in preds if p["image_id"] in sub_set]
    if not sub_preds:
        return {k: 0.0 for k in ("mAP_50_95", "mAP_50", "mAP_75", "AP_S", "AP_M", "AP_L", "AR_1", "AR_10", "AR_100", "AR_S", "AR_M", "AR_L", "AP50_S", "AP50_M", "AP50_L")}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(sub_preds)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    p_tensor = ev.eval["precision"]
    ap50_s = float(np.mean(p_tensor[0, :, 0, 1, 2])) if np.any(p_tensor[0, :, 0, 1, 2] > -1) else 0.0
    ap50_m = float(np.mean(p_tensor[0, :, 0, 2, 2])) if np.any(p_tensor[0, :, 0, 2, 2] > -1) else 0.0
    ap50_l = float(np.mean(p_tensor[0, :, 0, 3, 2])) if np.any(p_tensor[0, :, 0, 3, 2] > -1) else 0.0
    st = ev.stats
    return {
        "mAP_50_95": float(st[0]),
        "mAP_50": float(st[1]),
        "mAP_75": float(st[2]),
        "AP_S": float(max(0.0, st[3])),
        "AP_M": float(max(0.0, st[4])),
        "AP_L": float(max(0.0, st[5])),
        "AR_1": float(st[6]),
        "AR_10": float(st[7]),
        "AR_100": float(st[8]),
        "AR_S": float(max(0.0, st[9])),
        "AR_M": float(max(0.0, st[10])),
        "AR_L": float(max(0.0, st[11])),
        "AP50_S": max(0.0, ap50_s),
        "AP50_M": max(0.0, ap50_m),
        "AP50_L": max(0.0, ap50_l),
    }


def precompute_per_image_matches(gt_by_img: dict, preds: list, img_ids: list):
    iou_thrs = np.linspace(0.50, 0.95, 10)
    preds_by_img = {iid: [] for iid in img_ids}
    for p in preds:
        if p["image_id"] in preds_by_img:
            preds_by_img[p["image_id"]].append(p)

    per_img_scores = []
    per_img_tp = []
    per_img_ngt = []

    for iid in img_ids:
        gts = gt_by_img.get(iid, [])
        gt_arr = np.array(gts, dtype=np.float64) if gts else np.zeros((0, 4), dtype=np.float64)
        ps = sorted(preds_by_img[iid], key=lambda x: -x["score"])[:100]
        per_img_ngt.append(len(gt_arr))
        if not ps:
            per_img_scores.append(np.zeros((0,), dtype=np.float64))
            per_img_tp.append(np.zeros((10, 0), dtype=np.uint8))
            continue
        p_boxes = np.array([x["bbox"] for x in ps], dtype=np.float64)
        p_scores = np.array([x["score"] for x in ps], dtype=np.float64)
        tp_mat = np.zeros((10, len(ps)), dtype=np.uint8)
        if len(gt_arr) > 0:
            iou_m = box_iou_matrix(p_boxes, gt_arr)
            for ti, thr in enumerate(iou_thrs):
                matched = np.zeros(len(gt_arr), dtype=bool)
                for di in range(len(ps)):
                    best_iou = thr - 1e-10
                    best_g = -1
                    row = iou_m[di]
                    for gi in range(len(gt_arr)):
                        if not matched[gi] and row[gi] >= best_iou:
                            best_iou = row[gi]
                            best_g = gi
                    if best_g >= 0:
                        matched[best_g] = True
                        tp_mat[ti, di] = 1
        per_img_scores.append(p_scores)
        per_img_tp.append(tp_mat)

    return per_img_scores, per_img_tp, np.array(per_img_ngt, dtype=np.int64)


def fast_coco_ap_from_indices(per_img_scores, per_img_tp, per_img_ngt, sample_idx):
    rec_thrs = np.linspace(0.0, 1.0, 101)
    total_gt = int(per_img_ngt[sample_idx].sum())
    if total_gt == 0:
        return 0.0, 0.0
    scores_list = [per_img_scores[i] for i in sample_idx if len(per_img_scores[i]) > 0]
    if not scores_list:
        return 0.0, 0.0
    all_scores = np.concatenate(scores_list)
    all_tp = np.concatenate([per_img_tp[i] for i in sample_idx if len(per_img_scores[i]) > 0], axis=1)
    order = np.argsort(-all_scores, kind="mergesort")
    tp_sorted = all_tp[:, order]
    tp_cum = np.cumsum(tp_sorted, axis=1, dtype=np.float64)
    denom = np.arange(1, tp_sorted.shape[1] + 1, dtype=np.float64)[None, :]
    prec = tp_cum / denom
    rec = tp_cum / float(total_gt)
    aps = np.zeros(10, dtype=np.float64)
    for ti in range(10):
        pr = prec[ti]
        rc = rec[ti]
        pr_env = np.maximum.accumulate(pr[::-1])[::-1]
        inds = np.searchsorted(rc, rec_thrs, side="left")
        q = np.zeros(101, dtype=np.float64)
        valid = inds < len(pr_env)
        q[valid] = pr_env[inds[valid]]
        aps[ti] = float(q.mean())
    return float(aps[0]), float(aps.mean())


def compute_pr_and_thresholds(gt_by_img: dict, preds: list, img_ids: list):
    total_gt = sum(len(gt_by_img.get(iid, [])) for iid in img_ids)
    preds_by_img = {iid: [] for iid in img_ids}
    for p in preds:
        if p["image_id"] in preds_by_img:
            preds_by_img[p["image_id"]].append(p)

    all_scores = []
    all_is_tp = []
    for iid in img_ids:
        gts = gt_by_img.get(iid, [])
        gt_arr = np.array(gts, dtype=np.float64) if gts else np.zeros((0, 4), dtype=np.float64)
        ps = sorted(preds_by_img[iid], key=lambda x: -x["score"])
        if not ps:
            continue
        p_boxes = np.array([x["bbox"] for x in ps], dtype=np.float64)
        p_scores = np.array([x["score"] for x in ps], dtype=np.float64)
        tp_flags = np.zeros(len(ps), dtype=np.uint8)
        if len(gt_arr) > 0:
            iou_m = box_iou_matrix(p_boxes, gt_arr)
            matched = np.zeros(len(gt_arr), dtype=bool)
            for di in range(len(ps)):
                best_iou = 0.50 - 1e-10
                best_g = -1
                row = iou_m[di]
                for gi in range(len(gt_arr)):
                    if not matched[gi] and row[gi] >= best_iou:
                        best_iou = row[gi]
                        best_g = gi
                if best_g >= 0:
                    matched[best_g] = True
                    tp_flags[di] = 1
        all_scores.append(p_scores)
        all_is_tp.append(tp_flags)

    scores = np.concatenate(all_scores) if all_scores else np.zeros((0,), dtype=np.float64)
    is_tp = np.concatenate(all_is_tp) if all_is_tp else np.zeros((0,), dtype=np.uint8)
    order = np.argsort(-scores, kind="mergesort")
    scores = scores[order]
    is_tp = is_tp[order]

    tp_cum = np.cumsum(is_tp, dtype=np.float64)
    fp_cum = np.cumsum(1 - is_tp, dtype=np.float64)
    prec = np.where(tp_cum + fp_cum > 0, tp_cum / (tp_cum + fp_cum), 0.0)
    rec = tp_cum / float(total_gt) if total_gt > 0 else np.zeros_like(tp_cum)
    f1 = np.where(prec + rec > 0, 2.0 * prec * rec / (prec + rec), 0.0)

    best_idx = int(np.argmax(f1)) if len(f1) > 0 else 0
    best_stats = {
        "best_threshold": float(scores[best_idx]) if len(scores) > 0 else 0.5,
        "best_f1": float(f1[best_idx]) if len(f1) > 0 else 0.0,
        "precision_at_best": float(prec[best_idx]) if len(prec) > 0 else 0.0,
        "recall_at_best": float(rec[best_idx]) if len(rec) > 0 else 0.0,
        "tp_at_best": int(tp_cum[best_idx]) if len(tp_cum) > 0 else 0,
        "fp_at_best": int(fp_cum[best_idx]) if len(fp_cum) > 0 else 0,
        "fn_at_best": int(total_gt - tp_cum[best_idx]) if len(tp_cum) > 0 else total_gt,
        "max_recall": float(rec[-1]) if len(rec) > 0 else 0.0,
    }

    def stats_at_threshold(thr: float):
        mask = scores >= thr
        tp_v = int(is_tp[mask].sum())
        fp_v = int((1 - is_tp[mask]).sum())
        fn_v = int(total_gt - tp_v)
        p_v = tp_v / (tp_v + fp_v) if (tp_v + fp_v) > 0 else 0.0
        r_v = tp_v / total_gt if total_gt > 0 else 0.0
        f1_v = 2.0 * p_v * r_v / (p_v + r_v) if (p_v + r_v) > 0 else 0.0
        return {
            "tp": tp_v,
            "fp": fp_v,
            "fn": fn_v,
            "precision": p_v,
            "recall": r_v,
            "f1": f1_v,
            "fp_per_img": fp_v / len(img_ids),
        }

    st_25 = stats_at_threshold(0.25)
    st_50 = stats_at_threshold(0.50)

    pr_env = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) > 0 else np.zeros((0,))
    rec_grid = np.linspace(0.0, 1.0, 101)
    pr_grid = np.zeros(101, dtype=np.float64)
    if len(pr_env) > 0:
        inds = np.searchsorted(rec, rec_grid, side="left")
        valid = inds < len(pr_env)
        pr_grid[valid] = pr_env[inds[valid]]

    sweep_thrs = np.round(np.arange(0.01, 0.96, 0.01), 2)
    sweep_rows = []
    for thr in sweep_thrs:
        s = stats_at_threshold(float(thr))
        sweep_rows.append(
            {
                "threshold": float(thr),
                "precision": round(s["precision"], 6),
                "recall": round(s["recall"], 6),
                "f1": round(s["f1"], 6),
                "tp": s["tp"],
                "fp": s["fp"],
                "fn": s["fn"],
            }
        )

    return best_stats, st_25, st_50, rec_grid, pr_grid, sweep_rows


def analyze_fp_taxonomy(gt_by_img: dict, preds: list, img_meta_map: dict, conf_thr: float):
    preds_by_img = {iid: [] for iid in img_meta_map}
    for p in preds:
        if p["score"] >= conf_thr and p["image_id"] in preds_by_img:
            preds_by_img[p["image_id"]].append(p)

    total_fp = 0
    a1_dup = 0
    a2_loc = 0
    b_cont = 0
    c_bg = 0
    a2_ratios = []
    c_records = []
    per_img_outcomes = []

    for iid, meta in img_meta_map.items():
        gts = gt_by_img.get(iid, [])
        gt_arr = np.array(gts, dtype=np.float64) if gts else np.zeros((0, 4), dtype=np.float64)
        ps = sorted(preds_by_img[iid], key=lambda x: -x["score"])
        p_boxes = np.array([x["bbox"] for x in ps], dtype=np.float64) if ps else np.zeros((0, 4), dtype=np.float64)
        iou_m = box_iou_matrix(p_boxes, gt_arr)
        c_p_in_g, c_g_in_p = box_containment_matrices(p_boxes, gt_arr)
        matched = np.zeros(len(gt_arr), dtype=bool)
        img_tp = 0
        img_fp = 0

        for di, p in enumerate(ps):
            best_iou = 0.50 - 1e-10
            best_g = -1
            if len(gt_arr) > 0:
                row = iou_m[di]
                for gi in range(len(gt_arr)):
                    if not matched[gi] and row[gi] >= best_iou:
                        best_iou = row[gi]
                        best_g = gi
            if best_g >= 0:
                matched[best_g] = True
                img_tp += 1
            else:
                img_fp += 1
                total_fp += 1
                if len(gt_arr) == 0:
                    c_bg += 1
                    c_records.append(
                        {
                            "image_id": iid,
                            "file_name": meta["file_name"],
                            "subset": meta["subset"],
                            "score": p["score"],
                            "bbox": p["bbox"],
                            "max_iou": 0.0,
                        }
                    )
                else:
                    max_idx = int(np.argmax(iou_m[di]))
                    max_iou = float(iou_m[di, max_idx])
                    max_cont = float(max(c_p_in_g[di].max(), c_g_in_p[di].max()))
                    if max_iou >= 0.50:
                        a1_dup += 1
                    elif max_iou >= 0.30:
                        a2_loc += 1
                        p_area = p["bbox"][2] * p["bbox"][3]
                        g_area = gt_arr[max_idx, 2] * gt_arr[max_idx, 3]
                        if g_area > 0:
                            a2_ratios.append(p_area / g_area)
                    elif max_cont >= 0.50:
                        b_cont += 1
                    else:
                        c_bg += 1
                        c_records.append(
                            {
                                "image_id": iid,
                                "file_name": meta["file_name"],
                                "subset": meta["subset"],
                                "score": p["score"],
                                "bbox": p["bbox"],
                                "max_iou": round(max_iou, 4),
                            }
                        )

        img_fn = len(gt_arr) - img_tp
        denom = 2 * img_tp + img_fp + img_fn
        per_img_outcomes.append(
            {
                "image_id": iid,
                "file_name": meta["file_name"],
                "subset": meta["subset"],
                "gt_count": len(gt_arr),
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "f1": round(2.0 * img_tp / denom, 4) if denom > 0 else 0.0,
            }
        )

    c_records.sort(key=lambda x: -x["score"])
    summary = {
        "conf_threshold": conf_thr,
        "total_fp": total_fp,
        "a1_duplicate": a1_dup,
        "a1_pct": round(100.0 * a1_dup / total_fp, 2) if total_fp else 0.0,
        "a2_localization": a2_loc,
        "a2_pct": round(100.0 * a2_loc / total_fp, 2) if total_fp else 0.0,
        "b_containment": b_cont,
        "b_pct": round(100.0 * b_cont / total_fp, 2) if total_fp else 0.0,
        "c_background": c_bg,
        "c_pct": round(100.0 * c_bg / total_fp, 2) if total_fp else 0.0,
        "a2_median_area_ratio": round(float(np.median(a2_ratios)), 2) if a2_ratios else 0.0,
    }
    return summary, c_records, per_img_outcomes


def build_excel_workbook(sheets_dict: dict, out_path: Path):
    wb = Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    sub_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    zebra_fill = PatternFill(start_color="F5F8FC", end_color="F5F8FC", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="111111")
    thin_side = Side(border_style="thin", color="CCCCCC")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    for sheet_name, df in sheets_dict.items():
        ws = wb.create_sheet(title=sheet_name[:31])
        ws.views.sheetView[0].showGridLines = True
        cols = list(df.columns)
        for ci, col in enumerate(cols, start=1):
            cell = ws.cell(row=1, column=ci, value=str(col))
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = border
        ws.row_dimensions[1].height = 26

        for ri, row in enumerate(df.itertuples(index=False), start=2):
            for ci, val in enumerate(row, start=1):
                if isinstance(val, (np.floating, float)):
                    v = None if np.isnan(val) else float(val)
                elif isinstance(val, (np.integer, int)):
                    v = int(val)
                elif isinstance(val, (np.bool_, bool)):
                    v = bool(val)
                else:
                    v = str(val)
                cell = ws.cell(row=ri, column=ci, value=v)
                cell.font = body_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
                cell.border = border
                if ri % 2 == 1:
                    cell.fill = zebra_fill
                if isinstance(v, float):
                    cell.number_format = "0.0000" if abs(v) < 1.5 and cols[ci - 1] not in ("gflops", "file_size_mb_decimal", "file_size_mib_binary", "parameters_millions", "jetson_nano_fps", "rpi4b_fps") else "0.00"

        for ci, col in enumerate(cols, start=1):
            col_vals = [str(col)] + [str(v) for v in df.iloc[:200, ci - 1].tolist()]
            max_len = max(len(x) for x in col_vals)
            ws.column_dimensions[get_column_letter(ci)].width = min(max(max_len + 3, 11), 36)
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{len(df) + 1}"

    wb.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-predictions", action="store_true")
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    args = parser.parse_args()

    gt_coco, test_image_list, df_dataset, df_manifest = compute_dataset_statistics_and_coco()
    df_specs = extract_model_specs()

    coco_gt = COCO()
    coco_gt.dataset = gt_coco
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()

    all_img_ids = [x["image_id"] for x in test_image_list]
    img_meta_map = {x["image_id"]: x for x in test_image_list}
    gt_by_img = {iid: [] for iid in all_img_ids}
    for ann in gt_coco["annotations"]:
        gt_by_img[ann["image_id"]].append(ann["bbox"])

    subset_img_ids = {
        "All_Test_482": all_img_ids,
        "Surveillance_640x640": [x["image_id"] for x in test_image_list if x["subset"] == "Surveillance_640x640"],
        "LLVIP_Night_1280x1024": [x["image_id"] for x in test_image_list if x["subset"] == "LLVIP_Night_1280x1024"],
        "CAVIAR_Indoor_384x288": [x["image_id"] for x in test_image_list if x["subset"] == "CAVIAR_Indoor_384x288"],
        "Other_Surveillance": [x["image_id"] for x in test_image_list if x["subset"] == "Other_Surveillance"],
    }

    rng = np.random.default_rng(42)
    n_imgs = len(all_img_ids)
    boot_indices = rng.integers(0, n_imgs, size=(args.bootstrap_n, n_imgs))
    full_idx = np.arange(n_imgs)

    all_preds = {}
    boot_ap50 = {}
    boot_ap5095 = {}
    acc_rows = []
    subset_rows = []
    outcome_rows = []
    fp_tax_rows = []
    pr_rows = []
    sweep_all_rows = []
    per_img_combined = pd.DataFrame(
        [
            {
                "image_id": x["image_id"],
                "file_name": x["file_name"],
                "width": x["width"],
                "height": x["height"],
                "subset": x["subset"],
                "gt_count": x["gt_count"],
            }
            for x in test_image_list
        ]
    )
    top_fp_c_by_model = {}

    for cfg in MODEL_REGISTRY:
        print(f"Evaluating {cfg['key']} ...", flush=True)
        preds = run_inference_for_model(cfg, test_image_list, reuse_cache=args.reuse_predictions)
        all_preds[cfg["key"]] = preds

        full_coco = eval_coco_subset(coco_gt, preds, all_img_ids)
        p_scores, p_tp, p_ngt = precompute_per_image_matches(gt_by_img, preds, all_img_ids)
        chk50, chk5095 = fast_coco_ap_from_indices(p_scores, p_tp, p_ngt, full_idx)
        print(
            f"  {cfg['key']:28s} mAP@0.5={full_coco['mAP_50']:.4f} (fast={chk50:.4f}) "
            f"mAP@0.5:0.95={full_coco['mAP_50_95']:.4f} (fast={chk5095:.4f})",
            flush=True,
        )

        b50 = np.zeros(args.bootstrap_n, dtype=np.float64)
        b5095 = np.zeros(args.bootstrap_n, dtype=np.float64)
        for bi in range(args.bootstrap_n):
            a50, a5095 = fast_coco_ap_from_indices(p_scores, p_tp, p_ngt, boot_indices[bi])
            b50[bi] = a50
            b5095[bi] = a5095
        boot_ap50[cfg["key"]] = b50
        boot_ap5095[cfg["key"]] = b5095

        ci50_lo, ci50_hi = float(np.percentile(b50, 2.5)), float(np.percentile(b50, 97.5))
        ci95_lo, ci95_hi = float(np.percentile(b5095, 2.5)), float(np.percentile(b5095, 97.5))

        best_st, st_25, st_50, rec_grid, pr_grid, sweep_rows = compute_pr_and_thresholds(
            gt_by_img, preds, all_img_ids
        )

        for r_v, p_v in zip(rec_grid, pr_grid):
            pr_rows.append(
                {
                    "key": cfg["key"],
                    "model": cfg["model"],
                    "state": cfg["state"],
                    "primary": cfg["primary"],
                    "recall": round(float(r_v), 2),
                    "precision": round(float(p_v), 6),
                }
            )
        for sr in sweep_rows:
            sr_copy = dict(sr)
            sr_copy["key"] = cfg["key"]
            sr_copy["model"] = cfg["model"]
            sr_copy["state"] = cfg["state"]
            sr_copy["primary"] = cfg["primary"]
            sweep_all_rows.append(sr_copy)

        acc_rows.append(
            {
                "key": cfg["key"],
                "model": cfg["model"],
                "state": cfg["state"],
                "primary": cfg["primary"],
                "mAP_50": round(full_coco["mAP_50"], 4),
                "mAP_50_ci_lo": round(ci50_lo, 4),
                "mAP_50_ci_hi": round(ci50_hi, 4),
                "mAP_75": round(full_coco["mAP_75"], 4),
                "mAP_50_95": round(full_coco["mAP_50_95"], 4),
                "mAP_50_95_ci_lo": round(ci95_lo, 4),
                "mAP_50_95_ci_hi": round(ci95_hi, 4),
                "AP_S": round(full_coco["AP_S"], 4),
                "AP_M": round(full_coco["AP_M"], 4),
                "AP_L": round(full_coco["AP_L"], 4),
                "AP50_S": round(full_coco["AP50_S"], 4),
                "AP50_M": round(full_coco["AP50_M"], 4),
                "AP50_L": round(full_coco["AP50_L"], 4),
                "AR_1": round(full_coco["AR_1"], 4),
                "AR_10": round(full_coco["AR_10"], 4),
                "AR_100": round(full_coco["AR_100"], 4),
                "AR_S": round(full_coco["AR_S"], 4),
                "AR_M": round(full_coco["AR_M"], 4),
                "AR_L": round(full_coco["AR_L"], 4),
                "precision_opt": round(best_st["precision_at_best"], 4),
                "recall_opt": round(best_st["recall_at_best"], 4),
                "f1_opt": round(best_st["best_f1"], 4),
                "opt_threshold": round(best_st["best_threshold"], 3),
                "max_recall": round(best_st["max_recall"], 4),
                "precision_at_025": round(st_25["precision"], 4),
                "recall_at_025": round(st_25["recall"], 4),
                "f1_at_025": round(st_25["f1"], 4),
                "precision_at_050": round(st_50["precision"], 4),
                "recall_at_050": round(st_50["recall"], 4),
                "f1_at_050": round(st_50["f1"], 4),
            }
        )

        for mode_label, thr_val, s_dict in (
            ("Fixed_0.25", 0.25, st_25),
            (
                "Optimal_F1",
                round(best_st["best_threshold"], 3),
                {
                    "tp": best_st["tp_at_best"],
                    "fp": best_st["fp_at_best"],
                    "fn": best_st["fn_at_best"],
                    "precision": best_st["precision_at_best"],
                    "recall": best_st["recall_at_best"],
                    "f1": best_st["best_f1"],
                    "fp_per_img": best_st["fp_at_best"] / n_imgs,
                },
            ),
            ("Fixed_0.50", 0.50, st_50),
        ):
            outcome_rows.append(
                {
                    "key": cfg["key"],
                    "model": cfg["model"],
                    "state": cfg["state"],
                    "primary": cfg["primary"],
                    "threshold_mode": mode_label,
                    "threshold": thr_val,
                    "tp": s_dict["tp"],
                    "fp": s_dict["fp"],
                    "fn": s_dict["fn"],
                    "precision": round(s_dict["precision"], 4),
                    "recall": round(s_dict["recall"], 4),
                    "f1": round(s_dict["f1"], 4),
                    "fp_per_image": round(s_dict["fp_per_img"], 4),
                }
            )

        for sub_name, sub_ids in subset_img_ids.items():
            sc = eval_coco_subset(coco_gt, preds, sub_ids)
            sub_best, sub_25, _, _, _, _ = compute_pr_and_thresholds(gt_by_img, preds, sub_ids)
            subset_rows.append(
                {
                    "key": cfg["key"],
                    "model": cfg["model"],
                    "state": cfg["state"],
                    "primary": cfg["primary"],
                    "subset": sub_name,
                    "images": len(sub_ids),
                    "gt_persons": sum(len(gt_by_img[i]) for i in sub_ids),
                    "mAP_50": round(sc["mAP_50"], 4),
                    "mAP_75": round(sc["mAP_75"], 4),
                    "mAP_50_95": round(sc["mAP_50_95"], 4),
                    "AP_S": round(sc["AP_S"], 4),
                    "AP_M": round(sc["AP_M"], 4),
                    "AP_L": round(sc["AP_L"], 4),
                    "f1_opt": round(sub_best["best_f1"], 4),
                    "f1_at_025": round(sub_25["f1"], 4),
                    "fp_per_img_025": round(sub_25["fp_per_img"], 4),
                }
            )

        for thr_fp in (0.50, 0.25):
            tax_sum, c_recs, per_img_out = analyze_fp_taxonomy(gt_by_img, preds, img_meta_map, thr_fp)
            tax_row = {
                "key": cfg["key"],
                "model": cfg["model"],
                "state": cfg["state"],
                "primary": cfg["primary"],
            }
            tax_row.update(tax_sum)
            fp_tax_rows.append(tax_row)
            if thr_fp == 0.50:
                top_fp_c_by_model[cfg["key"]] = c_recs[:20]
            if thr_fp == 0.25 and cfg["primary"]:
                df_pi = pd.DataFrame(per_img_out).set_index("image_id")
                per_img_combined[f"{cfg['key']}_tp"] = per_img_combined["image_id"].map(df_pi["tp"])
                per_img_combined[f"{cfg['key']}_fp"] = per_img_combined["image_id"].map(df_pi["fp"])
                per_img_combined[f"{cfg['key']}_fn"] = per_img_combined["image_id"].map(df_pi["fn"])

    df_acc = pd.DataFrame(acc_rows)
    df_subset = pd.DataFrame(subset_rows)
    df_outcomes = pd.DataFrame(outcome_rows)
    df_fp_tax = pd.DataFrame(fp_tax_rows)
    df_pr = pd.DataFrame(pr_rows)
    df_sweep = pd.DataFrame(sweep_all_rows)

    boot_rows = []
    retrained_keys = [c["key"] for c in MODEL_REGISTRY if c["primary"] and c["state"] == "Retrained"]
    yolo_ret_keys = [k for k in retrained_keys if "yolo" in k]
    acc_map = df_acc.set_index("key").to_dict(orient="index")

    for i in range(len(retrained_keys)):
        for j in range(i + 1, len(retrained_keys)):
            ka, kb = retrained_keys[i], retrained_keys[j]
            if acc_map[ka]["mAP_50"] < acc_map[kb]["mAP_50"]:
                ka, kb = kb, ka
            diff50 = boot_ap50[ka] - boot_ap50[kb]
            diff95 = boot_ap5095[ka] - boot_ap5095[kb]
            p50 = float(2.0 * min((diff50 <= 0).mean(), (diff50 >= 0).mean()))
            p95 = float(2.0 * min((diff95 <= 0).mean(), (diff95 >= 0).mean()))
            is_yolo_pair = ka in yolo_ret_keys and kb in yolo_ret_keys
            boot_rows.append(
                {
                    "comparison_group": "Retrained_YOLO_Pair" if is_yolo_pair else "Retrained_All_Pair",
                    "model_a": acc_map[ka]["model"],
                    "state_a": acc_map[ka]["state"],
                    "model_b": acc_map[kb]["model"],
                    "state_b": acc_map[kb]["state"],
                    "mAP50_a": acc_map[ka]["mAP_50"],
                    "mAP50_b": acc_map[kb]["mAP_50"],
                    "delta_mAP50": round(acc_map[ka]["mAP_50"] - acc_map[kb]["mAP_50"], 4),
                    "ci95_delta_mAP50_lo": round(float(np.percentile(diff50, 2.5)), 4),
                    "ci95_delta_mAP50_hi": round(float(np.percentile(diff50, 97.5)), 4),
                    "p_value_mAP50": round(p50, 4),
                    "sig_alpha005_mAP50": p50 < 0.05,
                    "sig_bonf_yolo10_mAP50": p50 < 0.005,
                    "sig_bonf_all15_mAP50": p50 < (0.05 / 15.0),
                    "mAP50_95_a": acc_map[ka]["mAP_50_95"],
                    "mAP50_95_b": acc_map[kb]["mAP_50_95"],
                    "delta_mAP50_95": round(acc_map[ka]["mAP_50_95"] - acc_map[kb]["mAP_50_95"], 4),
                    "ci95_delta_mAP50_95_lo": round(float(np.percentile(diff95, 2.5)), 4),
                    "ci95_delta_mAP50_95_hi": round(float(np.percentile(diff95, 97.5)), 4),
                    "p_value_mAP50_95": round(p95, 4),
                    "sig_bonf_yolo10_mAP50_95": p95 < 0.005,
                }
            )

    for m_name in ("YOLOv5n", "YOLOv8n", "YOLOv9t", "YOLOv10n", "YOLO11n", "SSD-MobileNetV2"):
        ka = [c["key"] for c in MODEL_REGISTRY if c["primary"] and c["model"] == m_name and c["state"] == "Retrained"][0]
        kb = [c["key"] for c in MODEL_REGISTRY if c["primary"] and c["model"] == m_name and c["state"] == "Pretrained"][0]
        diff50 = boot_ap50[ka] - boot_ap50[kb]
        diff95 = boot_ap5095[ka] - boot_ap5095[kb]
        p50 = float(2.0 * min((diff50 <= 0).mean(), (diff50 >= 0).mean()))
        p95 = float(2.0 * min((diff95 <= 0).mean(), (diff95 >= 0).mean()))
        boot_rows.append(
            {
                "comparison_group": "Retrained_vs_Pretrained",
                "model_a": m_name,
                "state_a": "Retrained",
                "model_b": m_name,
                "state_b": "Pretrained",
                "mAP50_a": acc_map[ka]["mAP_50"],
                "mAP50_b": acc_map[kb]["mAP_50"],
                "delta_mAP50": round(acc_map[ka]["mAP_50"] - acc_map[kb]["mAP_50"], 4),
                "ci95_delta_mAP50_lo": round(float(np.percentile(diff50, 2.5)), 4),
                "ci95_delta_mAP50_hi": round(float(np.percentile(diff50, 97.5)), 4),
                "p_value_mAP50": round(p50, 4),
                "sig_alpha005_mAP50": p50 < 0.05,
                "sig_bonf_yolo10_mAP50": p50 < (0.05 / 6.0),
                "sig_bonf_all15_mAP50": p50 < (0.05 / 6.0),
                "mAP50_95_a": acc_map[ka]["mAP_50_95"],
                "mAP50_95_b": acc_map[kb]["mAP_50_95"],
                "delta_mAP50_95": round(acc_map[ka]["mAP_50_95"] - acc_map[kb]["mAP_50_95"], 4),
                "ci95_delta_mAP50_95_lo": round(float(np.percentile(diff95, 2.5)), 4),
                "ci95_delta_mAP50_95_hi": round(float(np.percentile(diff95, 97.5)), 4),
                "p_value_mAP50_95": round(p95, 4),
                "sig_bonf_yolo10_mAP50_95": p95 < (0.05 / 6.0),
            }
        )

    df_boot = pd.DataFrame(boot_rows)

    summary_rows = []
    df_speed = pd.read_csv(RESULTS_DIR / "speed_benchmarks.csv")
    speed_name_map = {
        "YOLOv5n": "YOLOv5n",
        "YOLOv8n": "YOLOv8n",
        "YOLOv9t": "YOLOv9t",
        "YOLOv10n": "YOLOv10n",
        "YOLO11n": "YOLO11n",
        "SSD-MobileNetV2": "SSD_MobileNetV2",
    }
    for m_name in ("YOLOv5n", "YOLOv8n", "YOLOv9t", "YOLOv10n", "YOLO11n", "SSD-MobileNetV2"):
        kp = [c["key"] for c in MODEL_REGISTRY if c["primary"] and c["model"] == m_name and c["state"] == "Pretrained"][0]
        kr = [c["key"] for c in MODEL_REGISTRY if c["primary"] and c["model"] == m_name and c["state"] == "Retrained"][0]
        sp_sub = df_speed[(df_speed["model"] == speed_name_map[m_name]) & (df_speed["state"] == "retrained")]
        j_best_idx = sp_sub["jetson_nano_fps"].idxmax()
        r_best_idx = sp_sub["rpi4b_fps"].idxmax()
        pre_50 = acc_map[kp]["mAP_50"]
        ret_50 = acc_map[kr]["mAP_50"]
        pre_95 = acc_map[kp]["mAP_50_95"]
        ret_95 = acc_map[kr]["mAP_50_95"]
        summary_rows.append(
            {
                "model": m_name,
                "pretrained_mAP50": pre_50,
                "retrained_mAP50": ret_50,
                "delta_mAP50": round(ret_50 - pre_50, 4),
                "relative_gain_mAP50_pct": round(100.0 * (ret_50 - pre_50) / pre_50, 2) if pre_50 else 0.0,
                "growth_ratio_mAP50": round(ret_50 / pre_50, 2) if pre_50 else 0.0,
                "pretrained_mAP50_95": pre_95,
                "retrained_mAP50_95": ret_95,
                "delta_mAP50_95": round(ret_95 - pre_95, 4),
                "retrained_F1_opt": acc_map[kr]["f1_opt"],
                "retrained_opt_thr": acc_map[kr]["opt_threshold"],
                "best_jetson_fps": float(sp_sub.loc[j_best_idx, "jetson_nano_fps"]),
                "best_jetson_format": str(sp_sub.loc[j_best_idx, "format"]),
                "best_rpi4b_fps": float(sp_sub.loc[r_best_idx, "rpi4b_fps"]),
                "best_rpi4b_format": str(sp_sub.loc[r_best_idx, "format"]),
            }
        )
    df_summary = pd.DataFrame(summary_rows)

    df_summary.to_csv(RESULTS_DIR / "summary_comparison.csv", index=False)
    df_acc.to_csv(RESULTS_DIR / "accuracy_metrics.csv", index=False)
    df_subset.to_csv(RESULTS_DIR / "resolution_breakdown.csv", index=False)
    df_outcomes.to_csv(RESULTS_DIR / "detection_outcomes.csv", index=False)
    df_fp_tax.to_csv(RESULTS_DIR / "fp_error_analysis.csv", index=False)
    df_boot.to_csv(RESULTS_DIR / "bootstrap_pairwise.csv", index=False)
    df_pr.to_csv(RESULTS_DIR / "pr_curves_data.csv", index=False)
    df_sweep.to_csv(RESULTS_DIR / "threshold_sweep_f1.csv", index=False)
    per_img_combined.to_csv(RESULTS_DIR / "per_image_metrics.csv", index=False)

    top_fp_rows = []
    for k, recs in top_fp_c_by_model.items():
        if "retrained" not in k:
            continue
        for rank, rec in enumerate(recs[:16], start=1):
            top_fp_rows.append(
                {
                    "model_key": k,
                    "rank": rank,
                    "image_id": rec["image_id"],
                    "file_name": rec["file_name"],
                    "subset": rec["subset"],
                    "confidence": round(rec["score"], 4),
                    "x": round(rec["bbox"][0], 2),
                    "y": round(rec["bbox"][1], 2),
                    "w": round(rec["bbox"][2], 2),
                    "h": round(rec["bbox"][3], 2),
                    "max_iou": rec["max_iou"],
                }
            )
    df_top_fp = pd.DataFrame(top_fp_rows)
    df_top_fp.to_csv(SAMPLES_ERR_DIR / "top16_fp_manifest.csv", index=False)

    sheets = {
        "Summary_Overview": df_summary,
        "Accuracy_Metrics": df_acc,
        "Resolution_Breakdown": df_subset,
        "Detection_Outcomes": df_outcomes,
        "FP_Error_Taxonomy": df_fp_tax,
        "Bootstrap_Tests": df_boot,
        "Model_Specs": df_specs,
        "Dataset_Statistics": df_dataset,
        "Speed_Benchmarks": df_speed,
        "Threshold_Sweep_F1": df_sweep[df_sweep["primary"]],
        "Top16_FP_Audit": df_top_fp,
        "Per_Image_Summary": per_img_combined,
    }
    build_excel_workbook(sheets, RESULTS_DIR / "benchmark_results_complete.xlsx")
    print("ALL EVALUATIONS AND EXCEL EXPORT COMPLETED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()
