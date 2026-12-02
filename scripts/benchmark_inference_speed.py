import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
TEST_IMAGES_DIR = DATASET_DIR / "images" / "test"
WEIGHTS_DIR = ROOT_DIR / "weights"
RESULTS_DIR = ROOT_DIR / "results"

EXPORT_FORMATS = [
    "pt",
    "torchscript",
    "onnx",
    "engine",
    "openvino",
    "ncnn",
    "mnn",
    "saved_model",
    "pb",
    "tflite",
]


def export_yolo_formats(weight_path: Path, imgsz: int = 640, half: bool = False):
    from ultralytics import YOLO

    model = YOLO(str(weight_path))
    exported = {"pt": str(weight_path)}
    for fmt in EXPORT_FORMATS:
        if fmt == "pt":
            continue
        try:
            out_path = model.export(format=fmt, imgsz=imgsz, half=(half and fmt == "engine"), batch=1)
            exported[fmt] = str(out_path)
        except Exception as exc:
            exported[fmt] = f"unsupported: {exc}"
    return exported


def load_frames(source_path: Path, max_frames: int = 1800) -> list:
    if source_path.is_file() and source_path.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov"):
        cap = cv2.VideoCapture(str(source_path))
        frames = []
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames
    img_files = sorted(list(source_path.glob("*.jpg")))[:max_frames]
    return [cv2.imread(str(p)) for p in img_files if p.is_file()]


def benchmark_yolo_model(model_path: str, frames: list, imgsz: int = 640, device: str = "0", warmup: int = 10):
    from ultralytics import YOLO

    model = YOLO(model_path)
    for frame in frames[:warmup]:
        model.predict(source=frame, imgsz=imgsz, device=device, verbose=False, batch=1)

    eval_frames = frames[warmup:] if len(frames) > warmup else frames
    t0 = time.perf_counter()
    for frame in eval_frames:
        model.predict(source=frame, imgsz=imgsz, device=device, verbose=False, batch=1)
    elapsed = time.perf_counter() - t0
    fps = len(eval_frames) / elapsed if elapsed > 0 else 0.0
    return {
        "model_path": str(model_path),
        "evaluated_frames": len(eval_frames),
        "warmup_frames": warmup,
        "total_seconds": round(elapsed, 4),
        "fps": round(fps, 2),
    }


def benchmark_ssd_tflite(tflite_path: Path, frames: list, warmup: int = 10):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    in_idx = input_details[0]["index"]
    h, w = int(input_details[0]["shape"][1]), int(input_details[0]["shape"][2])
    is_float = input_details[0]["dtype"] == np.float32

    def run_single_frame(bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (w, h))
        tensor = np.expand_dims(resized, axis=0)
        if is_float:
            tensor = (tensor.astype(np.float32) - 127.5) / 127.5
        interpreter.set_tensor(in_idx, tensor)
        interpreter.invoke()
        return [interpreter.get_tensor(o["index"]) for o in output_details]

    for frame in frames[:warmup]:
        run_single_frame(frame)

    eval_frames = frames[warmup:] if len(frames) > warmup else frames
    t0 = time.perf_counter()
    for frame in eval_frames:
        run_single_frame(frame)
    elapsed = time.perf_counter() - t0
    fps = len(eval_frames) / elapsed if elapsed > 0 else 0.0
    return {
        "model_path": str(tflite_path),
        "input_resolution": f"{h}x{w}",
        "evaluated_frames": len(eval_frames),
        "warmup_frames": warmup,
        "total_seconds": round(elapsed, 4),
        "fps": round(fps, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["summary", "export", "benchmark"], default="summary")
    parser.add_argument("--weight", type=str, default=str(WEIGHTS_DIR / "retrained" / "yolo11n_retrained.pt"))
    parser.add_argument("--source", type=str, default=str(TEST_IMAGES_DIR))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    if args.mode == "summary":
        df_speed = pd.read_csv(RESULTS_DIR / "speed_benchmarks.csv")
        print(df_speed.to_string(index=False))
        return

    w_path = Path(args.weight)
    if args.mode == "export":
        res = export_yolo_formats(w_path, imgsz=args.imgsz)
        print(json.dumps(res, indent=2))
        return

    frames = load_frames(Path(args.source))
    if w_path.suffix.lower() == ".tflite":
        out = benchmark_ssd_tflite(w_path, frames, warmup=args.warmup)
    else:
        out = benchmark_yolo_model(str(w_path), frames, imgsz=args.imgsz, device=args.device, warmup=args.warmup)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
