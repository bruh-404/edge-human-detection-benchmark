#!/usr/bin/env python3
import argparse
import datetime
import logging
import os
import pathlib
import signal
import sys
import time
import cv2
import numpy as np
import yaml

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from detectors import EdgeDetector
from notifier import AlertDispatcher
from recorder import ClipRecorder
from web_ui import SharedState, start_web_server


def load_config(path_str):
    with open(path_str, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_source(raw_source):
    s = str(raw_source).strip()
    if s.isdigit():
        return int(s)
    return s


def is_within_schedule(sched_cfg):
    if not sched_cfg.get("enabled", False):
        return True
    now = datetime.datetime.now()
    days = sched_cfg.get("days", [0, 1, 2, 3, 4, 5, 6])
    if now.weekday() not in days:
        return False
    sh, sm = [int(x) for x in str(sched_cfg.get("start_time", "00:00")).split(":")]
    eh, em = [int(x) for x in str(sched_cfg.get("end_time", "23:59")).split(":")]
    cur = now.hour * 60 + now.minute
    start_m = sh * 60 + sm
    end_m = eh * 60 + em
    if start_m <= end_m:
        return start_m <= cur <= end_m
    return cur >= start_m or cur <= end_m


def apply_privacy_masks(frame, mask_cfg):
    if not mask_cfg.get("enabled", False):
        return frame
    zones = mask_cfg.get("zones", []) or []
    if not zones:
        return frame
    h, w = frame.shape[:2]
    masked = frame.copy()
    for z in zones:
        if len(z) != 4:
            continue
        x1 = int(np.clip(z[0] * w, 0, w))
        y1 = int(np.clip(z[1] * h, 0, h))
        x2 = int(np.clip(z[2] * w, 0, w))
        y2 = int(np.clip(z[3] * h, 0, h))
        if x2 > x1 and y2 > y1:
            masked[y1:y2, x1:x2] = (0, 0, 0)
    return masked


def filter_roi(detections, frame_shape, roi_cfg):
    if not roi_cfg.get("enabled", False):
        return detections, None
    poly_norm = roi_cfg.get("polygon", []) or []
    if len(poly_norm) < 3:
        return detections, None
    h, w = frame_shape[:2]
    poly_px = np.array([[int(pt[0] * w), int(pt[1] * h)] for pt in poly_norm], dtype=np.int32)
    kept = []
    for det in detections:
        x1, y1, x2, y2, _ = det
        cx = float((x1 + x2) * 0.5)
        cy = float(y2)
        if cv2.pointPolygonTest(poly_px, (cx, cy), False) >= 0:
            kept.append(det)
    return kept, poly_px


def draw_overlay(frame, detections, roi_poly, cam_name, is_recording, fps_val):
    vis = frame.copy()
    if roi_poly is not None:
        cv2.polylines(vis, [roi_poly], isClosed=True, color=(0, 215, 255), thickness=2)
    for x1, y1, x2, y2, conf in detections:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (34, 197, 94), 2)
        label = f"person {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 6, ty), (34, 197, 94), -1)
        cv2.putText(vis, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (10, 10, 10), 1, cv2.LINE_AA)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rec_tag = " | REC" if is_recording else ""
    hud = f"{cam_name} | {stamp} | {fps_val:.1f} FPS{rec_tag}"
    cv2.rectangle(vis, (8, 8), (8 + len(hud) * 8 + 14, 34), (15, 23, 42), -1)
    cv2.putText(vis, hud, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (241, 245, 249), 1, cv2.LINE_AA)
    return vis


def open_capture(source):
    if isinstance(source, str) and source.lower().startswith("rtsp://"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(source)
    return cap


def run_service(cfg, test_video=None, max_frames=0, dry_run=False):
    sys_cfg = cfg.get("system", {}) or {}
    logging.basicConfig(
        level=getattr(logging, str(sys_cfg.get("log_level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    cam_cfg = cfg.get("camera", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    filt_cfg = cfg.get("filtering", {}) or {}
    rec_cfg = cfg.get("recording", {}) or {}
    alert_cfg = cfg.get("alerts", {}) or {}
    web_cfg = cfg.get("web_ui", {}) or {}

    cam_name = str(cam_cfg.get("name", "cam01"))
    source = parse_source(test_video if test_video else cam_cfg.get("source", 0))
    is_file_source = isinstance(source, str) and pathlib.Path(source).exists()

    detector = EdgeDetector(model_cfg)
    recorder = ClipRecorder(rec_cfg, cam_name)
    notifier = AlertDispatcher(alert_cfg, cam_name)

    state = SharedState(
        camera_name=cam_name,
        model_name=pathlib.Path(detector.weights_path).name,
        backend_name=detector.backend_name,
        recording_mode=recorder.mode if recorder.enabled else "disabled",
        recordings_dir=recorder.output_dir,
    )
    state.notifier = notifier
    web_server = None if dry_run else start_web_server(web_cfg, state)

    stop_requested = [False]

    def handle_signal(signum, frame):
        logging.info("Received signal %s; stopping cleanly...", signum)
        stop_requested[0] = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    motion_cfg = filt_cfg.get("motion_gate", {}) or {}
    bg_sub = cv2.createBackgroundSubtractorMOG2(
        history=250,
        varThreshold=float(motion_cfg.get("var_threshold", 32)),
        detectShadows=False,
    ) if motion_cfg.get("enabled", False) else None

    temp_cfg = filt_cfg.get("temporal_confirm", {}) or {}
    temp_enabled = bool(temp_cfg.get("enabled", True))
    min_consec = max(1, int(temp_cfg.get("min_consecutive_frames", 3)))

    roi_cfg = filt_cfg.get("roi", {}) or {}
    sched_cfg = filt_cfg.get("schedule", {}) or {}
    mask_cfg = filt_cfg.get("privacy_mask", {}) or {}

    frame_skip = max(1, int(model_cfg.get("frame_skip", 1)))
    resize_w = int(cam_cfg.get("resize_width", 0))
    resize_h = int(cam_cfg.get("resize_height", 0))
    reconnect_enabled = bool(cam_cfg.get("reconnect_enabled", True))
    reconnect_min = float(cam_cfg.get("reconnect_min_delay", 2.0))
    reconnect_max = float(cam_cfg.get("reconnect_max_delay", 30.0))
    stats_interval = max(5.0, float(sys_cfg.get("stats_interval_seconds", 30.0)))

    logging.info(
        "Started edge-guard | camera=%s | backend=%s | weights=%s | rec_mode=%s",
        cam_name,
        detector.backend_name,
        detector.weights_path,
        recorder.mode if recorder.enabled else "disabled",
    )

    delay = reconnect_min
    total_frames = 0
    total_alerts = 0
    consec_hits = 0
    last_dets = []
    last_infer_ts = 0.0
    t_window = time.time()
    n_window = 0
    current_fps = 0.0
    last_stats_ts = time.time()

    try:
        while not stop_requested[0]:
            cap = open_capture(source)
            if not cap.isOpened():
                if is_file_source or not reconnect_enabled:
                    logging.error("Failed to open video source: %s", source)
                    break
                logging.warning("Unable to open %s; retrying in %.1fs...", source, delay)
                time.sleep(delay)
                delay = min(reconnect_max, delay * 1.8)
                continue

            delay = reconnect_min
            logging.info("Connected to source: %s", source)

            while not stop_requested[0]:
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_file_source:
                        stop_requested[0] = True
                    else:
                        logging.warning("Stream interrupted from %s", source)
                    break

                total_frames += 1
                n_window += 1
                now = time.time()
                if now - t_window >= 2.0:
                    current_fps = n_window / (now - t_window)
                    t_window = now
                    n_window = 0

                if resize_w > 0 and resize_h > 0:
                    frame = cv2.resize(frame, (resize_w, resize_h))

                frame = apply_privacy_masks(frame, mask_cfg)
                active_sched = is_within_schedule(sched_cfg)
                roi_poly = None

                if active_sched:
                    run_infer = (total_frames % frame_skip == 0)
                    if run_infer and bg_sub is not None:
                        fg = bg_sub.apply(frame)
                        ratio = float(np.count_nonzero(fg > 200)) / float(fg.size)
                        idle_int = float(motion_cfg.get("idle_interval_sec", 1.0))
                        if ratio < float(motion_cfg.get("min_area_ratio", 0.008)) and (now - last_infer_ts) < idle_int:
                            run_infer = False

                    if run_infer:
                        raw_dets = detector.detect(frame)
                        last_dets, roi_poly = filter_roi(raw_dets, frame.shape, roi_cfg)
                        last_infer_ts = now
                    elif roi_cfg.get("enabled", False):
                        _, roi_poly = filter_roi([], frame.shape, roi_cfg)

                    if len(last_dets) > 0:
                        consec_hits += 1
                    else:
                        consec_hits = 0

                    confirmed = (consec_hits >= min_consec) if temp_enabled else (len(last_dets) > 0)
                else:
                    last_dets = []
                    consec_hits = 0
                    confirmed = False

                annotated = draw_overlay(frame, last_dets, roi_poly, cam_name, recorder.is_recording, current_fps)
                clip_path = recorder.update(frame, annotated, confirmed)

                if confirmed and active_sched:
                    if notifier.notify(annotated, last_dets, clip_path):
                        total_alerts += 1

                recorder.enforce_retention(extra_dirs=[notifier.snapshot_dir])

                with state.lock:
                    state.fps = current_fps
                    state.is_recording = recorder.is_recording
                    state.schedule_active = active_sched
                if web_server is not None:
                    state.set_frame(annotated, quality=web_cfg.get("jpeg_quality", 75))

                if now - last_stats_ts >= stats_interval:
                    logging.info(
                        "Telemetry | frames=%d | fps=%.2f | alerts=%d | recording=%s",
                        total_frames,
                        current_fps,
                        total_alerts,
                        recorder.is_recording,
                    )
                    last_stats_ts = now

                if max_frames > 0 and total_frames >= max_frames:
                    stop_requested[0] = True
                    break

            cap.release()
            if not stop_requested[0] and not is_file_source:
                if not reconnect_enabled:
                    break
                time.sleep(delay)
                delay = min(reconnect_max, delay * 1.8)
    finally:
        recorder.close()
        notifier.close()
        if web_server is not None:
            web_server.shutdown()
        logging.info("Stopped cleanly | total_frames=%d | total_alerts=%d", total_frames, total_alerts)


def main():
    parser = argparse.ArgumentParser(description="Edge-Guard Human Detection Surveillance Service")
    parser.add_argument("--config", default=str(SCRIPT_DIR / "config.yaml"))
    parser.add_argument("--test-video", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.weights:
        cfg.setdefault("model", {})["weights"] = args.weights
    if args.validate_config:
        print("Config valid:", args.config)
        return
    run_service(cfg, test_video=args.test_video, max_frames=args.max_frames, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
