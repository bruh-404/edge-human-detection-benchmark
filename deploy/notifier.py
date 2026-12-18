import base64
import csv
import datetime
import json
import logging
import pathlib
import queue
import sqlite3
import threading
import time
import cv2
import requests
from recorder import ensure_writable_dir


class GpioRelayDriver:
    def __init__(self, gpio_cfg):
        self.enabled = bool(gpio_cfg.get("enabled", False))
        self.pin = int(gpio_cfg.get("pin", 18))
        self.active_high = bool(gpio_cfg.get("active_high", True))
        self.hold_seconds = max(0.5, float(gpio_cfg.get("hold_seconds", 5.0)))
        self.gpio = None
        self.lock = threading.Lock()
        self.active_until = 0.0
        self.timer = None
        if self.enabled:
            self._init_gpio()

    def _init_gpio(self):
        for mod_name in ("Jetson.GPIO", "RPi.GPIO"):
            try:
                mod = __import__(mod_name, fromlist=["BCM"])
                mod.setwarnings(False)
                mod.setmode(mod.BCM)
                idle_val = mod.LOW if self.active_high else mod.HIGH
                mod.setup(self.pin, mod.OUT, initial=idle_val)
                self.gpio = mod
                return
            except Exception:
                continue
        logging.warning("GPIO library unavailable; relay output disabled.")
        self.enabled = False

    def trigger(self):
        if not self.enabled or self.gpio is None:
            return
        with self.lock:
            on_val = self.gpio.HIGH if self.active_high else self.gpio.LOW
            self.gpio.output(self.pin, on_val)
            self.active_until = time.time() + self.hold_seconds
            if self.timer is not None:
                self.timer.cancel()
            self.timer = threading.Timer(self.hold_seconds, self._reset)
            self.timer.daemon = True
            self.timer.start()

    def _reset(self):
        if self.gpio is None:
            return
        with self.lock:
            if time.time() >= self.active_until - 0.05:
                off_val = self.gpio.LOW if self.active_high else self.gpio.HIGH
                self.gpio.output(self.pin, off_val)

    def close(self):
        if self.timer is not None:
            self.timer.cancel()
        if self.gpio is not None:
            try:
                off_val = self.gpio.LOW if self.active_high else self.gpio.HIGH
                self.gpio.output(self.pin, off_val)
                self.gpio.cleanup(self.pin)
            except Exception:
                pass


class AlertDispatcher:
    def __init__(self, alerts_cfg, camera_name):
        self.enabled = bool(alerts_cfg.get("enabled", True))
        self.camera_name = camera_name
        self.cooldown = max(0.0, float(alerts_cfg.get("cooldown_seconds", 30.0)))
        self.save_snapshot = bool(alerts_cfg.get("save_snapshot", True))
        self.snapshot_dir = ensure_writable_dir(alerts_cfg.get("snapshot_dir", "snapshots"), "snapshots")

        self.telegram_cfg = alerts_cfg.get("telegram", {}) or {}
        self.webhook_cfg = alerts_cfg.get("webhook", {}) or {}
        self.mqtt_cfg = alerts_cfg.get("mqtt", {}) or {}
        self.log_cfg = alerts_cfg.get("event_log", {}) or {}
        self.relay = GpioRelayDriver(alerts_cfg.get("gpio_relay", {}) or {})

        self.csv_path = None
        self.sqlite_path = None
        if self.log_cfg.get("enabled", True):
            self._init_event_logs()

        self.last_alert_ts = 0.0
        self.recent_events = []
        self.lock = threading.Lock()
        self.queue = queue.Queue(maxsize=32)
        self.stop_flag = threading.Event()
        self.worker = threading.Thread(target=self._run_worker, daemon=True)
        self.worker.start()

    def _resolve_log_path(self, raw_path, fallback_name):
        p = pathlib.Path(raw_path)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8"):
                pass
            return p
        except Exception:
            fb = pathlib.Path.cwd() / fallback_name
            fb.parent.mkdir(parents=True, exist_ok=True)
            return fb

    def _init_event_logs(self):
        csv_raw = self.log_cfg.get("csv_path", "events.csv")
        if csv_raw:
            self.csv_path = self._resolve_log_path(csv_raw, "events.csv")
            if self.csv_path.stat().st_size == 0:
                with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["timestamp", "camera", "person_count", "max_confidence", "clip_path", "snapshot_path"])

        db_raw = self.log_cfg.get("sqlite_path", "events.db")
        if db_raw:
            self.sqlite_path = self._resolve_log_path(db_raw, "events.db")
            conn = sqlite3.connect(str(self.sqlite_path))
            conn.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "timestamp TEXT NOT NULL, "
                "camera TEXT NOT NULL, "
                "person_count INTEGER NOT NULL, "
                "max_confidence REAL NOT NULL, "
                "clip_path TEXT, "
                "snapshot_path TEXT)"
            )
            conn.commit()
            conn.close()

    def notify(self, annotated_frame, detections, clip_path):
        if not self.enabled or not detections:
            return False
        now = time.time()
        if now - self.last_alert_ts < self.cooldown:
            return False
        self.last_alert_ts = now

        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        count = len(detections)
        max_conf = max(d[4] for d in detections)

        snap_path = ""
        if self.save_snapshot:
            sp = self.snapshot_dir / f"{self.camera_name}_{file_stamp}.jpg"
            cv2.imwrite(str(sp), annotated_frame)
            snap_path = str(sp)

        event = {
            "timestamp": stamp,
            "camera": self.camera_name,
            "person_count": count,
            "max_confidence": round(float(max_conf), 4),
            "clip_path": clip_path or "",
            "snapshot_path": snap_path,
        }

        with self.lock:
            self.recent_events.insert(0, event)
            self.recent_events = self.recent_events[:25]

        self.relay.trigger()

        try:
            self.queue.put_nowait((event, annotated_frame.copy()))
        except queue.Full:
            logging.warning("Alert queue full; dropping notification.")
        return True

    def _run_worker(self):
        while not self.stop_flag.is_set() or not self.queue.empty():
            try:
                event, frame = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._write_logs(event)
                self._send_telegram(event, frame)
                self._send_webhook(event, frame)
                self._send_mqtt(event)
            except Exception as exc:
                logging.error("Alert worker error: %s", exc)
            finally:
                self.queue.task_done()

    def _write_logs(self, event):
        if self.csv_path is not None:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    event["timestamp"],
                    event["camera"],
                    event["person_count"],
                    event["max_confidence"],
                    event["clip_path"],
                    event["snapshot_path"],
                ])
        if self.sqlite_path is not None:
            conn = sqlite3.connect(str(self.sqlite_path))
            conn.execute(
                "INSERT INTO events (timestamp, camera, person_count, max_confidence, clip_path, snapshot_path) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    event["timestamp"],
                    event["camera"],
                    event["person_count"],
                    event["max_confidence"],
                    event["clip_path"],
                    event["snapshot_path"],
                ),
            )
            conn.commit()
            conn.close()

    def _send_telegram(self, event, frame):
        if not self.telegram_cfg.get("enabled", False):
            return
        token = str(self.telegram_cfg.get("bot_token", "")).strip()
        chat_id = str(self.telegram_cfg.get("chat_id", "")).strip()
        if not token or not chat_id:
            return
        text = (
            f"Human Detected [{event['camera']}]\n"
            f"Time: {event['timestamp']}\n"
            f"Count: {event['person_count']} | Max Conf: {event['max_confidence']:.2f}"
        )
        if self.telegram_cfg.get("send_photo", True):
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                url = f"https://api.telegram.org/bot{token}/sendPhoto"
                requests.post(
                    url,
                    data={"chat_id": chat_id, "caption": text},
                    files={"photo": ("alert.jpg", encoded.tobytes(), "image/jpeg")},
                    timeout=10,
                )
                return
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        requests.post(url, data={"chat_id": chat_id, "text": text}, timeout=10)

    def _send_webhook(self, event, frame):
        if not self.webhook_cfg.get("enabled", False):
            return
        url = str(self.webhook_cfg.get("url", "")).strip()
        if not url:
            return
        payload = dict(event)
        if self.webhook_cfg.get("include_snapshot", False):
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                payload["snapshot_base64"] = base64.b64encode(encoded.tobytes()).decode("ascii")
        headers = {"Content-Type": "application/json"}
        auth = str(self.webhook_cfg.get("auth_header", "")).strip()
        if auth:
            headers["Authorization"] = auth
        requests.post(url, data=json.dumps(payload), headers=headers, timeout=10)

    def _send_mqtt(self, event):
        if not self.mqtt_cfg.get("enabled", False):
            return
        try:
            import paho.mqtt.publish as publish
        except Exception:
            logging.warning("paho-mqtt not installed; skipping MQTT alert.")
            return
        broker = str(self.mqtt_cfg.get("broker", "127.0.0.1"))
        port = int(self.mqtt_cfg.get("port", 1883))
        topic = str(self.mqtt_cfg.get("topic", "edge-guard/alerts"))
        auth = None
        user = str(self.mqtt_cfg.get("username", "")).strip()
        if user:
            auth = {"username": user, "password": str(self.mqtt_cfg.get("password", ""))}
        publish.single(topic, payload=json.dumps(event), hostname=broker, port=port, auth=auth)

    def get_recent_events(self):
        with self.lock:
            return list(self.recent_events)

    def close(self):
        self.stop_flag.set()
        self.worker.join(timeout=5.0)
        self.relay.close()
