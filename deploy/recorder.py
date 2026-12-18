import collections
import datetime
import pathlib
import shutil
import time
import cv2


def ensure_writable_dir(path_str, fallback_name):
    target = pathlib.Path(path_str)
    try:
        target.mkdir(parents=True, exist_ok=True)
        probe = target / ".write_probe"
        probe.touch()
        probe.unlink()
        return target
    except Exception:
        fallback = pathlib.Path.cwd() / fallback_name
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


class ClipRecorder:
    def __init__(self, rec_cfg, camera_name):
        self.enabled = bool(rec_cfg.get("enabled", True))
        self.mode = str(rec_cfg.get("mode", "event_only")).lower()
        self.camera_name = camera_name
        self.codec = str(rec_cfg.get("codec", "mp4v"))
        self.fps = max(1.0, float(rec_cfg.get("fps", 10.0)))
        self.pre_seconds = max(0.0, float(rec_cfg.get("pre_event_seconds", 4.0)))
        self.post_seconds = max(1.0, float(rec_cfg.get("post_event_seconds", 8.0)))
        self.segment_seconds = max(10.0, float(rec_cfg.get("segment_seconds", 300.0)))
        self.draw_boxes = bool(rec_cfg.get("draw_boxes", True))

        ret = rec_cfg.get("retention", {}) or {}
        self.retention_enabled = bool(ret.get("enabled", True))
        self.max_disk_pct = float(ret.get("max_disk_usage_percent", 85.0))
        self.max_days = int(ret.get("max_days", 14))

        self.output_dir = ensure_writable_dir(rec_cfg.get("output_dir", "recordings"), "recordings")
        buf_len = max(1, int(round(self.fps * self.pre_seconds)))
        self.pre_buffer = collections.deque(maxlen=buf_len)

        self.writer = None
        self.current_clip = None
        self.clip_start_ts = 0.0
        self.last_detection_ts = 0.0
        self.last_retention_ts = 0.0

    def _open_writer(self, frame_shape, tag):
        h, w = frame_shape[:2]
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        clip_path = self.output_dir / f"{self.camera_name}_{tag}_{stamp}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(str(clip_path), fourcc, self.fps, (w, h))
        self.current_clip = clip_path
        self.clip_start_ts = time.time()
        return clip_path

    def _close_writer(self):
        finished = self.current_clip
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.current_clip = None
        self.clip_start_ts = 0.0
        return finished

    def enforce_retention(self, extra_dirs=None):
        if not self.retention_enabled:
            return
        now = time.time()
        if now - self.last_retention_ts < 60.0:
            return
        self.last_retention_ts = now

        dirs = [self.output_dir]
        if extra_dirs:
            dirs.extend(extra_dirs)
        files = []
        for d in dirs:
            dp = pathlib.Path(d)
            if not dp.exists():
                continue
            for f in dp.iterdir():
                if f.is_file() and f.suffix.lower() in (".mp4", ".avi", ".mkv", ".jpg", ".jpeg", ".png"):
                    if self.current_clip and f.resolve() == self.current_clip.resolve():
                        continue
                    files.append(f)

        cutoff = now - (self.max_days * 86400.0)
        remaining = []
        for f in files:
            try:
                if self.max_days > 0 and f.stat().st_mtime < cutoff:
                    f.unlink(missing_ok=True)
                else:
                    remaining.append(f)
            except Exception:
                continue

        remaining.sort(key=lambda p: p.stat().st_mtime)
        while remaining:
            usage = shutil.disk_usage(self.output_dir)
            pct = (usage.used / usage.total) * 100.0 if usage.total > 0 else 0.0
            if pct < self.max_disk_pct:
                break
            oldest = remaining.pop(0)
            try:
                oldest.unlink(missing_ok=True)
            except Exception:
                break

    def update(self, raw_frame, annotated_frame, human_detected):
        if not self.enabled or self.mode == "disabled":
            return None

        frame_to_write = annotated_frame if self.draw_boxes else raw_frame
        now = time.time()

        if self.mode == "continuous":
            if self.writer is None:
                self._open_writer(frame_to_write.shape, "cont")
            elif now - self.clip_start_ts >= self.segment_seconds:
                self._close_writer()
                self._open_writer(frame_to_write.shape, "cont")
            self.writer.write(frame_to_write)
            return str(self.current_clip)

        if human_detected:
            self.last_detection_ts = now
            if self.writer is None:
                self._open_writer(frame_to_write.shape, "event")
                for buffered in self.pre_buffer:
                    self.writer.write(buffered)
                self.pre_buffer.clear()
            elif now - self.clip_start_ts >= self.segment_seconds:
                self._close_writer()
                self._open_writer(frame_to_write.shape, "event")
            self.writer.write(frame_to_write)
            return str(self.current_clip)

        if self.writer is not None:
            self.writer.write(frame_to_write)
            if now - self.last_detection_ts >= self.post_seconds:
                self._close_writer()
            return str(self.current_clip) if self.current_clip else None

        self.pre_buffer.append(frame_to_write.copy())
        return None

    @property
    def is_recording(self):
        return self.writer is not None

    def close(self):
        return self._close_writer()
