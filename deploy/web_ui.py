import http.server
import json
import pathlib
import shutil
import socketserver
import threading
import time
import cv2


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Edge-Guard Surveillance Monitor</title>
<style>
body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }
.wrap { max-width: 1120px; margin: 0 auto; }
h1 { font-size: 20px; margin: 0 0 14px; color: #f8fafc; }
.grid { display: grid; grid-template-columns: 2fr 1fr; gap: 16px; }
.card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }
img { width: 100%; border-radius: 6px; background: #020617; }
.kv { display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid #334155; font-size: 13px; }
.kv:last-child { border-bottom: none; }
table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }
th, td { text-align: left; padding: 6px; border-bottom: 1px solid #334155; }
a { color: #38bdf8; text-decoration: none; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Edge-Guard Live Monitor</h1>
  <div class="grid">
    <div class="card">
      <img src="/stream.mjpg" alt="Live Feed">
    </div>
    <div class="card">
      <div id="stats">Loading telemetry...</div>
    </div>
  </div>
  <div class="card" style="margin-top:16px;">
    <strong>Recent Events &amp; Clips</strong>
    <table>
      <thead><tr><th>Time</th><th>Camera</th><th>Persons</th><th>Max Conf</th><th>Clip</th></tr></thead>
      <tbody id="events"></tbody>
    </table>
  </div>
</div>
<script>
async function refresh() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    document.getElementById('stats').innerHTML =
      `<div class="kv"><span>Camera</span><b>${d.camera}</b></div>` +
      `<div class="kv"><span>Model</span><b>${d.model} (${d.backend})</b></div>` +
      `<div class="kv"><span>FPS</span><b>${d.fps.toFixed(2)}</b></div>` +
      `<div class="kv"><span>Recording</span><b>${d.recording_mode} (${d.is_recording ? 'ACTIVE' : 'IDLE'})</b></div>` +
      `<div class="kv"><span>Disk Usage</span><b>${d.disk_percent.toFixed(1)}%</b></div>` +
      `<div class="kv"><span>CPU Temp</span><b>${d.temp_c !== null ? d.temp_c.toFixed(1) + ' C' : 'N/A'}</b></div>` +
      `<div class="kv"><span>Schedule Active</span><b>${d.schedule_active ? 'YES' : 'NO'}</b></div>`;
    const rows = d.events.map(e => {
      const name = e.clip_path ? e.clip_path.split(/[\\/]/).pop() : '';
      const link = name ? `<a href="/clips/${encodeURIComponent(name)}">${name}</a>` : '-';
      return `<tr><td>${e.timestamp}</td><td>${e.camera}</td><td>${e.person_count}</td><td>${e.max_confidence}</td><td>${link}</td></tr>`;
    }).join('');
    document.getElementById('events').innerHTML = rows || '<tr><td colspan="5">No events recorded yet.</td></tr>';
  } catch (e) {}
}
refresh();
setInterval(refresh, 2500);
</script>
</body>
</html>"""


def read_cpu_temp():
    for path in ("/sys/devices/virtual/thermal/thermal_zone0/temp", "/sys/class/thermal/thermal_zone0/temp"):
        p = pathlib.Path(path)
        if p.exists():
            try:
                val = float(p.read_text().strip())
                return val / 1000.0 if val > 200 else val
            except Exception:
                continue
    return None


class SharedState:
    def __init__(self, camera_name, model_name, backend_name, recording_mode, recordings_dir):
        self.lock = threading.Lock()
        self.camera = camera_name
        self.model = model_name
        self.backend = backend_name
        self.recording_mode = recording_mode
        self.recordings_dir = pathlib.Path(recordings_dir)
        self.fps = 0.0
        self.is_recording = False
        self.schedule_active = True
        self.latest_jpeg = None
        self.notifier = None

    def set_frame(self, frame, quality=75):
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            with self.lock:
                self.latest_jpeg = buf.tobytes()

    def get_jpeg(self):
        with self.lock:
            return self.latest_jpeg

    def snapshot_status(self):
        usage = shutil.disk_usage(self.recordings_dir) if self.recordings_dir.exists() else None
        disk_pct = (usage.used / usage.total) * 100.0 if usage and usage.total > 0 else 0.0
        with self.lock:
            return {
                "camera": self.camera,
                "model": self.model,
                "backend": self.backend,
                "fps": self.fps,
                "recording_mode": self.recording_mode,
                "is_recording": self.is_recording,
                "schedule_active": self.schedule_active,
                "disk_percent": disk_pct,
                "temp_c": read_cpu_temp(),
                "events": self.notifier.get_recent_events() if self.notifier else [],
            }


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_web_server(web_cfg, state):
    if not web_cfg.get("enabled", False):
        return None
    host = str(web_cfg.get("host", "0.0.0.0"))
    port = int(web_cfg.get("port", 8080))

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/" or self.path == "/index.html":
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/status":
                body = json.dumps(state.snapshot_status()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpg = state.get_jpeg()
                        if jpg is not None:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.1)
                except Exception:
                    return

            if self.path.startswith("/clips/"):
                fname = pathlib.Path(self.path[len("/clips/"):]).name
                target = state.recordings_dir / fname
                if target.exists() and target.is_file():
                    data = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
