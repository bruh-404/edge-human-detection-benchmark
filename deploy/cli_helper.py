#!/usr/bin/env python3
import sys
import yaml


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_cfg(path, data):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def get_nested(data, key_path):
    cur = data
    for k in key_path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def set_nested(data, key_path, value):
    keys = key_path.split(".")
    cur = data
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def parse_value(raw, vtype):
    if vtype == "bool":
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    if vtype == "int":
        return int(raw)
    if vtype == "float":
        return float(raw)
    return str(raw)


def main():
    if len(sys.argv) < 3:
        sys.exit(1)
    action = sys.argv[1]
    cfg_path = sys.argv[2]
    data = load_cfg(cfg_path)

    if action == "get":
        val = get_nested(data, sys.argv[3])
        print("" if val is None else val)
    elif action == "set":
        key = sys.argv[3]
        raw = sys.argv[4]
        vtype = sys.argv[5] if len(sys.argv) > 5 else "str"
        set_nested(data, key, parse_value(raw, vtype))
        save_cfg(cfg_path, data)
    elif action == "toggle":
        key = sys.argv[3]
        cur = bool(get_nested(data, key))
        set_nested(data, key, not cur)
        save_cfg(cfg_path, data)
        print("ON" if not cur else "OFF")
    elif action == "summary":
        keys = [
            ("Recording Enabled", "recording.enabled"),
            ("Recording Mode", "recording.mode"),
            ("Draw Boxes on Video", "recording.draw_boxes"),
            ("Auto Disk Cleanup", "recording.retention.enabled"),
            ("Temporal Confirmation", "filtering.temporal_confirm.enabled"),
            ("Motion Gate", "filtering.motion_gate.enabled"),
            ("ROI Zone Filter", "filtering.roi.enabled"),
            ("Active Schedule", "filtering.schedule.enabled"),
            ("Privacy Mask", "filtering.privacy_mask.enabled"),
            ("Alerts Master Switch", "alerts.enabled"),
            ("Save Alert Snapshot", "alerts.save_snapshot"),
            ("Telegram Alerts", "alerts.telegram.enabled"),
            ("Webhook Alerts", "alerts.webhook.enabled"),
            ("MQTT Alerts", "alerts.mqtt.enabled"),
            ("GPIO Relay Output", "alerts.gpio_relay.enabled"),
            ("CSV/SQLite Event Log", "alerts.event_log.enabled"),
            ("Local Web Dashboard", "web_ui.enabled"),
            ("RTSP Auto-Reconnect", "camera.reconnect_enabled"),
        ]
        for idx, (label, k) in enumerate(keys, 1):
            val = get_nested(data, k)
            if isinstance(val, bool):
                disp = "ON" if val else "OFF"
            else:
                disp = str(val)
            print(f"{idx:2d}. {label:<24} : {disp}")


if __name__ == "__main__":
    main()
