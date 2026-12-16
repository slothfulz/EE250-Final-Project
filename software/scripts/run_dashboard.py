#!/usr/bin/env python3
"""Local dashboard and assessment API; no ESP32 or broker required."""
from __future__ import annotations

import argparse
import cgi
import csv
import json
import sys
import subprocess
import tempfile
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pronunciation_assessment import assess_wav
from src.iot_protocol import LedController, feedback_payload
from src.mqtt_bridge import MqttBridge

import socket
import threading
import wave

from src.iot_protocol import decode_audio_frame


def reference_path(manifest: Path, reference_root: Path | None, target_word: str) -> Path:
    """Return the first existing prepared reference WAV for a target word."""
    root = reference_root or manifest.parent.parent / "preprocessed_16k_mono"
    with manifest.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("word") != target_word:
                continue
            candidate = root / row["source_relative_path"]
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"No prepared reference recording found for target '{target_word}'")


class Handler(BaseHTTPRequestHandler):
    dashboard_root: Path
    manifest: Path
    reference_root: Path | None
    mqtt: MqttBridge | None
    led: LedController

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/reference":
            self.handle_reference(parse_qs(parsed.query).get("target_word", [""])[0])
            return
        if parsed.path != "/":
            self.send_error(404); return
        body = (self.dashboard_root / "index.html").read_bytes()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def handle_reference(self, target_word: str):
        try:
            path = reference_path(self.manifest, self.reference_root, target_word)
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Disposition", "inline")
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode()
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def do_POST(self):
        if self.path == "/api/device-record":
            self.handle_device_record()
            return
        if self.path == "/api/command":
            self.handle_command(); return
        if self.path != "/api/assess":
            self.send_error(404); return
        temporary_input = None
        temporary_wav = None
        try:
            form = cgi.FieldStorage(fp=self.rfile, headers=self.headers, environ={"REQUEST_METHOD": "POST"})
            target = form.getfirst("target_word")
            audio = form["audio"]
            attempt_id = form.getfirst("attempt_id") or str(uuid.uuid4())
            if not target or not audio.file:
                raise ValueError("target_word and recorded audio are required")
            payload = audio.file.read(15 * 16000 * 2 * 4 + 1)
            if len(payload) > 15 * 16000 * 2 * 4:
                raise ValueError("recording exceeds the 15-second limit")
            suffix = ".webm" if "webm" in (audio.type or "") else ".wav"
            temporary_input = tempfile.NamedTemporaryFile(dir=self.dashboard_root, suffix=suffix, delete=False)
            temporary_input.write(payload); temporary_input.close()
            temporary_wav = temporary_input.name if suffix == ".wav" else temporary_input.name + ".wav"
            if suffix != ".wav":
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", temporary_input.name,
                                "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", temporary_wav], check=True)
            result = assess_wav(Path(temporary_wav), target, self.manifest, self.reference_root).to_dict()
            result["attempt_id"] = attempt_id
            led = self.led.update(result.get("overall_similarity"), attempt_id,
                                  valid=result.get("status") == "assessment_complete")
            result["led_mode"] = led["mode"]
            result["blink_frequency_hz"] = led["frequency_hz"]
            if self.mqtt is not None:
                self.mqtt.publish_feedback(
                    feedback_payload(attempt_id, target, result,
                                     str(led["mode"]), float(led["frequency_hz"])))
            body = json.dumps(result).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode()
            self.send_response(400); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        finally:
            for path in (temporary_input.name if temporary_input else None, temporary_wav):
                if path:
                    Path(path).unlink(missing_ok=True)

    def handle_device_record(self):
        if not DEVICE_LOCK.acquire(blocking=False):
            self.send_error(409, "Recording already in progress")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))

            if not 0 < length <= 8192:
                raise ValueError("Invalid request size")

            command = json.loads(self.rfile.read(length))

            if self.mqtt is None or not self.mqtt.client.is_connected():
                raise RuntimeError("MQTT broker is not connected")

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

                server.bind(("172.20.10.14", 5000))
                server.listen(1)
                server.settimeout(12)

                self.mqtt.publish_json(
                    self.mqtt.topics.command,
                    {
                        "action": "start",
                        "attempt_id": command["attempt_id"],
                        "target_word": command["target_word"]
                    }
                )

                connection, _ = server.accept()

                with connection:
                    connection.settimeout(10)

                    with connection.makefile("rb") as stream:
                        header, payload = decode_audio_frame(stream)

            if (
                header["sample_rate"] != 16000
                or header["bits"] != 16
                or header["channels"] != 1
                or not 0 < len(payload) <= 128000
                or len(payload) % 2 != 0
            ):
                raise ValueError("Invalid audio format")

            output_dir = Path("received_audio")
            output_dir.mkdir(exist_ok=True)

            output = output_dir / f"{uuid.uuid4().hex}.wav"

            with wave.open(str(output), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(payload)

            print(f"ESP32 recording saved: {output}")

            body = output.read_bytes()

            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        except Exception as exc:
            body = json.dumps({
                "error": f"Recording failed: {exc}"
            }).encode()

            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        finally:
            DEVICE_LOCK.release()

    def handle_command(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 8192: raise ValueError("command payload too large")
            command = json.loads(self.rfile.read(length))
            if command.get("action") not in {"start", "stop", "cancel"}:
                raise ValueError("action must be start, stop, or cancel")
            if not command.get("attempt_id") or not command.get("target_word"):
                raise ValueError("attempt_id and target_word are required")
            command["transport"] = "simulation"
            led = self.led.recording(command["attempt_id"]) if command["action"] in {"start", "stop"} else {
                "mode": "off", "frequency_hz": 0.0, "on": False}
            command["led_mode"] = led["mode"]
            command["blink_frequency_hz"] = led["frequency_hz"]
            if self.mqtt is not None:
                topic_payload = {"attempt_id": command["attempt_id"], "target_word": command["target_word"],
                                 "action": command["action"], "led_mode": command["led_mode"],
                                 "blink_frequency_hz": command["blink_frequency_hz"]}
                self.mqtt.publish_json(self.mqtt.topics.command, topic_payload)
                command["transport"] = "mqtt"
            body = json.dumps(command).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode()
            self.send_response(400); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mqtt-host")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    args = parser.parse_args()
    Handler.dashboard_root = Path(__file__).resolve().parents[1] / "dashboard"
    Handler.manifest = args.manifest; Handler.reference_root = args.reference_root
    Handler.led = LedController()
    Handler.mqtt = MqttBridge(args.mqtt_host, args.mqtt_port) if args.mqtt_host else None
    if Handler.mqtt is not None:
        Handler.mqtt.connect()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Dashboard: http://127.0.0.1:{args.port}")
    server.serve_forever(); return 0

DEVICE_LOCK = threading.Lock()

if __name__ == "__main__":
    raise SystemExit(main())
