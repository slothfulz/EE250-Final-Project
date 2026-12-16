"""Optional MQTT transport. Importing this module does not require a broker library."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from src.iot_protocol import feedback_payload, status_payload, target_payload


@dataclass
class MqttTopics:
    target: str = "linguasense/target"
    command: str = "linguasense/command"
    status: str = "linguasense/status"
    feedback: str = "linguasense/feedback"


class MqttBridge:
    def __init__(self, host: str = "127.0.0.1", port: int = 1883, topics: MqttTopics | None = None):
        self.host, self.port, self.topics = host, port, topics or MqttTopics()
        self.client = None

    def connect(self) -> None:
        import os

        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise RuntimeError(
                "Install paho-mqtt to use live MQTT"
            ) from exc

        self.client = mqtt.Client()

        self.client.username_pw_set(
            "lingua",
            os.environ["MQTT_PASSWORD"]
        )

        self.client.connect(
            self.host,
            self.port,
            keepalive=60
        )

        self.client.loop_start()

    def publish_json(self, topic: str, payload: dict[str, object], retain: bool = False) -> None:
        if self.client is None:
            raise RuntimeError("MQTT bridge is not connected")
        self.client.publish(topic, json.dumps(payload), qos=1, retain=retain)

    def publish_target(self, attempt_id: str, target_word: str) -> None:
        self.publish_json(self.topics.target, target_payload(attempt_id, target_word))

    def publish_status(self, attempt_id: str, status: str) -> None:
        self.publish_json(self.topics.status, status_payload(attempt_id, status))

    def publish_feedback(self, payload: dict[str, object]) -> None:
        self.publish_json(self.topics.feedback, payload)
