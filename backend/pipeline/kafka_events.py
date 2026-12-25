import json
import socket
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Deque, Dict, List

try:
    from kafka import KafkaProducer
except Exception:
    KafkaProducer = None


def _kafka_port_open(bootstrap_servers: str, timeout_sec: float = 0.2) -> bool:
    first = bootstrap_servers.split(",")[0].strip()
    host, _, port_str = first.partition(":")
    port = int(port_str) if port_str.isdigit() else 9092
    try:
        with socket.create_connection((host or "127.0.0.1", port), timeout=timeout_sec):
            return True
    except OSError:
        return False


class KafkaScanEventBus:
    """Publishes MRI pipeline lifecycle events to Apache Kafka with in-memory event stream fallback."""

    def __init__(self, bootstrap_servers: str, topic: str, timeout_ms: int = 1200):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.timeout_ms = timeout_ms
        self._events: Deque[Dict] = deque(maxlen=200)
        self._producer = None
        self._kafka_available = False
        self._init_producer()

    def _init_producer(self) -> None:
        if KafkaProducer is None or not _kafka_port_open(self.bootstrap_servers):
            self._producer = None
            self._kafka_available = False
            return
        try:
            self._producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                request_timeout_ms=self.timeout_ms,
                max_block_ms=self.timeout_ms,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            )
            self._kafka_available = True
        except Exception:
            self._producer = None
            self._kafka_available = False

    def check_health(self) -> Dict:
        if self._producer is None:
            self._init_producer()
        if self._kafka_available and self._producer is not None:
            return {"connected": True, "mode": "Apache Kafka", "topic": self.topic}
        return {"connected": False, "mode": "In-Memory Event Bus Fallback", "topic": self.topic}

    def publish(self, scan_id: str, stage: str, detail: str, payload: Dict = None) -> Dict:
        event = {
            "event_id": str(uuid.uuid4())[:8],
            "scan_id": scan_id,
            "topic": self.topic,
            "stage": stage,
            "detail": detail,
            "payload": payload or {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "transport": "in_memory_bus",
        }

        if self._producer is not None:
            try:
                future = self._producer.send(self.topic, value=event)
                future.get(timeout=self.timeout_ms / 1000.0)
                event["transport"] = "apache_kafka"
            except Exception:
                self._kafka_available = False

        self._events.appendleft(event)
        return event

    def recent_events(self, scan_id: str = None, limit: int = 40) -> List[Dict]:
        items = list(self._events)
        if scan_id:
            items = [e for e in items if e["scan_id"] == scan_id]
        return items[:limit]
