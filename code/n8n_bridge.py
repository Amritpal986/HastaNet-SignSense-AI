import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import URLError
from urllib.request import Request, urlopen


class N8NBridge:
    """Manages n8n webhook configuration, dispatches, execution logs, and workflow export."""

    def __init__(self, workflow_path: Path):
        self.workflow_path = workflow_path
        self._lock = threading.RLock()
        self.config: Dict[str, Any] = {
            "webhook_url": "http://127.0.0.1:5678/webhook/signsense",
            "auto_dispatch": False,
            "fallback_to_mock": True,
        }
        self.logs: List[Dict[str, Any]] = []

    def get_config(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.config)

    def update_config(
        self,
        webhook_url: Optional[str] = None,
        auto_dispatch: Optional[bool] = None,
        fallback_to_mock: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if webhook_url is not None and webhook_url.strip():
                self.config["webhook_url"] = webhook_url.strip()
            if auto_dispatch is not None:
                self.config["auto_dispatch"] = bool(auto_dispatch)
            if fallback_to_mock is not None:
                self.config["fallback_to_mock"] = bool(fallback_to_mock)
            return dict(self.config)

    def get_logs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.logs)

    def get_workflow_template(self) -> Dict[str, Any]:
        with open(self.workflow_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _record_log(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            self.logs.insert(0, entry)
            if len(self.logs) > 25:
                self.logs = self.logs[:25]

    def simulate_mock_workflow(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the same enrichment/routing logic as the n8n workflow JSON locally."""
        polished = payload.get("polished_text") or " ".join(payload.get("tokens", []))
        intent = payload.get("intent", "Statement")
        conf_pct = round(float(payload.get("confidence", 0.0)) * 100, 1)
        priority = "HIGH" if intent in {"Emergency/Help", "Action Request"} else "NORMAL"
        return {
            "status": "dispatched",
            "mode": "local_n8n_simulator",
            "priority": priority,
            "message": polished,
            "intent": intent,
            "confidence_pct": conf_pct,
            "nodes_executed": [
                "SignSense Webhook",
                "Enrich Sign Payload",
                "Route High Priority",
                "Respond to SignSense",
            ],
        }

    def dispatch(self, payload: Dict[str, Any], force_mock: bool = False) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cfg = self.get_config()
        url = cfg["webhook_url"]
        enriched = {
            **payload,
            "source": "SignSense AI Studio",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if not force_mock:
            try:
                body = json.dumps(enriched).encode("utf-8")
                req = Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=4) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    try:
                        parsed = json.loads(raw) if raw else {"ok": True}
                    except json.JSONDecodeError:
                        parsed = {"raw_response": raw}
                    entry = {
                        "id": f"evt_{int(time.time() * 1000)}",
                        "timestamp": enriched["timestamp"],
                        "url": url,
                        "mode": "live_n8n",
                        "status_code": resp.status,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "payload": enriched,
                        "response": parsed,
                    }
                    self._record_log(entry)
                    return entry
            except (URLError, TimeoutError, OSError) as exc:
                if not cfg["fallback_to_mock"]:
                    entry = {
                        "id": f"evt_{int(time.time() * 1000)}",
                        "timestamp": enriched["timestamp"],
                        "url": url,
                        "mode": "error",
                        "status_code": 0,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "payload": enriched,
                        "response": {"error": str(exc)},
                    }
                    self._record_log(entry)
                    return entry

        # Fallback or explicit local n8n simulation so workflow round-trips work offline.
        sim_resp = self.simulate_mock_workflow(enriched)
        entry = {
            "id": f"evt_{int(time.time() * 1000)}",
            "timestamp": enriched["timestamp"],
            "url": url if not force_mock else "local://n8n-simulator",
            "mode": "local_simulator",
            "status_code": 200,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "payload": enriched,
            "response": sim_resp,
        }
        self._record_log(entry)
        return entry

