import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List

import numpy as np
from PIL import Image

from mlops_engine import sha256_file


INJECTION_PATTERNS = [
    (r"(?i)ignore\s+(all\s+)?previous\s+instructions", "Prompt Injection Override"),
    (r"(?i)(system\s+prompt|reveal\s+your\s+instructions|jailbreak|dan\s+mode)", "System Prompt Exfiltration"),
    (r"(?i)<\s*script\b|javascript:|onerror\s*=", "XSS / Script Payload"),
    (r"(?i)(;\s*rm\s+-rf|\|\|\s*cat\s+/etc/passwd|`.*`|\$\(.*\))", "Shell Command Injection"),
    (r"(?i)(union\s+select|drop\s+table|'\s+or\s+'1'='1)", "SQL Injection Pattern"),
]


class CyberSecurityEngine:
    """AI Security, Prompt Firewall, Supply-Chain Integrity Verifier, and Anomaly Monitor."""

    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self._lock = threading.RLock()
        self._audit_log: List[Dict[str, Any]] = []
        self._request_window: Deque[float] = deque()
        self._baseline_hashes: Dict[str, str] = {}
        self.refresh_baseline_hashes()

    def _tracked_files(self) -> Dict[str, Path]:
        return {
            "sign_language_model_1.h5": self.base_dir / "sign_language_model_1.h5",
            "labels_1.json": self.base_dir / "labels_1.json",
            "sign_pytorch_cnn.pt": self.base_dir / "sign_pytorch_cnn.pt",
            "signsense_n8n_workflow.json": self.base_dir / "n8n_workflows" / "signsense_n8n_workflow.json",
        }

    def refresh_baseline_hashes(self) -> Dict[str, str]:
        with self._lock:
            self._baseline_hashes = {
                name: sha256_file(path) for name, path in self._tracked_files().items()
            }
            return dict(self._baseline_hashes)

    def log_event(self, category: str, severity: str, detail: str) -> None:
        with self._lock:
            self._audit_log.insert(
                0,
                {
                    "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                    "category": category,
                    "severity": severity,
                    "detail": detail,
                },
            )
            self._audit_log = self._audit_log[:30]

    def check_rate_limit(self, max_per_minute: int = 180) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            self._request_window.append(now)
            while self._request_window and now - self._request_window[0] > 60.0:
                self._request_window.popleft()
            rpm = len(self._request_window)
        allowed = rpm <= max_per_minute
        if not allowed:
            self.log_event("RateLimit", "HIGH", f"Burst traffic detected: {rpm} req/min")
        return {"allowed": allowed, "requests_last_min": rpm, "limit": max_per_minute}

    def scan_text_prompt(self, text: str) -> Dict[str, Any]:
        """Detect prompt injection, XSS, SQLi, or shell payloads in user text."""
        findings = []
        for pattern, label in INJECTION_PATTERNS:
            if re.search(pattern, text or ""):
                findings.append(label)

        is_safe = len(findings) == 0
        risk_score = min(1.0, len(findings) * 0.45)
        if not is_safe:
            self.log_event("PromptFirewall", "HIGH", f"Blocked {', '.join(findings)}")
        else:
            self.log_event("PromptFirewall", "LOW", "Scanned text payload: clean")

        return {
            "safe": is_safe,
            "risk_score": round(risk_score, 2),
            "findings": findings,
            "sanitized_preview": re.sub(r"[<>`$]", "", text or "")[:240],
        }

    def inspect_image_security(self, pil_img: Image.Image) -> Dict[str, Any]:
        """Check image dimensions, high-frequency adversarial noise energy, and format."""
        w, h = pil_img.size
        arr = np.asarray(pil_img.convert("L").resize((128, 128)), dtype=np.float32) / 255.0
        # High-frequency Laplacian-like finite difference score to spot heavy adversarial perturbation.
        dx = np.abs(arr[:, 1:] - arr[:, :-1])
        dy = np.abs(arr[1:, :] - arr[:-1, :])
        hf_energy = float(0.5 * (np.mean(dx) + np.mean(dy)))
        noise_alert = hf_energy > 0.14
        if noise_alert:
            self.log_event("AdversarialGuard", "MEDIUM", f"Elevated high-frequency energy ({hf_energy:.3f})")

        return {
            "dimensions": f"{w}x{h}",
            "mode": pil_img.mode,
            "high_freq_energy": round(hf_energy, 4),
            "anomaly_flag": noise_alert,
        }

    def verify_integrity(self) -> Dict[str, Any]:
        results = []
        all_ok = True
        with self._lock:
            for name, path in self._tracked_files().items():
                current = sha256_file(path)
                baseline = self._baseline_hashes.get(name, "missing")
                if baseline == "missing" and current != "missing":
                    # Artifact was newly created (e.g., trained PyTorch model) -> register baseline.
                    self._baseline_hashes[name] = current
                    baseline = current
                matched = current == baseline and current != "missing"
                if not matched and name != "sign_pytorch_cnn.pt":
                    all_ok = False
                results.append(
                    {
                        "artifact": name,
                        "present": current != "missing",
                        "verified": matched,
                        "sha256": current[:24] + ("…" if len(current) > 24 else ""),
                    }
                )
        self.log_event(
            "SupplyChain",
            "LOW" if all_ok else "HIGH",
            "All core AI artifacts verified" if all_ok else "Artifact hash mismatch detected",
        )
        return {"all_verified": all_ok, "artifacts": results}

    def get_status(self) -> Dict[str, Any]:
        integrity = self.verify_integrity()
        with self._lock:
            now = time.time()
            while self._request_window and now - self._request_window[0] > 60.0:
                self._request_window.popleft()
            return {
                "integrity": integrity,
                "requests_last_min": len(self._request_window),
                "audit_log": list(self._audit_log),
            }

