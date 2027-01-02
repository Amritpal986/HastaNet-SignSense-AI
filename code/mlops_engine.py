import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class MLOpsEngine:
    """Tracks model registry, experiment runs, inference latency telemetry, and RGB/feature drift."""

    def __init__(self, base_dir: Path, dataset_dir: Path):
        self.base_dir = base_dir
        self.dataset_dir = dataset_dir
        self.registry_path = base_dir / "mlops_registry.json"
        self._lock = threading.RLock()

        self._latencies: List[float] = []
        self._confidences: List[float] = []
        self._class_counts: Dict[str, int] = {}
        self._drift_history: List[Dict[str, Any]] = []
        self._baseline_rgb: Optional[Dict[str, List[float]]] = None

        self._state = self._load_or_init_registry()

    def _load_or_init_registry(self) -> Dict[str, Any]:
        if self.registry_path.is_file():
            try:
                with open(self.registry_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        state = {
            "models": [
                {
                    "id": "tf-mobilenetv2-v1",
                    "name": "MobileNetV2 Sign Classifier",
                    "framework": "TensorFlow / Keras",
                    "stage": "Production",
                    "artifact": "sign_language_model_1.h5",
                    "version": "1.0.0",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
                {
                    "id": "pt-rescnn-v1",
                    "name": "SignTinyResCNN",
                    "framework": "PyTorch",
                    "stage": "Staging",
                    "artifact": "sign_pytorch_cnn.pt",
                    "version": "1.0.0",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            ],
            "experiments": [],
        }
        self._save_registry(state)
        return state

    def _save_registry(self, state: Dict[str, Any]) -> None:
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    def _ensure_baseline_rgb(self) -> Dict[str, List[float]]:
        if self._baseline_rgb is not None:
            return self._baseline_rgb

        means = []
        stds = []
        if self.dataset_dir.is_dir():
            for cls_dir in sorted(self.dataset_dir.iterdir()):
                if not cls_dir.is_dir():
                    continue
                for img_path in list(sorted(cls_dir.iterdir()))[:8]:
                    if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                        continue
                    with Image.open(img_path) as im:
                        arr = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
                        means.append(arr.mean(axis=(0, 1)))
                        stds.append(arr.std(axis=(0, 1)))

        if means:
            m = np.mean(means, axis=0).tolist()
            s = np.mean(stds, axis=0).tolist()
        else:
            m = [0.5, 0.5, 0.5]
            s = [0.2, 0.2, 0.2]

        self._baseline_rgb = {"mean": [float(x) for x in m], "std": [float(x) for x in s]}
        return self._baseline_rgb

    def compute_input_drift(self, pil_img: Image.Image) -> Dict[str, Any]:
        """Compute RGB statistical z-score drift vs training dataset baseline."""
        base = self._ensure_baseline_rgb()
        arr = np.asarray(pil_img.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
        cur_mean = arr.mean(axis=(0, 1))
        cur_std = arr.std(axis=(0, 1))

        base_mean = np.asarray(base["mean"], dtype=np.float32)
        base_std = np.maximum(np.asarray(base["std"], dtype=np.float32), 0.05)

        z_shift = float(np.mean(np.abs(cur_mean - base_mean) / base_std))
        std_shift = float(np.mean(np.abs(cur_std - base_std)))
        drift_score = min(1.0, (z_shift * 0.35) + (std_shift * 1.2))
        status = "Healthy" if drift_score < 0.35 else "Moderate Shift" if drift_score < 0.65 else "Drift Alert"

        entry = {
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "drift_score": round(drift_score, 3),
            "status": status,
            "mean_rgb": [round(float(x), 3) for x in cur_mean],
        }
        with self._lock:
            self._drift_history.insert(0, entry)
            self._drift_history = self._drift_history[:20]
        return entry

    def record_inference(self, label: str, confidence: float, latency_ms: float) -> None:
        with self._lock:
            self._latencies.append(float(latency_ms))
            self._confidences.append(float(confidence))
            if len(self._latencies) > 200:
                self._latencies = self._latencies[-200:]
                self._confidences = self._confidences[-200:]
            self._class_counts[label] = self._class_counts.get(label, 0) + 1

    def record_experiment(
        self,
        framework: str,
        accuracy: float,
        val_accuracy: float,
        epochs: int,
        num_samples: int,
        duration_ms: float,
    ) -> Dict[str, Any]:
        with self._lock:
            run = {
                "run_id": f"exp_{int(time.time())}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "framework": framework,
                "epochs": epochs,
                "num_samples": num_samples,
                "accuracy": round(float(accuracy), 4),
                "val_accuracy": round(float(val_accuracy), 4),
                "duration_ms": round(float(duration_ms), 1),
            }
            self._state["experiments"].insert(0, run)
            self._state["experiments"] = self._state["experiments"][:20]
            self._save_registry(self._state)
            return run

    def promote_model(self, model_id: str, stage: str) -> Dict[str, Any]:
        with self._lock:
            for m in self._state["models"]:
                if m["id"] == model_id:
                    m["stage"] = stage
            self._save_registry(self._state)
            return {"status": "updated", "models": self._state["models"]}

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            models_enriched = []
            for m in self._state["models"]:
                art_path = self.base_dir / m["artifact"]
                size_mb = round(art_path.stat().st_size / (1024 * 1024), 2) if art_path.is_file() else 0.0
                models_enriched.append(
                    {
                        **m,
                        "exists": art_path.is_file(),
                        "size_mb": size_mb,
                        "sha256_short": sha256_file(art_path)[:16],
                    }
                )

            p50 = float(np.percentile(self._latencies, 50)) if self._latencies else 0.0
            p95 = float(np.percentile(self._latencies, 95)) if self._latencies else 0.0
            avg_conf = float(np.mean(self._confidences)) if self._confidences else 0.0

            return {
                "models": models_enriched,
                "experiments": list(self._state["experiments"]),
                "telemetry": {
                    "total_inferences": len(self._latencies),
                    "p50_latency_ms": round(p50, 1),
                    "p95_latency_ms": round(p95, 1),
                    "avg_confidence": round(avg_conf, 4),
                    "class_distribution": dict(self._class_counts),
                },
                "baseline_rgb": self._ensure_baseline_rgb(),
                "drift_history": list(self._drift_history),
            }

