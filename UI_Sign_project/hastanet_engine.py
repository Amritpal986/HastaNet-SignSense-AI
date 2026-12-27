import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier


# HastaNet Chandigarh University Campus Help Desk Vocabulary (Slides 5 & 6)
CAMPUS_CARDS: List[Dict[str, Any]] = [
    {
        "id": "hello",
        "en": "Hello",
        "hi": "नमस्ते",
        "pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ",
        "icon": "👋",
        "category": "Greeting",
        "in_model": True,
    },
    {
        "id": "how",
        "en": "How",
        "hi": "कैसे",
        "pa": "ਕਿਵੇਂ",
        "icon": "❓",
        "category": "Query",
        "in_model": True,
    },
    {
        "id": "are",
        "en": "Are",
        "hi": "हैं",
        "pa": "ਹੋ",
        "icon": "💬",
        "category": "Query",
        "in_model": True,
    },
    {
        "id": "you",
        "en": "You",
        "hi": "आप",
        "pa": "ਤੁਸੀਂ",
        "icon": "🫵",
        "category": "Person",
        "in_model": True,
    },
    {
        "id": "world",
        "en": "World",
        "hi": "दुनिया",
        "pa": "ਦੁਨੀਆ",
        "icon": "🌍",
        "category": "General",
        "in_model": True,
    },
    {
        "id": "help",
        "en": "I need help",
        "hi": "मुझे मदद चाहिए",
        "pa": "ਮੈਨੂੰ ਮਦਦ ਚਾਹੀਦੀ ਹੈ",
        "icon": "🆘",
        "category": "Help Desk",
        "in_model": False,
    },
    {
        "id": "fee",
        "en": "Fee counter / payment",
        "hi": "फीस काउंटर / भुगतान",
        "pa": "ਫੀਸ ਕਾਊਂਟਰ / ਭੁਗਤਾਨ",
        "icon": "💳",
        "category": "Admissions",
        "in_model": False,
    },
    {
        "id": "exam",
        "en": "Exam schedule / hall",
        "hi": "परीक्षा समय-सारणी / कक्ष",
        "pa": "ਪ੍ਰੀਖਿਆ ਸਮਾਂ-ਸਾਰਣੀ / ਹਾਲ",
        "icon": "📝",
        "category": "Academics",
        "in_model": False,
    },
    {
        "id": "id_card",
        "en": "Student ID card",
        "hi": "छात्र पहचान पत्र",
        "pa": "ਵਿਦਿਆਰਥੀ ਆਈਡੀ ਕਾਰਡ",
        "icon": "🪪",
        "category": "Admissions",
        "in_model": False,
    },
    {
        "id": "library",
        "en": "Central Library",
        "hi": "केंद्रीय पुस्तकालय",
        "pa": "ਕੇਂਦਰੀ ਲਾਇਬ੍ਰੇਰੀ",
        "icon": "📚",
        "category": "Library",
        "in_model": False,
    },
    {
        "id": "doctor",
        "en": "Campus Dispensary / Doctor",
        "hi": "चिकित्सालय / डॉक्टर",
        "pa": "ਕੈਂਪਸ ਡਿਸਪੈਂਸਰੀ / ਡਾਕਟਰ",
        "icon": "🩺",
        "category": "Medical",
        "in_model": False,
    },
    {
        "id": "hostel",
        "en": "Hostel Office",
        "hi": "हॉस्टल कार्यालय",
        "pa": "ਹੋਸਟਲ ਦਫ਼ਤਰ",
        "icon": "🏠",
        "category": "Campus",
        "in_model": False,
    },
    {
        "id": "bus",
        "en": "University Bus / Transport",
        "hi": "विश्वविद्यालय बस / परिवहन",
        "pa": "ਯੂਨੀਵਰਸਿਟੀ ਬੱਸ / ਟ੍ਰਾਂਸਪੋਰਟ",
        "icon": "🚌",
        "category": "Transport",
        "in_model": False,
    },
    {
        "id": "water",
        "en": "Drinking Water",
        "hi": "पीने का पानी",
        "pa": "ਪੀਣ ਵਾਲਾ ਪਾਣੀ",
        "icon": "💧",
        "category": "Campus",
        "in_model": False,
    },
    {
        "id": "thank_you",
        "en": "Thank you",
        "hi": "धन्यवाद",
        "pa": "ਧੰਨਵਾਦ",
        "icon": "🙏",
        "category": "Courtesy",
        "in_model": False,
    },
]

STAFF_REPLIES: List[Dict[str, Any]] = [
    {
        "id": "wait_please",
        "en": "Please wait 2 minutes, I am assisting you.",
        "hi": "कृपया 2 मिनट प्रतीक्षा करें, मैं आपकी सहायता कर रहा हूँ।",
        "pa": "ਕਿਰਪਾ ਕਰਕੇ 2 ਮਿੰਟ ਉਡੀਕ ਕਰੋ, ਮੈਂ ਤੁਹਾਡੀ ਮਦਦ ਕਰ ਰਿਹਾ ਹਾਂ।",
        "sign_tokens": ["hello", "you"],
    },
    {
        "id": "show_id",
        "en": "Please show your Student ID card.",
        "hi": "कृपया अपना छात्र पहचान पत्र दिखाएं।",
        "pa": "ਕਿਰਪਾ ਕਰਕੇ ਆਪਣਾ ਵਿਦਿਆਰਥੀ ਆਈਡੀ ਕਾਰਡ ਦਿਖਾਓ।",
        "sign_tokens": ["you", "hello"],
    },
    {
        "id": "fee_desk",
        "en": "Go to Block B1, Counter 3 for Fee & Admissions.",
        "hi": "फीस और प्रवेश के लिए ब्लॉक B1, काउंटर 3 पर जाएं।",
        "pa": "ਫੀਸ ਅਤੇ ਦਾਖਲੇ ਲਈ ਬਲਾਕ B1, ਕਾਊਂਟਰ 3 'ਤੇ ਜਾਓ।",
        "sign_tokens": ["how", "are", "you"],
    },
    {
        "id": "library_floor",
        "en": "The Central Library help desk is on the Ground Floor.",
        "hi": "केंद्रीय पुस्तकालय सहायता डेस्क भूतल पर है।",
        "pa": "ਕੇਂਦਰੀ ਲਾਇਬ੍ਰੇਰੀ ਹੈਲਪ ਡੈਸਕ ਗਰਾਊਂਡ ਫਲੋਰ 'ਤੇ ਹੈ।",
        "sign_tokens": ["hello", "world"],
    },
    {
        "id": "welcome",
        "en": "You are welcome! Happy to help at Chandigarh University.",
        "hi": "आपका स्वागत है! चंडीगढ़ विश्वविद्यालय में सहायता कर खुशी हुई।",
        "pa": "ਜੀ ਆਇਆਂ ਨੂੰ! ਚੰਡੀਗੜ੍ਹ ਯੂਨੀਵਰਸਿਟੀ ਵਿੱਚ ਮਦਦ ਕਰਕੇ ਖੁਸ਼ੀ ਹੋਈ।",
        "sign_tokens": ["you", "are", "hello"],
    },
]


def _extract_image_rf_features(pil_img: Image.Image) -> np.ndarray:
    """Extract compact 144-D spatial + color + edge histogram features for Random Forest."""
    rgb = pil_img.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    # 4x4 grid RGB means (48) + 4x4 grid grayscale edge magnitudes (16) + color histograms (48)
    blocks_rgb = arr.reshape(4, 8, 4, 8, 3).mean(axis=(1, 3)).flatten()
    gray = arr.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge = np.sqrt(gx * gx + gy * gy)
    blocks_edge = edge.reshape(4, 8, 4, 8).mean(axis=(1, 3)).flatten()
    hist_r, _ = np.histogram(arr[:, :, 0], bins=16, range=(0, 1))
    hist_g, _ = np.histogram(arr[:, :, 1], bins=16, range=(0, 1))
    hist_b, _ = np.histogram(arr[:, :, 2], bins=16, range=(0, 1))
    hist = np.concatenate([hist_r, hist_g, hist_b]).astype(np.float32) / 1024.0
    return np.concatenate([blocks_rgb, blocks_edge, hist])


class HastaNetEngine:
    """HastaNet Chandigarh University features: Random Forest classifier, Landmark RF, Trilingual cards, and Feedback Loop."""

    def __init__(self, base_dir: Path, dataset_dir: Path):
        self.base_dir = base_dir
        self.dataset_dir = dataset_dir
        self.feedback_log_path = base_dir / "hastanet_feedback.json"
        self.landmarks_path = base_dir / "hastanet_landmarks.json"
        self._lock = threading.RLock()

        self.rf_image_model: Optional[RandomForestClassifier] = None
        self.rf_classes: List[str] = []
        self.rf_landmark_model: Optional[RandomForestClassifier] = None
        self.rf_landmark_classes: List[str] = []
        self.landmark_samples: List[Dict[str, Any]] = self._load_json(self.landmarks_path, [])
        self.feedback_log: List[Dict[str, Any]] = self._load_json(self.feedback_log_path, [])

        self._train_image_random_forest()
        self._train_landmark_random_forest()

    def _load_json(self, path: Path, default: Any) -> Any:
        if path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return default

    def _save_json(self, path: Path, data: Any) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _train_image_random_forest(self) -> None:
        """Train scikit-learn RandomForestClassifier on pro1/dataset/ (Slide 7 & 10)."""
        if not self.dataset_dir.is_dir():
            return
        feats = []
        labels = []
        classes = sorted(
            d.name for d in self.dataset_dir.iterdir()
            if d.is_dir() and any(p.suffix.lower() in {".jpg", ".jpeg", ".png"} for p in d.iterdir())
        )
        if len(classes) < 2:
            return
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        for cls_name in classes:
            for p in sorted((self.dataset_dir / cls_name).iterdir()):
                if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                with Image.open(p) as im:
                    feats.append(_extract_image_rf_features(im))
                    labels.append(cls_to_idx[cls_name])
        if len(feats) < 4:
            return
        rf = RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=1)
        rf.fit(np.stack(feats), np.asarray(labels))
        with self._lock:
            self.rf_image_model = rf
            self.rf_classes = classes

    def _normalize_landmarks(self, landmarks: List[Dict[str, float]]) -> np.ndarray:
        """Convert 21 MediaPipe (x, y, z) points into translation- and scale-invariant 63-D vector."""
        pts = np.asarray([[float(p["x"]), float(p["y"]), float(p.get("z", 0.0))] for p in landmarks[:21]], dtype=np.float32)
        if pts.shape[0] < 21:
            raise ValueError("Expected 21 hand landmarks.")
        wrist = pts[0].copy()
        rel = pts - wrist
        scale = float(np.max(np.linalg.norm(rel[:, :2], axis=1))) + 1e-6
        return (rel / scale).flatten()

    def _train_landmark_random_forest(self) -> None:
        if len(self.landmark_samples) < 4:
            return
        labels_set = sorted({s["label"] for s in self.landmark_samples})
        if len(labels_set) < 2:
            return
        cls_to_idx = {c: i for i, c in enumerate(labels_set)}
        x = np.stack([np.asarray(s["vec"], dtype=np.float32) for s in self.landmark_samples])
        y = np.asarray([cls_to_idx[s["label"]] for s in self.landmark_samples])
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
        rf.fit(x, y)
        with self._lock:
            self.rf_landmark_model = rf
            self.rf_landmark_classes = labels_set

    def predict_image_rf(self, pil_img: Image.Image) -> Optional[Dict[str, Any]]:
        t0 = time.perf_counter()
        with self._lock:
            if self.rf_image_model is None:
                return None
            vec = np.expand_dims(_extract_image_rf_features(pil_img), axis=0)
            probs = self.rf_image_model.predict_proba(vec)[0]
            idx = int(np.argmax(probs))
            return {
                "label": self.rf_classes[idx],
                "confidence": float(probs[idx]),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def predict_landmarks(self, landmarks: List[Dict[str, float]]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        vec = self._normalize_landmarks(landmarks)
        with self._lock:
            if self.rf_landmark_model is not None and len(self.rf_landmark_classes) >= 2:
                probs = self.rf_landmark_model.predict_proba(np.expand_dims(vec, axis=0))[0]
                scores = [
                    {"label": self.rf_landmark_classes[i], "confidence": float(probs[i])}
                    for i in range(len(self.rf_landmark_classes))
                ]
                scores.sort(key=lambda x: x["confidence"], reverse=True)
                return {
                    "source": "MediaPipe + RandomForest",
                    "label": scores[0]["label"],
                    "confidence": scores[0]["confidence"],
                    "scores": scores,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        # Geometric finger-extension heuristic when user hasn't collected custom landmark samples yet.
        pts = vec.reshape(21, 3)
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        extended = sum(1 for t, p in zip(tips, pips) if np.linalg.norm(pts[t, :2]) > np.linalg.norm(pts[p, :2]) * 1.08)
        thumb_out = np.linalg.norm(pts[4, :2] - pts[17, :2]) > 0.55
        if extended >= 4:
            guess = "hello"
        elif extended == 1 and not thumb_out:
            guess = "you"
        elif extended == 2:
            guess = "are"
        elif extended == 3:
            guess = "world"
        else:
            guess = "how"
        return {
            "source": "MediaPipe 21-Keypoint Geometry",
            "label": guess,
            "confidence": 0.78,
            "scores": [{"label": guess, "confidence": 0.78}],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def add_landmark_sample(self, label: str, landmarks: List[Dict[str, float]]) -> Dict[str, Any]:
        vec = self._normalize_landmarks(landmarks).tolist()
        clean = label.strip().lower()
        with self._lock:
            self.landmark_samples.append({"label": clean, "vec": vec})
            self._save_json(self.landmarks_path, self.landmark_samples)
        self._train_landmark_random_forest()
        return {"label": clean, "total_landmark_samples": len(self.landmark_samples)}

    def record_wrong_sign_feedback(
        self,
        predicted_label: str,
        true_label: str,
        consent: bool,
        saved_filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "predicted": predicted_label,
            "corrected_to": true_label,
            "consent_granted": bool(consent),
            "saved_filename": saved_filename,
        }
        with self._lock:
            self.feedback_log.insert(0, entry)
            self.feedback_log = self.feedback_log[:50]
            self._save_json(self.feedback_log_path, self.feedback_log)
        if saved_filename:
            self._train_image_random_forest()
        return entry

    def get_campus_config(self) -> Dict[str, Any]:
        return {
            "title": "HastaNet: Machine Learning Sign Intelligence",
            "tagline": "Giving every sign a voice: AI for an inclusive Chandigarh University, Mohali",
            "campus_cards": CAMPUS_CARDS,
            "staff_replies": STAFF_REPLIES,
            "rf_image_ready": self.rf_image_model is not None,
            "rf_landmark_samples": len(self.landmark_samples),
            "feedback_count": len(self.feedback_log),
            "recent_feedback": self.feedback_log[:10],
        }

