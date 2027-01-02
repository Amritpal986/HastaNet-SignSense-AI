import base64
import io
import json
import math
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image, ImageEnhance
from sklearn.decomposition import PCA
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam


VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# Conversational bigram transitions for next-sign prediction.
BIGRAM_PRIORS: Dict[str, List[Tuple[str, float]]] = {
    "<start>": [("hello", 0.52), ("how", 0.24), ("you", 0.14), ("are", 0.06), ("world", 0.04)],
    "hello": [("world", 0.44), ("how", 0.36), ("you", 0.12), ("are", 0.05), ("hello", 0.03)],
    "how": [("are", 0.82), ("you", 0.12), ("world", 0.04), ("hello", 0.02)],
    "are": [("you", 0.86), ("how", 0.06), ("hello", 0.05), ("world", 0.03)],
    "you": [("are", 0.46), ("hello", 0.24), ("how", 0.18), ("world", 0.12)],
    "world": [("hello", 0.40), ("how", 0.30), ("are", 0.15), ("you", 0.15)],
}


def _jet_colormap(values: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] 2D array to uint8 RGB heatmap using Jet-like curve."""
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def _image_to_data_url(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class SignLanguageEngine:
    """Thread-safe ML engine for inference, Grad-CAM XAI, evaluation, and transfer learning."""

    def __init__(self, base_dir: Path, dataset_dir: Path):
        self.base_dir = base_dir
        self.dataset_dir = dataset_dir
        self.model_path = base_dir / "sign_language_model_1.h5"
        self.labels_path = base_dir / "labels_1.json"
        self.orig_model_path = base_dir / "sign_language_model_1.orig.h5"
        self.orig_labels_path = base_dir / "labels_1.orig.json"

        self._lock = threading.RLock()
        self._embedding_cache: Optional[Dict[str, Any]] = None
        self._ensure_backups()
        self._load_artifacts()

    def _ensure_backups(self) -> None:
        if self.model_path.exists() and not self.orig_model_path.exists():
            shutil.copy2(self.model_path, self.orig_model_path)
        if self.labels_path.exists() and not self.orig_labels_path.exists():
            shutil.copy2(self.labels_path, self.orig_labels_path)

    def _load_artifacts(self) -> None:
        with open(self.labels_path, "r", encoding="utf-8") as f:
            self.label_map: Dict[str, int] = json.load(f)
        self.index_to_label: Dict[int, str] = {int(v): k for k, v in self.label_map.items()}
        self.model: Model = load_model(str(self.model_path))
        self.img_size = int(self.model.input_shape[1])
        self._build_submodels()

    def _build_submodels(self) -> None:
        """Build cached Grad-CAM and feature-extractor submodels."""
        conv_layer = None
        for candidate in ("out_relu", "Conv_1"):
            try:
                conv_layer = self.model.get_layer(candidate)
                break
            except ValueError:
                continue

        if conv_layer is not None:
            self.grad_model: Optional[Model] = Model(
                inputs=self.model.input,
                outputs=[conv_layer.output, self.model.output],
            )
        else:
            self.grad_model = None

        gap_layer = None
        for layer in self.model.layers:
            if isinstance(layer, GlobalAveragePooling2D):
                gap_layer = layer
                break
        if gap_layer is not None:
            self.feature_model: Optional[Model] = Model(
                inputs=self.model.input,
                outputs=gap_layer.output,
            )
        else:
            self.feature_model = None

    def preprocess(self, pil_img: Image.Image) -> np.ndarray:
        rgb = pil_img.convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32) / 255.0

    def _tta_batch(self, pil_img: Image.Image) -> np.ndarray:
        """Generate 4 augmented views for Test-Time Augmentation."""
        rgb = pil_img.convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        flipped = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        w, h = rgb.size
        margin = int(w * 0.08)
        cropped = rgb.crop((margin, margin, w - margin, h - margin)).resize(
            (self.img_size, self.img_size), Image.Resampling.BILINEAR
        )
        bright = ImageEnhance.Brightness(rgb).enhance(1.1)

        views = [np.asarray(im, dtype=np.float32) / 255.0 for im in (rgb, flipped, cropped, bright)]
        return np.stack(views, axis=0)

    def _compute_gradcam_overlay(self, pil_img: Image.Image, arr: np.ndarray, target_idx: int) -> Optional[str]:
        if self.grad_model is None:
            return None

        batch = tf.convert_to_tensor(np.expand_dims(arr, axis=0), dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(batch, training=False)
            class_channel = predictions[:, target_idx]

        grads = tape.gradient(class_channel, conv_outputs)
        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)
        if float(max_val) > 1e-8:
            heatmap = heatmap / max_val
        hm_np = heatmap.numpy()

        hm_pil = Image.fromarray((hm_np * 255.0).astype(np.uint8)).resize(
            (self.img_size, self.img_size), Image.Resampling.BICUBIC
        )
        hm_smooth = np.asarray(hm_pil, dtype=np.float32) / 255.0
        colored = _jet_colormap(hm_smooth)

        base_rgb = np.asarray(
            pil_img.convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        alpha = 0.45 * np.expand_dims(np.clip(hm_smooth * 1.15, 0.15, 1.0), axis=-1)
        blended = np.clip(base_rgb * (1.0 - alpha) + colored.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        return _image_to_data_url(Image.fromarray(blended))

    def predict(
        self,
        pil_img: Image.Image,
        use_tta: bool = False,
        include_gradcam: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            base_arr = self.preprocess(pil_img)
            if use_tta:
                batch = self._tta_batch(pil_img)
                probs = np.mean(self.model.predict(batch, verbose=0), axis=0)
            else:
                probs = self.model.predict(np.expand_dims(base_arr, axis=0), verbose=0)[0]

            scores = [
                {"label": self.index_to_label[i], "confidence": float(probs[i])}
                for i in range(len(probs))
            ]
            scores.sort(key=lambda item: item["confidence"], reverse=True)

            top_label = scores[0]["label"]
            top_conf = scores[0]["confidence"]
            second_conf = scores[1]["confidence"] if len(scores) > 1 else 0.0
            margin = max(0.0, top_conf - second_conf)

            eps = 1e-12
            entropy = -sum(float(p) * math.log(max(float(p), eps)) for p in probs)
            max_entropy = math.log(max(len(probs), 2))
            uncertainty = min(1.0, max(0.0, entropy / max_entropy))

            gradcam_url = None
            if include_gradcam:
                top_idx = self.label_map[top_label]
                gradcam_url = self._compute_gradcam_overlay(pil_img, base_arr, top_idx)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "label": top_label,
            "confidence": top_conf,
            "margin": margin,
            "uncertainty": uncertainty,
            "tta": use_tta,
            "latency_ms": latency_ms,
            "gradcam": gradcam_url,
            "scores": scores,
        }

    def get_classes(self) -> List[str]:
        with self._lock:
            return [self.index_to_label[i] for i in sorted(self.index_to_label)]

    def get_model_info(self) -> Dict[str, Any]:
        with self._lock:
            total_params = int(self.model.count_params())
            trainable_params = int(
                sum(np.prod(w.shape) for w in self.model.trainable_weights)
            )
            return {
                "backbone": "MobileNetV2 (ImageNet)",
                "img_size": self.img_size,
                "num_classes": len(self.label_map),
                "classes": self.get_classes(),
                "total_layers": len(self.model.layers),
                "total_params": total_params,
                "trainable_params": trainable_params,
                "frozen_params": total_params - trainable_params,
                "gradcam_supported": self.grad_model is not None,
            }

    def get_dataset_stats(self) -> Dict[str, Any]:
        classes: List[Dict[str, Any]] = []
        total = 0
        if self.dataset_dir.is_dir():
            for cls_dir in sorted(self.dataset_dir.iterdir()):
                if not cls_dir.is_dir():
                    continue
                imgs = [
                    p for p in sorted(cls_dir.iterdir())
                    if p.suffix.lower() in VALID_IMAGE_EXTS
                ]
                count = len(imgs)
                total += count
                classes.append(
                    {
                        "label": cls_dir.name,
                        "count": count,
                        "in_model": cls_dir.name in self.label_map,
                        "preview_url": f"/sample_image/dataset/{cls_dir.name}/{imgs[0].name}" if imgs else None,
                    }
                )
        return {"total_images": total, "classes": classes}

    def evaluate_dataset(self) -> Dict[str, Any]:
        """Run batch inference across pro1/dataset to produce confusion matrix & metrics."""
        if not self.dataset_dir.is_dir():
            raise FileNotFoundError("Dataset directory not found.")

        t0 = time.perf_counter()
        with self._lock:
            classes = self.get_classes()
            cls_to_idx = {c: i for i, c in enumerate(classes)}
            images: List[np.ndarray] = []
            y_true: List[int] = []

            for cls_name in classes:
                cls_dir = self.dataset_dir / cls_name
                if not cls_dir.is_dir():
                    continue
                for img_path in sorted(cls_dir.iterdir()):
                    if img_path.suffix.lower() not in VALID_IMAGE_EXTS:
                        continue
                    with Image.open(img_path) as im:
                        images.append(self.preprocess(im))
                    y_true.append(cls_to_idx[cls_name])

            if not images:
                raise ValueError("No dataset images found for evaluation.")

            x_batch = np.stack(images, axis=0)
            probs = self.model.predict(x_batch, batch_size=16, verbose=0)
            y_pred = np.argmax(probs, axis=1).tolist()
            confs = np.max(probs, axis=1)

        n = len(classes)
        cm = [[0] * n for _ in range(n)]
        for t, p in zip(y_true, y_pred):
            cm[t][p] += 1

        correct = sum(cm[i][i] for i in range(n))
        overall_acc = correct / len(y_true)

        per_class = []
        for i, cls_name in enumerate(classes):
            tp = cm[i][i]
            fp = sum(cm[r][i] for r in range(n) if r != i)
            fn = sum(cm[i][c] for c in range(n) if c != i)
            support = sum(cm[i])
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            per_class.append(
                {
                    "label": cls_name,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": support,
                }
            )

        return {
            "total_samples": len(y_true),
            "accuracy": overall_acc,
            "avg_confidence": float(np.mean(confs)),
            "classes": classes,
            "confusion_matrix": cm,
            "per_class": per_class,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def add_dataset_sample(self, label: str, pil_img: Image.Image) -> Dict[str, Any]:
        clean_label = re.sub(r"[^a-z0-9_-]", "", label.strip().lower())
        if not clean_label:
            raise ValueError("Label must contain alphanumeric characters.")

        target_dir = self.dataset_dir / clean_label
        target_dir.mkdir(parents=True, exist_ok=True)
        filename = f"custom_{int(time.time() * 1000)}.jpg"
        out_path = target_dir / filename
        resized = pil_img.convert("RGB").resize((200, 200), Image.Resampling.BILINEAR)
        resized.save(out_path, format="JPEG", quality=92)
        count = len([p for p in target_dir.iterdir() if p.suffix.lower() in VALID_IMAGE_EXTS])
        return {"label": clean_label, "filename": filename, "class_count": count}

    def retrain_head(self, epochs: int = 12, learning_rate: float = 0.001) -> Dict[str, Any]:
        """Extract MobileNetV2 embeddings and retrain the classification head on pro1/dataset."""
        if not self.dataset_dir.is_dir():
            raise FileNotFoundError("Dataset directory not found.")

        epochs = max(3, min(30, int(epochs)))
        t0 = time.perf_counter()

        with self._lock:
            if self.feature_model is None:
                raise RuntimeError("Feature extractor layer not found in model.")

            classes = sorted(
                d.name for d in self.dataset_dir.iterdir()
                if d.is_dir() and any(p.suffix.lower() in VALID_IMAGE_EXTS for p in d.iterdir())
            )
            if len(classes) < 2:
                raise ValueError("Need at least 2 sign classes with images to train.")

            new_label_map = {cls: idx for idx, cls in enumerate(classes)}
            images: List[np.ndarray] = []
            labels: List[int] = []

            for cls_name in classes:
                cls_dir = self.dataset_dir / cls_name
                for img_path in sorted(cls_dir.iterdir()):
                    if img_path.suffix.lower() not in VALID_IMAGE_EXTS:
                        continue
                    with Image.open(img_path) as im:
                        rgb = im.convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
                        flipped = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                        images.append(np.asarray(rgb, dtype=np.float32) / 255.0)
                        labels.append(new_label_map[cls_name])
                        images.append(np.asarray(flipped, dtype=np.float32) / 255.0)
                        labels.append(new_label_map[cls_name])

            x_all = np.stack(images, axis=0)
            y_all = np.asarray(labels, dtype=np.int32)

            # Shuffle deterministically for balanced train/val split.
            rng = np.random.default_rng(42)
            perm = rng.permutation(len(x_all))
            x_all = x_all[perm]
            y_all = y_all[perm]

            embeddings = self.feature_model.predict(x_all, batch_size=16, verbose=0)
            val_size = max(len(classes), int(len(embeddings) * 0.2))
            x_val, y_val = embeddings[:val_size], y_all[:val_size]
            x_train, y_train = embeddings[val_size:], y_all[val_size:]

            feat_in = tf.keras.Input(shape=(embeddings.shape[1],))
            hx = Dense(64, activation="relu", name="dense")(feat_in)
            hx = Dropout(0.2, name="head_dropout")(hx)
            h_out = Dense(len(classes), activation="softmax", name="dense_1")(hx)
            head_model = Model(inputs=feat_in, outputs=h_out)
            head_model.compile(
                optimizer=Adam(learning_rate=learning_rate),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

            history = head_model.fit(
                x_train,
                y_train,
                validation_data=(x_val, y_val),
                epochs=epochs,
                batch_size=8,
                verbose=0,
            )

            # Reattach trained dense weights onto frozen MobileNetV2 backbone so Grad-CAM works.
            backbone_in = self.feature_model.input
            backbone_out = self.feature_model.output
            x = Dense(64, activation="relu", name="dense")(backbone_out)
            out = Dense(len(classes), activation="softmax", name="dense_1")(x)
            new_model = Model(inputs=backbone_in, outputs=out)

            # Freeze backbone layers up to GAP.
            for layer in new_model.layers[:-2]:
                layer.trainable = False

            new_model.get_layer("dense").set_weights(head_model.get_layer("dense").get_weights())
            new_model.get_layer("dense_1").set_weights(head_model.get_layer("dense_1").get_weights())
            new_model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

            new_model.save(str(self.model_path))
            with open(self.labels_path, "w", encoding="utf-8") as f:
                json.dump(new_label_map, f)

            self._load_artifacts()
            self._embedding_cache = None

        hist_dict = {
            "loss": [float(v) for v in history.history.get("loss", [])],
            "accuracy": [float(v) for v in history.history.get("accuracy", [])],
            "val_loss": [float(v) for v in history.history.get("val_loss", [])],
            "val_accuracy": [float(v) for v in history.history.get("val_accuracy", [])],
        }
        return {
            "classes": classes,
            "num_samples": len(x_all),
            "epochs": epochs,
            "final_accuracy": hist_dict["accuracy"][-1] if hist_dict["accuracy"] else 0.0,
            "final_val_accuracy": hist_dict["val_accuracy"][-1] if hist_dict["val_accuracy"] else 0.0,
            "history": hist_dict,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def restore_original_model(self) -> Dict[str, Any]:
        with self._lock:
            if not self.orig_model_path.exists() or not self.orig_labels_path.exists():
                raise FileNotFoundError("Original model backup not found.")
            shutil.copy2(self.orig_model_path, self.model_path)
            shutil.copy2(self.orig_labels_path, self.labels_path)
            self._load_artifacts()
            self._embedding_cache = None
            return {"status": "restored", "classes": self.get_classes()}

    def _ensure_embedding_index(self) -> Dict[str, Any]:
        """Compute and cache normalized 1,280-D embeddings and 2D PCA projection for pro1/dataset."""
        with self._lock:
            if self._embedding_cache is not None:
                return self._embedding_cache
            if self.feature_model is None or not self.dataset_dir.is_dir():
                raise RuntimeError("Feature extractor or dataset directory unavailable.")

            images: List[np.ndarray] = []
            meta: List[Dict[str, str]] = []
            for cls_dir in sorted(self.dataset_dir.iterdir()):
                if not cls_dir.is_dir():
                    continue
                for img_path in sorted(cls_dir.iterdir()):
                    if img_path.suffix.lower() not in VALID_IMAGE_EXTS:
                        continue
                    with Image.open(img_path) as im:
                        images.append(self.preprocess(im))
                    meta.append(
                        {
                            "label": cls_dir.name,
                            "name": img_path.name,
                            "url": f"/sample_image/dataset/{cls_dir.name}/{img_path.name}",
                        }
                    )

            if len(images) < 2:
                raise ValueError("Need at least 2 dataset images for embedding projection.")

            x_batch = np.stack(images, axis=0)
            raw_emb = self.feature_model.predict(x_batch, batch_size=16, verbose=0).astype(np.float64)
            norms = np.linalg.norm(raw_emb, axis=1, keepdims=True) + 1e-12
            norm_emb = raw_emb / norms

            pca = PCA(n_components=2, svd_solver="full")
            coords = pca.fit_transform(norm_emb)
            self._embedding_cache = {
                "norm_emb": norm_emb,
                "coords": coords,
                "pca": pca,
                "meta": meta,
                "explained_variance": [float(v) for v in pca.explained_variance_ratio_],
            }
            return self._embedding_cache

    def get_embedding_projection(self) -> Dict[str, Any]:
        idx = self._ensure_embedding_index()
        points = [
            {
                "x": float(idx["coords"][i, 0]),
                "y": float(idx["coords"][i, 1]),
                **idx["meta"][i],
            }
            for i in range(len(idx["meta"]))
        ]
        return {
            "points": points,
            "explained_variance": idx["explained_variance"],
            "classes": sorted({p["label"] for p in points}),
        }

    def find_nearest_neighbors(self, pil_img: Image.Image, top_k: int = 3) -> Dict[str, Any]:
        """Find top-k nearest training samples in 1,280-D MobileNetV2 latent space."""
        idx = self._ensure_embedding_index()
        with self._lock:
            arr = np.expand_dims(self.preprocess(pil_img), axis=0)
            q_emb = self.feature_model.predict(arr, verbose=0)[0].astype(np.float64)
            q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-12)

        sims = idx["norm_emb"] @ q_norm
        top_indices = np.argsort(sims)[::-1][:top_k]
        q_2d = idx["pca"].transform(np.expand_dims(q_norm, axis=0))[0]
        neighbors = [
            {
                **idx["meta"][int(i)],
                "similarity": float(sims[int(i)]),
            }
            for i in top_indices
        ]
        return {
            "query_2d": {"x": float(q_2d[0]), "y": float(q_2d[1])},
            "neighbors": neighbors,
        }

    def nlp_assist(self, tokens: List[str]) -> Dict[str, Any]:
        """Polish raw sign tokens into natural English and predict next likely signs."""
        cleaned = [t.strip().lower() for t in tokens if isinstance(t, str) and t.strip()]
        available = set(self.get_classes())

        last = cleaned[-1] if cleaned else "<start>"
        priors = BIGRAM_PRIORS.get(last, BIGRAM_PRIORS["<start>"])
        suggestions = [
            {"label": lbl, "score": score}
            for lbl, score in priors
            if lbl in available and lbl != last
        ]
        # Append any newly trained custom classes not in priors.
        seen = {s["label"] for s in suggestions}
        for lbl in sorted(available):
            if lbl not in seen and lbl != last:
                suggestions.append({"label": lbl, "score": 0.05})

        polished = _format_sign_sequence(cleaned)
        return {
            "raw": " ".join(cleaned),
            "polished": polished,
            "next_suggestions": suggestions[:4],
        }


def _format_sign_sequence(tokens: List[str]) -> str:
    if not tokens:
        return ""

    # Deduplicate immediate repeated sign tokens unless intentional.
    deduped: List[str] = []
    for tok in tokens:
        if not deduped or deduped[-1] != tok:
            deduped.append(tok)

    phrase = " ".join(deduped)
    replacements = [
        (r"\bhello how are you\b", "Hello! How are you?"),
        (r"\bhello world\b", "Hello, world!"),
        (r"\bhow are you\b", "How are you?"),
        (r"\byou are\b", "You are"),
    ]
    for pattern, repl in replacements:
        phrase = re.sub(pattern, repl, phrase)

    phrase = phrase[0].upper() + phrase[1:]
    if phrase[-1] not in ".!?":
        if deduped[0] in {"how", "are"}:
            phrase += "?"
        else:
            phrase += "."
    return phrase

