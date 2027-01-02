import base64
import io
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


VALID_EXTS = {".jpg", ".jpeg", ".png"}


class ResidualBlock(nn.Module):
    """Lightweight residual convolutional block for PyTorch sign classification."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class SignTinyResCNN(nn.Module):
    """PyTorch residual CNN trained directly on 64x64 sign images."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.res1 = ResidualBlock(48)
        self.down = nn.Sequential(
            nn.Conv2d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.res2 = ResidualBlock(64)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.res1(x)
        x = self.down(x)
        x = self.res2(x)
        return self.head(x)


def _tensor_to_data_url(t: torch.Tensor) -> str:
    arr = (t.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    im = Image.fromarray(arr).resize((224, 224), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class PyTorchSignEngine:
    """Manages PyTorch training, inference, checkpointing, and FGSM adversarial stress-testing."""

    def __init__(self, base_dir: Path, dataset_dir: Path):
        self.base_dir = base_dir
        self.dataset_dir = dataset_dir
        self.ckpt_path = base_dir / "sign_pytorch_cnn.pt"
        self._lock = threading.RLock()
        self.img_size = 64
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
            ]
        )
        self.classes: List[str] = []
        self.model: Optional[SignTinyResCNN] = None
        self._load_or_bootstrap()

    def _load_or_bootstrap(self) -> None:
        if self.ckpt_path.is_file():
            try:
                ckpt = torch.load(str(self.ckpt_path), map_location="cpu")
                self.classes = list(ckpt["classes"])
                self.model = SignTinyResCNN(num_classes=len(self.classes))
                self.model.load_state_dict(ckpt["state_dict"])
                self.model.eval()
                return
            except Exception:
                pass
        if self.dataset_dir.is_dir():
            self.train_model(epochs=10)

    def get_info(self) -> Dict[str, Any]:
        with self._lock:
            params = sum(p.numel() for p in self.model.parameters()) if self.model else 0
            return {
                "framework": f"PyTorch {torch.__version__}",
                "architecture": "SignTinyResCNN (Residual CNN)",
                "input_size": self.img_size,
                "classes": list(self.classes),
                "total_params": int(params),
                "ready": self.model is not None,
            }

    def train_model(self, epochs: int = 12, lr: float = 0.003) -> Dict[str, Any]:
        epochs = max(4, min(30, int(epochs)))
        t0 = time.perf_counter()

        classes = sorted(
            d.name for d in self.dataset_dir.iterdir()
            if d.is_dir() and any(p.suffix.lower() in VALID_EXTS for p in d.iterdir())
        )
        if len(classes) < 2:
            raise ValueError("Need at least 2 classes to train PyTorch CNN.")

        cls_to_idx = {c: i for i, c in enumerate(classes)}
        tensors: List[torch.Tensor] = []
        targets: List[int] = []

        for cls_name in classes:
            for img_path in sorted((self.dataset_dir / cls_name).iterdir()):
                if img_path.suffix.lower() not in VALID_EXTS:
                    continue
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    t1 = self.transform(rgb)
                    t2 = torch.flip(t1, dims=[2])
                    tensors.extend([t1, t2])
                    targets.extend([cls_to_idx[cls_name], cls_to_idx[cls_name]])

        x_all = torch.stack(tensors)
        y_all = torch.tensor(targets, dtype=torch.long)

        rng = np.random.default_rng(42)
        perm = torch.tensor(rng.permutation(len(x_all)), dtype=torch.long)
        x_all = x_all[perm]
        y_all = y_all[perm]

        val_n = max(len(classes), int(0.2 * len(x_all)))
        x_val, y_val = x_all[:val_n], y_all[:val_n]
        x_train, y_train = x_all[val_n:], y_all[val_n:]

        model = SignTinyResCNN(num_classes=len(classes))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        batch_size = 16

        for _ in range(epochs):
            model.train()
            order = torch.randperm(len(x_train))
            total_loss = 0.0
            correct = 0
            for start in range(0, len(x_train), batch_size):
                idx = order[start : start + batch_size]
                xb, yb = x_train[idx], y_train[idx]
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(xb)
                correct += int((logits.argmax(dim=1) == yb).sum().item())
            scheduler.step()

            model.eval()
            with torch.no_grad():
                v_logits = model(x_val)
                v_loss = float(criterion(v_logits, y_val).item())
                v_acc = float((v_logits.argmax(dim=1) == y_val).float().mean().item())

            hist["loss"].append(round(total_loss / max(len(x_train), 1), 4))
            hist["accuracy"].append(round(correct / max(len(x_train), 1), 4))
            hist["val_loss"].append(round(v_loss, 4))
            hist["val_accuracy"].append(round(v_acc, 4))

        with self._lock:
            self.classes = classes
            self.model = model
            self.model.eval()
            torch.save({"classes": classes, "state_dict": model.state_dict()}, str(self.ckpt_path))

        return {
            "framework": "PyTorch",
            "classes": classes,
            "num_samples": len(x_all),
            "epochs": epochs,
            "final_accuracy": hist["accuracy"][-1],
            "final_val_accuracy": hist["val_accuracy"][-1],
            "history": hist,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def predict(self, pil_img: Image.Image) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            if self.model is None or not self.classes:
                raise RuntimeError("PyTorch model not initialized.")
            x = self.transform(pil_img.convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                logits = self.model(x)
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()

            scores = [
                {"label": self.classes[i], "confidence": float(probs[i])}
                for i in range(len(self.classes))
            ]
            scores.sort(key=lambda s: s["confidence"], reverse=True)

        return {
            "label": scores[0]["label"],
            "confidence": scores[0]["confidence"],
            "scores": scores,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def fgsm_adversarial_test(self, pil_img: Image.Image, epsilon: float = 0.04) -> Dict[str, Any]:
        """Run a PyTorch FGSM adversarial attack and measure model robustness."""
        epsilon = max(0.005, min(0.25, float(epsilon)))
        with self._lock:
            if self.model is None or not self.classes:
                raise RuntimeError("PyTorch model not initialized.")
            x = self.transform(pil_img.convert("RGB")).unsqueeze(0).clone().detach()
            x.requires_grad_(True)

            logits = self.model(x)
            clean_probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
            target = logits.argmax(dim=1)
            loss = F.cross_entropy(logits, target)
            self.model.zero_grad()
            loss.backward()

            grad_sign = x.grad.data.sign()
            x_adv = torch.clamp(x + epsilon * grad_sign, 0.0, 1.0).detach()

            with torch.no_grad():
                adv_logits = self.model(x_adv)
                adv_probs = F.softmax(adv_logits, dim=1)[0].cpu().numpy()

            clean_idx = int(np.argmax(clean_probs))
            adv_idx = int(np.argmax(adv_probs))

            # Amplified difference map for visualization
            delta = torch.abs(x_adv[0] - x[0]) * 8.0
            return {
                "epsilon": epsilon,
                "clean_label": self.classes[clean_idx],
                "clean_confidence": float(clean_probs[clean_idx]),
                "adv_label": self.classes[adv_idx],
                "adv_confidence": float(adv_probs[adv_idx]),
                "robust": clean_idx == adv_idx,
                "adv_image_url": _tensor_to_data_url(x_adv[0]),
                "delta_map_url": _tensor_to_data_url(delta),
            }

