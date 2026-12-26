"""
Özel Atık Sınıflandırıcı (internetteki hazır veri setleriyle eğitilen model)
---------------------------------------------------------------------------
Sınıflar: metal, cam, kagit, plastik, diger_atik, atik_degil

- "atik_degil": el, kol, insan, zemin, mobilya vb. -> sayılmaz
- "diger_atik": yemek artığı, tekstil, karışık çöp -> 4 kutudan birine ait değil, sayılmaz

Model dosyası: data/models/ozel_atik/model.pt  (egitim/egit.py üretir)
Hem eğitim betiği hem uygulama bu dosyayı kullanır.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

CLASSES: List[str] = ["metal", "cam", "kagit", "plastik", "diger_atik", "atik_degil"]
IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_model(num_classes: int = len(CLASSES), pretrained: bool = False):
    """torchvision EfficientNet-B0 (CPU'da hızlı, ~5M parametre)."""
    import torch.nn as nn
    from torchvision import models

    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.efficientnet_b0(weights=weights)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_f, num_classes))
    return m


def letterbox_rgb(img_rgb: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """En-boy oranını bozmadan kare tuvale yerleştirir (eğitim ve çalışma aynı)."""
    import cv2

    h, w = img_rgb.shape[:2]
    s = size / float(max(h, w))
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    r = cv2.resize(img_rgb, (nw, nh), interpolation=interp)
    # Kenarları görüntünün kendi ortalama rengiyle doldur (siyah çerçeve öğrenilmesin)
    fill = r.reshape(-1, 3).mean(axis=0).astype(np.uint8)
    out = np.empty((size, size, 3), dtype=np.uint8)
    out[:] = fill
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = r
    return out


def to_tensor(img_rgb_sq: np.ndarray):
    import torch

    x = torch.from_numpy(img_rgb_sq).float().div_(255.0).permute(2, 0, 1)
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (x - mean) / std


class CustomWasteClassifier:
    """Uygulama tarafı: kırpılmış nesneyi sınıflandırır."""

    def __init__(self, model_dir: Path, device: str = "cpu") -> None:
        import torch

        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / "meta.json"
        weights_path = self.model_dir / "model.pt"
        if not weights_path.exists():
            raise FileNotFoundError(f"Özel model bulunamadı: {weights_path}")
        meta: Dict = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes: List[str] = list(meta.get("classes", CLASSES))
        self.img_size: int = int(meta.get("img_size", IMG_SIZE))
        self.meta = meta
        self.device = device
        model = build_model(len(self.classes), pretrained=False)
        state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval().to(device)
        self.model = model
        torch.set_grad_enabled(False)

    def predict_bgr(self, crop_bgr: np.ndarray) -> Optional[Dict[str, float]]:
        """Olasılık sözlüğü döndürür: {"metal": 0.1, ..., "atik_degil": 0.7}"""
        import cv2
        import torch

        if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 8:
            return None
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        x = to_tensor(letterbox_rgb(rgb, self.img_size))
        # Yatay çevirmeli test zamanı ortalaması (daha kararlı sonuç)
        batch = torch.stack([x, torch.flip(x, dims=[2])]).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(self.model(batch), dim=1).mean(dim=0).cpu().numpy()
        return {c: float(p) for c, p in zip(self.classes, probs)}
