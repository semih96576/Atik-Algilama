"""
Süper çözünürlük (21.12): uzaktaki küçük nesne kırpıntısını yapay zekayla 4x büyütür.

Model: Real-ESRGAN "realesr-general-x4v3" (SRVGGNetCompact, ~1.2M parametre, CPU'da hızlı).
Ağırlık dosyası: data/models/sr/realesr-general-x4v3.pth
(kaynak: github.com/xinntao/Real-ESRGAN sürüm v0.2.5.0). Dosya yoksa modül sessizce devre dışı kalır
ve uygulama eskisi gibi klasik büyütmeyle çalışır.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # torch yoksa SR kapalı
    torch = None  # type: ignore


if torch is not None:

    class SRVGGNetCompact(nn.Module):
        """Real-ESRGAN'ın küçük (compact) ağı; özgün mimariyle birebir aynı katman düzeni."""

        def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
            super().__init__()
            self.upscale = upscale
            self.body = nn.ModuleList()
            self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
            for _ in range(num_conv):
                self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
                self.body.append(nn.PReLU(num_parameters=num_feat))
            self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x):
            out = x
            for layer in self.body:
                out = layer(out)
            out = self.upsampler(out)
            return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


class SuperResolver:
    def __init__(self, weights: Path, threads: Optional[int] = None) -> None:
        self.ok = False
        self.net = None
        if torch is None or not Path(weights).exists():
            print(f"[Süper Çözünürlük] kapalı (ağırlık yok: {weights})")
            return
        try:
            net = SRVGGNetCompact()
            state = torch.load(str(weights), map_location="cpu", weights_only=True)
            state = state.get("params_ema", state.get("params", state))
            net.load_state_dict(state, strict=True)
            net.eval()
            self.net = net
            self.ok = True
            print("[Süper Çözünürlük] Real-ESRGAN x4 yüklendi")
        except Exception as exc:
            print(f"[Süper Çözünürlük] yüklenemedi: {exc}")

    def upscale(self, bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 -> 4x büyütülmüş BGR uint8. Hata olursa bikübik büyütme döner."""
        if bgr is None or bgr.size == 0:
            return bgr
        if not self.ok:
            return cv2.resize(bgr, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        try:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
            with torch.inference_mode():
                y = self.net(x).clamp_(0, 1)
            out = (y[0].permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
            return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        except Exception as exc:
            print(f"[Süper Çözünürlük] hata: {exc}")
            return cv2.resize(bgr, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
