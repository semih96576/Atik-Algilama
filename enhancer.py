"""
Gerçek Zamanlı Yüksek Hızlı Görüntü İyileştirme Motoru
Dahua DH-IPC-HFW1230TC1-SA PoE 2MP 1080p canlı akış için optimize edilmiştir:
- Otomatik Beyaz Dengesi (Yumuşak Gray-World — hızlı kanal ölçekleme)
- LAB CLAHE ile Kontrast ve Gölgeli Zemin Aydınlatma
- Gamma / Parlaklık Düzeltmesi (LUT önbellekli, < 2 ms)
- Hızlı Gürültü Azaltma (Median 3x3) ve Unsharp Mask Keskinleştirme
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np


class FrameEnhancer:
    """1080p canlı akışta düşük gecikme sunan görüntü iyileştirici."""

    def __init__(self) -> None:
        self._lut_key: Tuple[float, int] | None = None
        self._lut: np.ndarray | None = None
        self._clahe_clip: float | None = None
        self._clahe = None

    def _get_lut(self, gamma: float, brightness: int) -> np.ndarray:
        key = (round(gamma, 2), int(brightness))
        if self._lut_key == key and self._lut is not None:
            return self._lut
        inv_gamma = 1.0 / max(gamma, 0.1)
        x = np.arange(256, dtype=np.float32)
        y = np.power(x / 255.0, inv_gamma) * 255.0 + float(brightness)
        lut = np.clip(y, 0, 255).astype(np.uint8)
        self._lut_key = key
        self._lut = lut
        return lut

    def _get_clahe(self, clip_limit: float):
        clip = round(float(clip_limit), 2)
        if self._clahe is None or self._clahe_clip != clip:
            self._clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
            self._clahe_clip = clip
        return self._clahe

    @staticmethod
    def _soft_white_balance(img: np.ndarray) -> np.ndarray:
        """Hızlı LUT tabanlı yumuşatılmış Gray-World otomatik beyaz dengesi."""
        # Ortalama hesabı için alt örnekleme (çok hızlı)
        sample = img[::4, ::4]
        means = sample.mean(axis=(0, 1))
        if np.any(means < 1.0):
            return img
        avg_gray = float(means.mean())
        gains = np.clip(avg_gray / means, 0.82, 1.22)
        gains = 1.0 + (gains - 1.0) * 0.55
        if np.all(np.abs(gains - 1.0) < 0.015):
            return img

        x = np.arange(256, dtype=np.float32)
        lut = np.empty((256, 1, 3), dtype=np.uint8)
        for c in range(3):
            lut[:, 0, c] = np.clip(x * gains[c], 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)

    def enhance(self, frame_bgr: np.ndarray, settings: Dict[str, Any]) -> np.ndarray:
        """Ayarlara göre kareyi gerçek zamanlı iyileştirir."""
        if frame_bgr is None or not settings.get("enhance_enabled", True):
            return frame_bgr

        out = frame_bgr

        # 1) Hızlı gürültü azaltma (gece/düşük ışık kumlanmasını gecikmesiz temizler)
        if settings.get("enhance_denoise", True):
            out = cv2.medianBlur(out, 3)

        # 2) Otomatik Beyaz Dengesi
        if settings.get("enhance_white_balance", True):
            out = self._soft_white_balance(out)

        # 3) Gamma ve Parlaklık Düzeltmesi (LUT ile anlık)
        gamma = float(settings.get("enhance_gamma", 1.08))
        brightness = int(settings.get("enhance_brightness", 0))
        if abs(gamma - 1.0) > 0.01 or brightness != 0:
            lut = self._get_lut(gamma, brightness)
            out = cv2.LUT(out, lut)

        # 4) LAB Uzayında CLAHE (Renkleri bozmadan gölgeleri açar ve kontrastı netleştirir)
        if settings.get("enhance_clahe", True):
            clip = float(settings.get("enhance_clahe_clip", 2.2))
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_enh = self._get_clahe(clip).apply(l_chan)
            out = cv2.cvtColor(cv2.merge((l_enh, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        # 5) Unsharp Mask Keskinleştirme (Küçük çöplerin kenarlarını belirginleştirir)
        sharpen = float(settings.get("enhance_sharpen", 0.65))
        if sharpen > 0.02:
            blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.3)
            out = cv2.addWeighted(out, 1.0 + sharpen, blurred, -sharpen, 0)

        return out
