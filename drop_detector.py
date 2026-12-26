"""
Yeni Atılan Cisim Dedektörü — Hibrit Çoklu Sinyal + Gölge Baskılamalı Motor
===========================================================================

Öne çıkan yetenekler:
  1. Üçlü ön-plan sinyali (desenli halıda kör nokta sıfır):
     - Uyarlamalı RGB/yoğunluk farkı (genel cisimler + hizalama toleransı)
     - LAB renk (chroma) farkı (renkli cam, plastik, karton — halı deseninden etkilenmez)
     - Yerel Yapısal/Doku Bozulması (1 - NCC): desenli halıda arka planla aynı parlaklıktaki
       metal, şeffaf cam veya koyu plastik cisimler halı dokusunu bozduğu/kırdığı için
       eksiksiz yakalanır; gölgeler ise dokuyu koruduğu (NCC ≈ 0.95) için elenir!
  2. Piksel düzeyinde gölge ve parlama baskılama (gruplamadan ÖNCE):
     - Cisimlerin altındaki koyu gölgeler kutuya yapışmaz (temiz kırpıntı)
     - Boş halı üzerindeki gölgeler yanlış alarm üretmez
  3. GPU Yapay Zeka (YOLOE) yeni-cisim kurtarma füzyonu:
     - Düz zemindeki tamamen şeffaf cam bardak / zemin renginde cisim gibi piksel farkı
       zayıf cisimler bile sinir ağı önerisiyle yakalanır
  4. Akıllı ROI kenar yönetimi:
     - Hareketli/insan bağlantılı kenar lekeleri (uzanan kol) elenirken, ROI kenarına
       yakın yere bırakılıp sabitlenen gerçek cisimler kaçırılmaz
  5. Temiz ham ÖNCE (boş zemin) kırpıntısı sağlar (VLM ÖNCE/SONRA karşılaştırması için)
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import FILTER_SETTINGS


def skin_ratio(patch_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Bir görüntü parçasındaki ten rengi piksel oranı (YCrCb + HSV birlikte)."""
    if patch_bgr is None or patch_bgr.size == 0:
        return 0.0
    ycrcb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(ycrcb, (40, 135, 85), (255, 175, 128))
    h = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    m2 = (((h <= 25) | (h >= 165)) & (sat >= 40) & (sat <= 200)).astype(np.uint8) * 255
    skin = cv2.bitwise_and(m1, m2)
    if mask is not None and mask.shape[:2] == skin.shape[:2]:
        total = float(np.count_nonzero(mask))
        if total <= 0:
            return 0.0
        return float(np.count_nonzero(cv2.bitwise_and(skin, mask))) / total
    return float(np.count_nonzero(skin)) / float(max(1, skin.size))


def _fs(key: str, default: Any) -> Any:
    return FILTER_SETTINGS.get(key, default)


class NewObjectDropDetector:
    """Çizili zemine yeni bırakılan cisimleri eksiksiz bulur; gölge, halı ve titreşime dayanıklı."""

    def __init__(self) -> None:
        self._k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._next_track_id: int = 1
        self._geom_key: Optional[Tuple[int, ...]] = None
        self.debug: Optional[List[Any]] = None
        self.reset_background()

    # ------------------------------------------------------------------ durum
    def reset_background(self) -> None:
        self._bg: Optional[np.ndarray] = None          # güncel zemin (float32 BGR, çalışma boyutu)
        self._init_bg: Optional[np.ndarray] = None     # ilk temiz zemin (çalışma boyutu)
        self._bg_orig: Optional[np.ndarray] = None     # tam çözünürlüklü ham zemin (VLM ÖNCE referansı)
        self._init_bg_orig: Optional[np.ndarray] = None  # ilk tam çözünürlüklü temiz zemin
        self._warm_frames: List[np.ndarray] = []
        self._warm_orig_frames: List[np.ndarray] = []
        self._warm_ref_gray: Optional[np.ndarray] = None
        self._warmup_target: int = int(_fs("warmup_frames", 8))
        self._prev_aligned_gray: Optional[np.ndarray] = None
        self._last_aligned: Optional[np.ndarray] = None
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_fg: Optional[np.ndarray] = None
        self._last_all_neural_work: List[List[int]] = []
        self._tracks: List[Dict[str, Any]] = []
        self._absorbed_boxes: List[Dict[str, Any]] = []  # çalışma koordinatında kalıcı emilmiş cisimler
        self._last_global_motion_ts: float = 0.0
        self._last_any_motion_ts: float = 0.0
        self._align_fail_since: Optional[float] = None
        self._big_change_since: Optional[float] = None
        self._scene_state: str = "bekliyor"
        self._last_shift: float = 0.0
        self._W: np.ndarray = np.eye(2, 3, dtype=np.float32)

    def get_status(self) -> Dict[str, Any]:
        ready = self._bg is not None
        prog = 100 if ready else int(100 * len(self._warm_frames) / max(1, self._warmup_target))
        return {
            "bg_ready": ready,
            "warmup_progress": min(100, prog),
            "active_drops": len([t for t in self._tracks if t["missing_since"] is None and t["hits"] >= 2]),
            "scene_state": self._scene_state,
            "camera_shift_px": round(self._last_shift, 1),
        }

    def wants_person_check(self) -> bool:
        """Yakın zamanda hareket ya da onay bekleyen aday varsa insan algılaması gerekir."""
        if self._bg is None:
            return False
        if time.time() - self._last_any_motion_ts < 2.0:
            return True
        return any(t["missing_since"] is None for t in self._tracks)

    def get_bg_patch_orig(self, bbox: List[int]) -> Optional[np.ndarray]:
        """Verilen orijinal kare koordinatındaki ÖNCE (boş zemin) ham kırpıntısını döndürür."""
        if self._bg_orig is None:
            return None
        bh, bw = self._bg_orig.shape[:2]
        x1 = max(0, min(bw - 1, int(bbox[0])))
        y1 = max(0, min(bh - 1, int(bbox[1])))
        x2 = max(x1 + 1, min(bw, int(bbox[2])))
        y2 = max(y1 + 1, min(bh, int(bbox[3])))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return self._bg_orig[y1:y2, x1:x2].copy()

    # ------------------------------------------------------------------ geometri
    def _geometry(
        self,
        fw: int,
        fh: int,
        roi_enabled: bool,
        roi: Optional[Dict[str, float]],
        has_osd: bool = True,
    ):
        """Kırpma bölgesi (ROI + pay), ölçek ve çalışma koordinatlarında ROI dikdörtgeni."""
        osd = int(fh * float(_fs("osd_cut_frac", 0.08))) if has_osd else 0
        if roi_enabled and roi is not None:
            x1, y1 = int(roi["x1"] * fw), int(roi["y1"] * fh)
            x2, y2 = int(roi["x2"] * fw), int(roi["y2"] * fh)
        else:
            x1, y1, x2, y2 = 0, 0, fw, fh
        y1 = max(y1, osd)
        if x2 - x1 < 16 or y2 - y1 < 16:
            x1, y1, x2, y2 = 0, osd, fw, fh
        m = float(_fs("align_margin_frac", 0.06))
        mx, my = int((x2 - x1) * m) + 4, int((y2 - y1) * m) + 4
        cx1, cy1 = max(0, x1 - mx), max(osd, y1 - my)
        cx2, cy2 = min(fw, x2 + mx), min(fh, y2 + my)
        target_w = float(_fs("work_width_px", 1280))
        scale = min(1.0, target_w / float(max(1, cx2 - cx1)))
        ww = max(32, int(round((cx2 - cx1) * scale)))
        wh = max(32, int(round((cy2 - cy1) * scale)))
        r = (
            int(round((x1 - cx1) * scale)),
            int(round((y1 - cy1) * scale)),
            int(round((x2 - cx1) * scale)),
            int(round((y2 - cy1) * scale)),
        )
        r = (max(0, r[0]), max(0, r[1]), min(ww, r[2]), min(wh, r[3]))
        return (cx1, cy1, cx2, cy2), scale, (ww, wh), r

    def _work_to_orig(self, box: List[float]) -> List[int]:
        cx1, cy1 = self._crop[0], self._crop[1]
        s = self._scale
        return [
            int(round(cx1 + box[0] / s)),
            int(round(cy1 + box[1] / s)),
            int(round(cx1 + box[2] / s)),
            int(round(cy1 + box[3] / s)),
        ]

    def _orig_to_work(self, box: List[int]) -> List[int]:
        cx1, cy1 = self._crop[0], self._crop[1]
        s = self._scale
        return [
            int(round((box[0] - cx1) * s)),
            int(round((box[1] - cy1) * s)),
            int(round((box[2] - cx1) * s)),
            int(round((box[3] - cy1) * s)),
        ]

    # ------------------------------------------------------------------ hizalama
    @staticmethod
    def _small(gray: np.ndarray, w: int = 320) -> Tuple[np.ndarray, float]:
        f = min(1.0, w / float(gray.shape[1]))
        if f < 1.0:
            g = cv2.resize(gray, (int(gray.shape[1] * f), int(gray.shape[0] * f)), interpolation=cv2.INTER_AREA)
        else:
            g = gray
        return g.astype(np.float32), f

    def _estimate_warp(self, cur_gray: np.ndarray, ref_gray: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """cur'u ref'e hizalayan 2x3 dönüşüm (WARP_INVERSE_MAP ile kullanılır): aligned(x) = cur(W·x).
        Tüm görüntüdeki kenar piksellerinin medyan farkını ölçer:
        - Sabit kamerada (Dahua PoE vb.) kenardan kıpırdayan sandalye/insan kenarların %50'sini
          değiştirmediği için medyan kenar farkı küçük kalır (sıfır sahte kayma / phantom warp!).
        - Telefon/PC kamerasında gerçek 1.5-5 px titreme olduğunda tüm sahnedeki kenarlar
          kaydığı için medyan kenar farkı hemen yükselir ve ECC hassas hizalama yapar."""
        if not _fs("stabilize_enabled", True):
            return np.eye(2, 3, dtype=np.float32), 0.0
        c, f = self._small(cur_gray)
        r, _ = self._small(ref_gray)
        c_norm = c - float(np.mean(c)) + float(np.mean(r))

        # Görüntüdeki belirgin kenar piksellerini bul (üst %25 gradyan)
        gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        g_thr = max(12.0, float(np.percentile(grad, 75)))
        edge_mask = grad >= g_thr
        has_edges = int(np.count_nonzero(edge_mask)) >= 80

        diff0 = np.abs(c_norm - r)
        d0_all = float(np.median(diff0))
        d0_edge = float(np.median(diff0[edge_mask])) if has_edges else d0_all
        # 320px küçültmede 1.5-2 px gerçek kamera titremesi ~0.4-0.5 px (d0_edge ~1.8-2.5) üretir;
        # yalnız neredeyse sıfır farkta (<=1.2) ECC'yi atla, aksi halde warp sonrası iyileşmeyi doğrula!
        if d0_all <= 1.2 and d0_edge <= 1.4:
            return np.eye(2, 3, dtype=np.float32), 0.0

        try:
            win = cv2.createHanningWindow((c.shape[1], c.shape[0]), cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(r, c_norm, win)
        except cv2.error:
            dx, dy, resp = 0.0, 0.0, 0.0
        W = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
        if resp < 0.08:
            W = np.eye(2, 3, dtype=np.float32)
        if _fs("stabilize_ecc", True):
            try:
                crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
                cc, W2 = cv2.findTransformECC(r, c_norm, W.copy(), cv2.MOTION_EUCLIDEAN, crit, None, 5)
                if cc > 0.6 and abs(W2[0, 2] - dx) < 0.1 * c.shape[1] + 3 and abs(W2[1, 2] - dy) < 0.1 * c.shape[0] + 3:
                    W = W2.astype(np.float32)
            except cv2.error:
                pass
        # Hizalama gerçekten tüm sahnedeki kenar farkını belirgin azaltıyor mu?
        warped_s = cv2.warpAffine(
            c_norm, W, (c.shape[1], c.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        diff1 = np.abs(warped_s - r)
        d1_all = float(np.median(diff1))
        d1_edge = float(np.median(diff1[edge_mask])) if has_edges else d1_all
        if d1_edge >= d0_edge * 0.78 and d1_all >= d0_all * 0.78:
            return np.eye(2, 3, dtype=np.float32), 0.0
        W = W.copy()
        W[0, 2] /= f
        W[1, 2] /= f
        shift = float(math.hypot(W[0, 2], W[1, 2]))
        return W, shift

    # ------------------------------------------------------------------ yardımcılar
    def _gain_correct(self, cur: np.ndarray, bg_u8: np.ndarray, roi_r) -> np.ndarray:
        """Kanal bazlı pozlama / beyaz dengesi telafisi (yalnız ön plan olmayan zeminden ölçülür)."""
        x1, y1, x2, y2 = roi_r
        c = cur[y1:y2:3, x1:x2:3].reshape(-1, 3).astype(np.float32)
        b = bg_u8[y1:y2:3, x1:x2:3].reshape(-1, 3).astype(np.float32)
        if self._last_fg is not None:
            m = self._last_fg[y1:y2:3, x1:x2:3].reshape(-1) == 0
            if np.count_nonzero(m) > 200:
                c, b = c[m], b[m]
        if c.shape[0] < 50:
            return cur
        cm = np.median(c, axis=0)
        bm = np.median(b, axis=0)
        gains = np.clip(bm / np.maximum(cm, 4.0), 0.55, 1.8)
        if np.all(np.abs(gains - 1.0) < 0.02):
            return cur
        out = cur.astype(np.float32) * gains.reshape(1, 1, 3).astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    def _tolerant_diff(self, cur: np.ndarray, bg_u8: np.ndarray, tol: Optional[int] = None) -> np.ndarray:
        if tol is None:
            tol = int(_fs("align_tolerance_px", 1))
        if tol > 0:
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * tol + 1, 2 * tol + 1))
            bmin, bmax = cv2.erode(bg_u8, k), cv2.dilate(bg_u8, k)
        else:
            bmin = bmax = bg_u8
        d = cv2.max(cv2.subtract(cur, bmax), cv2.subtract(bmin, cur))
        return d.max(axis=2)

    @staticmethod
    def _local_ncc_stats(cur_bgr: np.ndarray, bg_bgr: np.ndarray, ksize: int = 11):
        """Hızlı kutu-filtreli yerel NCC ve doku standart sapması (desenli halı + şeffaf cam + gölge ayrımı)."""
        cg = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mu_c = cv2.blur(cg, (ksize, ksize))
        mu_b = cv2.blur(bg, (ksize, ksize))
        var_c = np.maximum(0.0, cv2.blur(cg * cg, (ksize, ksize)) - mu_c * mu_c)
        var_b = np.maximum(0.0, cv2.blur(bg * bg, (ksize, ksize)) - mu_b * mu_b)
        cov = cv2.blur(cg * bg, (ksize, ksize)) - mu_c * mu_b
        c_stab = 25.0
        ncc = (cov + c_stab) / (np.sqrt((var_c + c_stab) * (var_b + c_stab)) + 1e-6)
        return ncc, np.sqrt(var_b), np.sqrt(var_c)

    def _is_shadow_or_light(self, cur: np.ndarray, bg: np.ndarray, mask: np.ndarray) -> bool:
        """Bölge düzeyinde yedek gölge/ışık testi: renk değişmeden, doku korunarak kararma/aydınlanma."""
        if np.count_nonzero(mask) < 10:
            return True
        cl = cv2.cvtColor(cur, cv2.COLOR_BGR2LAB).astype(np.float32)
        bl = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
        sel = mask > 0
        ratio = (cl[:, :, 0][sel] + 5.0) / (bl[:, :, 0][sel] + 5.0)
        med = float(np.median(ratio))
        chroma = np.hypot(cl[:, :, 1] - bl[:, :, 1], cl[:, :, 2] - bl[:, :, 2])[sel]
        chroma_ok = float(np.percentile(chroma, 80)) < float(_fs("shadow_max_chroma", 9.0))
        uniform = float(np.std(ratio)) < 0.14
        dark = 0.28 <= med <= 0.94
        light = 1.06 <= med <= 1.70
        if not (chroma_ok and uniform and (dark or light)):
            return False
        cg = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bgg = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)
        inner = cv2.erode(mask, self._k3) > 0
        if np.count_nonzero(inner) >= 12:
            bv, cv_ = bgg[inner], cg[inner]
            if float(np.std(bv)) > 5.0:
                bz, cz = bv - bv.mean(), cv_ - cv_.mean()
                ncc = float(np.sum(bz * cz) / (math.sqrt(float(np.sum(bz * bz)) * float(np.sum(cz * cz))) + 1e-6))
                return ncc > float(_fs("shadow_min_texture_ncc", 0.55))
        gc = cv2.magnitude(cv2.Sobel(cg, cv2.CV_32F, 1, 0), cv2.Sobel(cg, cv2.CV_32F, 0, 1))
        gb = cv2.magnitude(cv2.Sobel(bgg, cv2.CV_32F, 1, 0), cv2.Sobel(bgg, cv2.CV_32F, 0, 1))
        edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, self._k5) > 0
        if np.count_nonzero(edge) < 4:
            return True
        edge_gain = float(np.percentile(gc[edge] - gb[edge], 90))
        contrast = float(np.mean(np.abs(cl[:, :, 0][sel] - bl[:, :, 0][sel])))
        sharpness = edge_gain / (4.0 * contrast + 1.0)
        return sharpness < float(_fs("shadow_max_sharpness", 0.30))

    @staticmethod
    def _box_iou(a, b) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / float(area_a + area_b - inter)

    @staticmethod
    def _box_overlap_min(a, b) -> float:
        """İç içe (kapsama) örtüşme oranı: küçük kutunun ne kadarı büyük kutunun içinde?"""
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / float(min(area_a, area_b))

    @staticmethod
    def _pad_work_box(wb: List[int], ww: int, wh: int, frac: float = 0.18, min_px: int = 14) -> List[int]:
        bw = max(1, wb[2] - wb[0])
        bh = max(1, wb[3] - wb[1])
        pad = max(min_px, int(frac * max(bw, bh)))
        return [
            max(0, int(wb[0]) - pad),
            max(0, int(wb[1]) - pad),
            min(ww, int(wb[2]) + pad),
            min(wh, int(wb[3]) + pad),
        ]

    # ------------------------------------------------------------------ emme & kalıcı tekrar koruması
    def absorb_box(self, bbox: List[int]) -> None:
        """Onaylanan (veya emilmek istenen) nesneyi tüm kenar/gölge halkasıyla birlikte güncel zemine
        kalıcı olarak emer; cisim zeminden gerçekten kaldırılana kadar bir daha algılanmaz."""
        if self._bg is None or self._last_aligned is None:
            return
        now = time.time()
        h, w = self._bg.shape[:2]
        wb = self._orig_to_work(bbox)
        wb = [max(0, min(w - 1, wb[0])), max(0, min(h - 1, wb[1])),
              max(1, min(w, wb[2])), max(1, min(h, wb[3]))]
        if wb[2] <= wb[0] or wb[3] <= wb[1]:
            return

        # Kutu kenarına yapışık canlı ön-plan (rim/gölge) piksellerini de yakalayıp eksiksiz em
        if self._last_fg is not None and self._last_fg.shape[:2] == (h, w):
            wb_exp = self._expand_wb_with_fg(wb, w, h)
        else:
            wb_exp = wb

        self._absorb_work(wb_exp)

        # Aynı bölgede zaten emilmiş kayıt varsa birleştir, yoksa yeni kayıt aç
        merged_entry = None
        wb_pad = self._pad_work_box(wb_exp, w, h, frac=0.16, min_px=12)
        for ab in self._absorbed_boxes:
            if self._box_iou(ab["wbox"], wb_exp) >= 0.22 or self._box_overlap_min(wb_exp, ab["wbox"]) >= 0.50:
                ab["wbox"] = [
                    min(ab["wbox"][0], wb_exp[0]), min(ab["wbox"][1], wb_exp[1]),
                    max(ab["wbox"][2], wb_exp[2]), max(ab["wbox"][3], wb_exp[3]),
                ]
                ab["obox"] = self._work_to_orig(ab["wbox"])
                ab["ts"] = now
                ab["settle_until"] = max(ab["settle_until"], now + 2.5)
                ab["empty_since"] = None
                merged_entry = ab
                break
        if merged_entry is None:
            self._absorbed_boxes.append({
                "wbox": wb_exp,
                "obox": self._work_to_orig(wb_exp),
                "ts": now,
                "settle_until": now + 2.5,
                "empty_since": None,
            })
            if len(self._absorbed_boxes) > 80:
                self._absorbed_boxes = self._absorbed_boxes[-80:]

        if self._bg_orig is not None and self._last_raw_frame is not None:
            fh, fw = self._bg_orig.shape[:2]
            obox = self._work_to_orig(wb_exp)
            pad_o = max(12, int(0.18 * max(obox[2] - obox[0], obox[3] - obox[1])))
            ox1, oy1 = max(0, int(obox[0]) - pad_o), max(0, int(obox[1]) - pad_o)
            ox2, oy2 = min(fw, int(obox[2]) + pad_o), min(fh, int(obox[3]) + pad_o)
            if ox2 > ox1 and oy2 > oy1 and self._last_raw_frame.shape == self._bg_orig.shape:
                self._bg_orig[oy1:oy2, ox1:ox2] = self._last_raw_frame[oy1:oy2, ox1:ox2]

        # Emilmiş bölgeye değen veya içinde kalan tüm aktif izleri temizle
        cleaned_tracks = []
        for t in self._tracks:
            tb = t["wbox"]
            tcx, tcy = (tb[0] + tb[2]) * 0.5, (tb[1] + tb[3]) * 0.5
            inside_pad = (wb_pad[0] <= tcx <= wb_pad[2] and wb_pad[1] <= tcy <= wb_pad[3])
            if (
                self._box_iou(tb, wb_exp) >= 0.15
                or self._box_overlap_min(tb, wb_pad) >= 0.35
                or inside_pad
            ):
                continue
            cleaned_tracks.append(t)
        self._tracks = cleaned_tracks

    def _expand_wb_with_fg(self, wb: List[int], w: int, h: int) -> List[int]:
        """Emilecek kutunun kenarına yapışık olan ön-plan bileşenlerini makul sınırlar içinde
        birleştirir ki cismin diğer yarısı veya kenar şeridi geride kalmasın."""
        try:
            fg = self._last_fg
            if fg is None or not np.any(fg):
                return wb
            wb_area = float(max(1, (wb[2] - wb[0]) * (wb[3] - wb[1])))
            max_allowed = min(float(w * h) * 0.30, max(wb_area * 2.5, 16000.0))
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                cv2.dilate(fg, self._k5), connectivity=8
            )
            rx1, ry1, rx2, ry2 = wb
            touch_pad = self._pad_work_box(wb, w, h, frac=0.12, min_px=8)
            for i in range(1, n):
                gx, gy, gw, gh, _ = stats[i]
                cb = [gx, gy, gx + gw, gy + gh]
                if self._box_iou(cb, touch_pad) <= 0.0 and self._box_overlap_min(cb, touch_pad) <= 0.0:
                    continue
                cand_u = [min(rx1, cb[0]), min(ry1, cb[1]), max(rx2, cb[2]), max(ry2, cb[3])]
                cand_area = float((cand_u[2] - cand_u[0]) * (cand_u[3] - cand_u[1]))
                if cand_area <= max_allowed:
                    rx1, ry1, rx2, ry2 = cand_u
            return [max(0, rx1), max(0, ry1), min(w, rx2), min(h, ry2)]
        except Exception:
            return wb

    def _absorb_work(self, wb: List[int], frac: float = 0.18, min_px: int = 12) -> None:
        h, w = self._bg.shape[:2]
        x1, y1, x2, y2 = self._pad_work_box(wb, w, h, frac=frac, min_px=min_px)
        if x2 > x1 and y2 > y1:
            self._bg[y1:y2, x1:x2] = self._last_aligned[y1:y2, x1:x2].astype(np.float32)

    def _matches_absorbed_work(self, wb: List[int], ww: int, wh: int) -> Optional[Dict[str, Any]]:
        """Bir çalışma kutusu hâlen zeminde duran emilmiş bir cismin üstünde veya kenar şeridindeyse
        ilgili emilmiş kaydı döndürür."""
        wb_area = float(max(1, (wb[2] - wb[0]) * (wb[3] - wb[1])))
        wcx, wcy = (wb[0] + wb[2]) * 0.5, (wb[1] + wb[3]) * 0.5
        for ab in self._absorbed_boxes:
            aw = ab["wbox"]
            if self._box_iou(wb, aw) >= 0.22:
                return ab
            ab_pad = self._pad_work_box(aw, ww, wh, frac=0.18, min_px=14)
            ab_pad_area = float(max(1, (ab_pad[2] - ab_pad[0]) * (ab_pad[3] - ab_pad[1])))
            ovm = self._box_overlap_min(wb, ab_pad)
            if ovm >= 0.55 and wb_area <= ab_pad_area * 1.45:
                return ab
            # Küçük kenar/gölge şeridinin merkezi zaten emilmiş cismin dolgulu kutusu içindeyse
            if (
                ab_pad[0] <= wcx <= ab_pad[2]
                and ab_pad[1] <= wcy <= ab_pad[3]
                and wb_area <= ab_pad_area * 0.85
            ):
                return ab
        return None

    def is_absorbed_region(self, bbox: List[int]) -> bool:
        """Verilen orijinal kare kutusu hâlen zeminde duran emilmiş bir cisme ait mi?"""
        if self._bg is None or not self._absorbed_boxes:
            return False
        h, w = self._bg.shape[:2]
        wb = self._orig_to_work(bbox)
        return self._matches_absorbed_work(wb, w, h) is not None

    def _is_work_box_empty_floor(
        self,
        wb: List[int],
        cur_img: np.ndarray,
        init_u8: np.ndarray,
        all_neural_work: Optional[List[List[int]]] = None,
    ) -> bool:
        """Bir çalışma kutusunun gerçekten tamamen boş ilk zemine döndüğünü doğrular.
        Şeffaf cam bardak / şişe gibi %80'i zemini gösteren cisimlerin 'kaldırıldı' sanılıp
        sonsuz döngüde tekrar algılanmasını önlemek için 4 şartın TÜMÜNÜ birlikte arar:
          1) YOLOE o noktada hâlâ bir cisim görmemeli
          2) Ortalama fark düşük olmalı (< 10 br)
          3) Cam kenarı / parlama kalıntısı olmamalı (p95 < 11 br VE >10 br piksel oranı < %2.5)
          4) Yerel doku ilk zeminle yüksek uyumlu olmalı (ort. NCC > 0.70, p10 NCC > 0.35)"""
        h, w = init_u8.shape[:2]
        x1, y1 = max(0, min(w - 1, int(wb[0]))), max(0, min(h - 1, int(wb[1])))
        x2, y2 = max(x1 + 1, min(w, int(wb[2]))), max(y1 + 1, min(h, int(wb[3])))
        if x2 - x1 < 6 or y2 - y1 < 6:
            return False
        box = [x1, y1, x2, y2]

        # 1) YOLOE hâlâ burada bir cisim (ör. şeffaf cam bardak) görüyorsa ASLA boş sayma!
        if all_neural_work:
            for yb in all_neural_work:
                if self._box_iou(box, yb) >= 0.28 or self._box_overlap_min(box, yb) >= 0.55:
                    return False

        cur_p = cur_img[y1:y2, x1:x2]
        ini_p = init_u8[y1:y2, x1:x2]
        d_init = self._tolerant_diff(cur_p, ini_p, tol=1)
        # 2) Ortalama fark + 3) Şeffaf cam kenarı / ince halka koruması (yoloe-kurtarma ile tam simetri!)
        if float(np.mean(d_init)) >= 10.0:
            return False
        if float(np.percentile(d_init, 95)) >= 11.0:
            return False
        if float(np.mean(d_init > 10)) >= 0.025:
            return False

        # 4) Doku koruması (cam kenarı veya gövdesi yerel NCC'yi düşürür)
        ncc_init, _, _ = self._local_ncc_stats(cur_p, ini_p, ksize=7)
        if float(np.mean(ncc_init)) <= 0.70 or float(np.percentile(ncc_init, 10)) <= 0.35:
            return False
        return True

    def is_region_empty_floor(self, bbox: List[int]) -> bool:
        """Verilen orijinal kare kutusundaki cisim kaldırılıp altından ilk boş zemin çıktı mı?"""
        if self._last_aligned is None or self._init_bg is None:
            return False
        wb = self._orig_to_work(bbox)
        init_u8 = cv2.convertScaleAbs(self._init_bg)
        return self._is_work_box_empty_floor(
            wb, self._last_aligned, init_u8, all_neural_work=self._last_all_neural_work
        )

    # ------------------------------------------------------------------ ana döngü
    def update(
        self,
        frame_bgr: np.ndarray,
        roi_enabled: bool = False,
        roi: Optional[Dict[str, float]] = None,
        person_boxes: Optional[List[List[int]]] = None,
        neural_boxes: Optional[List[List[int]]] = None,
        furniture_boxes: Optional[List[List[int]]] = None,
        has_osd: bool = True,
        all_neural_boxes: Optional[List[List[int]]] = None,
    ) -> List[Dict[str, Any]]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        now = time.time()
        fh, fw = frame_bgr.shape[:2]
        self._last_raw_frame = frame_bgr
        crop, scale, (ww, wh), roi_r = self._geometry(fw, fh, roi_enabled, roi, has_osd=has_osd)
        key = (fw, fh) + tuple(crop)
        if key != self._geom_key:
            self.reset_background()
            self._geom_key = key
        self._crop, self._scale = crop, scale

        sub = frame_bgr[crop[1]:crop[3], crop[0]:crop[2]]
        work = cv2.resize(sub, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else sub.copy()
        # (3,3) hafif bulanıklaştırma: gürültüyü azaltır ama ince cam kenarı / küçük cismi silmez
        work = cv2.GaussianBlur(work, (3, 3), 0)
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

        # ---------------- 1) Zemin öğrenme (hizalanmış karelerin medyanı)
        if self._bg is None:
            if self._warm_ref_gray is None:
                self._warm_ref_gray = gray
                self._warm_frames = [work]
                self._warm_orig_frames = [frame_bgr.copy()]
                self._scene_state = "zemin öğreniliyor"
                return []
            W, _ = self._estimate_warp(gray, self._warm_ref_gray)
            if W is not None:
                al = cv2.warpAffine(work, W, (ww, wh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
                self._warm_frames.append(al)
                if len(self._warm_orig_frames) < 5:
                    self._warm_orig_frames.append(frame_bgr.copy())
            if len(self._warm_frames) >= self._warmup_target:
                med = np.median(np.stack(self._warm_frames, axis=0), axis=0).astype(np.float32)
                self._bg = med
                self._init_bg = med.copy()
                # Tam çözünürlüklü temiz zemin medyanı (VLM ÖNCE/SONRA referansı)
                if self._warm_orig_frames:
                    self._bg_orig = np.median(np.stack(self._warm_orig_frames, axis=0), axis=0).astype(np.uint8)
                    self._init_bg_orig = self._bg_orig.copy()
                self._prev_aligned_gray = cv2.cvtColor(med.astype(np.uint8), cv2.COLOR_BGR2GRAY)
                self._last_aligned = med.astype(np.uint8)
                self._warm_frames = []
                self._warm_orig_frames = []
                self._scene_state = "sakin"
            return []

        bg_u8 = cv2.convertScaleAbs(self._bg)
        bg_gray = cv2.cvtColor(bg_u8, cv2.COLOR_BGR2GRAY)

        # ---------------- 2) Kamera titremesi telafisi
        W, shift = self._estimate_warp(gray, bg_gray)
        if W is None:
            if self._align_fail_since is None:
                self._align_fail_since = now
            if now - self._align_fail_since > float(_fs("relearn_after_camera_move_sec", 2.0)):
                self._relearn("kamera oynadı, zemin yeniden öğreniliyor")
            else:
                self._scene_state = "kamera hareket ediyor"
            return []
        self._align_fail_since = None
        self._last_shift = shift / max(scale, 1e-6)
        max_shift = float(_fs("max_camera_shift_frac", 0.05)) * min(ww, wh) + 2.0
        if shift > max_shift:
            if self._big_change_since is None:
                self._big_change_since = now
            if now - self._big_change_since > float(_fs("relearn_after_camera_move_sec", 2.0)):
                self._relearn("kamera kaydı, zemin yeniden öğreniliyor")
            else:
                self._scene_state = "kamera hareket ediyor"
                self._hold_all(now)
            return []
        self._W = W
        if shift > 0.3:
            aligned = cv2.warpAffine(work, W, (ww, wh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_REPLICATE)
            valid = cv2.warpAffine(np.full((wh, ww), 255, np.uint8), W, (ww, wh),
                                   flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
            valid = cv2.erode(valid, self._k5)
        else:
            aligned = work
            valid = None

        # ---------------- 3) Pozlama / beyaz dengesi telafisi
        aligned = self._gain_correct(aligned, bg_u8, roi_r)
        self._last_aligned = aligned
        agray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)

        rx1, ry1, rx2, ry2 = roi_r
        roi_mask = np.zeros((wh, ww), np.uint8)
        roi_mask[ry1:ry2, rx1:rx2] = 255
        if valid is not None:
            roi_mask = cv2.bitwise_and(roi_mask, valid)
        roi_area = float(max(1, np.count_nonzero(roi_mask)))

        # ---------------- 4) İnsan ve mobilya (sandalye vb.) maskeleri
        person_mask = np.zeros((wh, ww), np.uint8)
        pad_ratio = float(_fs("person_mask_pad", 0.06))
        max_pad_px = int(_fs("person_mask_max_pad_px", 24))
        for pb in person_boxes or []:
            b = self._orig_to_work(pb[:4])
            pw, ph = b[2] - b[0], b[3] - b[1]
            px_pad = min(max_pad_px, int(pw * pad_ratio))
            py_pad = min(max_pad_px, int(ph * pad_ratio))
            x1 = max(0, b[0] - px_pad)
            y1 = max(0, b[1] - py_pad)
            x2 = min(ww, b[2] + px_pad)
            y2 = min(wh, b[3] + py_pad)
            if x2 > x1 and y2 > y1:
                person_mask[y1:y2, x1:x2] = 255

        furniture_mask = np.zeros((wh, ww), np.uint8)
        for fb in furniture_boxes or []:
            b = self._orig_to_work(fb[:4])
            x1 = max(0, b[0] - 8)
            y1 = max(0, b[1] - 8)
            x2 = min(ww, b[2] + 8)
            y2 = min(wh, b[3] + 8)
            if x2 > x1 and y2 > y1:
                furniture_mask[y1:y2, x1:x2] = 255

        # ---------------- 5) Hareket (hizalanmış ardışık kareler)
        prev = self._prev_aligned_gray if self._prev_aligned_gray is not None else agray
        motion = cv2.absdiff(agray, prev)
        self._prev_aligned_gray = agray
        _, motion_mask = cv2.threshold(motion, int(_fs("motion_threshold", 18)), 255, cv2.THRESH_BINARY)
        motion_mask = cv2.bitwise_and(cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, self._k3), roi_mask)
        motion_mask = cv2.dilate(motion_mask, self._k5)
        motion_ratio = float(np.count_nonzero(motion_mask)) / roi_area
        if motion_ratio > 0.003:
            self._last_any_motion_ts = now
        if motion_ratio > float(_fs("global_motion_ratio", 0.10)):
            self._last_global_motion_ts = now
        global_calm = now - self._last_global_motion_ts >= float(_fs("calm_after_motion_sec", 0.5))

        # ---------------- 6) Üçlü sinyal + Piksel bazlı gölge baskılama
        tol_px = int(_fs("align_tolerance_px", 1))
        # Sabit kamerada kayma < 1.2 px iken 1 px tolerans; telefon/PC kamerasında titreme >= 1.2 px ise
        # 2 px tolerans ile mevcut cisim kenarlarında yalancı halka oluşmasını engelle!
        eff_tol = 2 if shift >= 1.2 else min(tol_px, 1)
        diff_rgb = self._tolerant_diff(aligned, bg_u8, tol=eff_tol)
        diff_rgb[roi_mask == 0] = 0
        roi_vals = diff_rgb[ry1:ry2:2, rx1:rx2:2]
        noise = float(np.median(roi_vals)) if roi_vals.size else 0.0
        thr = int(min(65, max(float(_fs("fg_threshold", 22)), noise * 3.0 + 10)))
        fg_rgb = diff_rgb > thr

        # LAB renk (chroma) farkı + parlaklık oranı (titreme varsa kayma toleransı uygula!)
        cl = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
        bl = cv2.cvtColor(bg_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma_diff_raw = np.hypot(cl[:, :, 1] - bl[:, :, 1], cl[:, :, 2] - bl[:, :, 2])
        if shift >= 0.8:
            k_tol = 2 * eff_tol + 1
            chroma_diff = cv2.erode(chroma_diff_raw, np.ones((k_tol, k_tol), np.uint8))
        else:
            chroma_diff = chroma_diff_raw
        l_ratio = (cl[:, :, 0] + 5.0) / (bl[:, :, 0] + 5.0)

        chroma_vals = chroma_diff[ry1:ry2:2, rx1:rx2:2]
        chroma_noise = float(np.median(chroma_vals)) if chroma_vals.size else 0.0
        thr_chroma = max(float(_fs("fg_chroma_threshold", 13.0)), chroma_noise * 3.2 + 7.0)
        fg_chroma = chroma_diff > thr_chroma

        # Yerel yapısal/doku bozulması (NCC): desenli halıda şeffaf cam / metal / koyu cisim yakalar.
        # Kayma/titreme sırasında (shift >= 0.8) 1-2 px kayan sabit desenlerin NCC'yi sahte bozmaması
        # için kayma-toleranslı RGB farkıyla (diff_rgb) kapılanır!
        ncc, std_b, std_c = self._local_ncc_stats(aligned, bg_u8, ksize=11)
        ncc_thr = float(_fs("fg_ncc_threshold", 0.42)) if shift < 1.2 else 0.25
        struct_min_diff = 10 if shift >= 0.8 else 4
        fg_struct = (ncc < ncc_thr) & (np.maximum(std_b, std_c) > 10.0) & (diff_rgb > struct_min_diff)

        # Piksel bazlı gölge & parlama baskılama (gruplamadan ÖNCE!)
        # Gölge: renk değişmeden kararır ve halı dokusunu korur (yüksek NCC) ya da düz zeminde kenarsızdır
        shadow_chroma_max = float(_fs("shadow_max_chroma", 9.0))
        low_chroma = chroma_diff < shadow_chroma_max
        is_dark_shadow = (l_ratio >= 0.26) & (l_ratio <= 0.94)
        is_bright_glare = (l_ratio >= 1.08) & (l_ratio <= 1.65)
        tex_preserved_dark = ((std_b > 7.0) & (ncc > 0.60)) | ((std_b <= 7.0) & (std_c < 7.0))
        tex_preserved_bright = (std_b > 7.0) & (ncc > 0.72)
        shadow_px = low_chroma & ((is_dark_shadow & tex_preserved_dark) | (is_bright_glare & tex_preserved_bright))

        fg_bool = (fg_rgb | fg_chroma | fg_struct) & (~shadow_px) & (roi_mask > 0)
        fg = (fg_bool.astype(np.uint8)) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._k3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._k5)
        self._last_fg = fg

        fg_ratio = float(np.count_nonzero(fg)) / roi_area
        if fg_ratio > float(_fs("big_change_ratio", 0.45)):
            if self._big_change_since is None:
                self._big_change_since = now
            if now - self._big_change_since > float(_fs("relearn_after_big_change_sec", 4.0)) and global_calm:
                self._relearn("ışık/sahne değişti, zemin yeniden öğreniliyor")
            else:
                self._scene_state = "ani ışık değişimi"
                self._hold_all(now)
            return []
        self._big_change_since = None

        # Yavaş arka plan uyumu: sadece sahne tamamen sakinken ve bekleyen aday yokken
        # (zayıf/şeffaf bir cisim onaylanmadan arka plana erimesin!)
        if global_calm and not self._tracks and (now - self._last_any_motion_ts > 1.5):
            upd = cv2.bitwise_not(cv2.dilate(fg, self._k5, iterations=3))
            upd[person_mask > 0] = 0
            upd[motion_mask > 0] = 0
            cv2.accumulateWeighted(aligned, self._bg, float(_fs("bg_learn_rate", 0.005)), mask=upd)

        # ---------------- 6b) Kalıcı emilmiş cisim bakımı (oturma güncellemesi + kaldırılma tespiti)
        init_u8 = cv2.convertScaleAbs(self._init_bg)
        all_neural_work: List[List[int]] = []
        for nb_orig in (all_neural_boxes if all_neural_boxes is not None else (neural_boxes or [])):
            wb_n = self._orig_to_work(nb_orig[:4])
            nx1_n, ny1_n = max(rx1, wb_n[0]), max(ry1, wb_n[1])
            nx2_n, ny2_n = min(rx2, wb_n[2]), min(ry2, wb_n[3])
            if nx2_n - nx1_n >= 8 and ny2_n - ny1_n >= 8:
                all_neural_work.append([nx1_n, ny1_n, nx2_n, ny2_n])
        self._last_all_neural_work = all_neural_work

        if self._absorbed_boxes:
            kept_abs: List[Dict[str, Any]] = []
            for ab in self._absorbed_boxes:
                ax1, ay1, ax2, ay2 = ab["wbox"]
                ax1, ay1 = max(0, min(ww - 1, ax1)), max(0, min(wh - 1, ay1))
                ax2, ay2 = max(ax1 + 1, min(ww, ax2)), max(ay1 + 1, min(wh, ay2))
                if ax2 - ax1 < 6 or ay2 - ay1 < 6:
                    continue
                if np.any(person_mask[ay1:ay2, ax1:ax2]):
                    kept_abs.append(ab)
                    continue
                ab_mot = float(np.count_nonzero(motion_mask[ay1:ay2, ax1:ax2])) / float(max(1, (ax2 - ax1) * (ay2 - ay1)))
                if ab_mot > 0.15:
                    kept_abs.append(ab)
                    continue

                # Cisim yerinden gerçekten kaldırılıp ilk temiz zemin geri geldi mi?
                # (Şeffaf cam bardak dahil hiçbir cisim yerindeyken 'boş' sayılmaz!)
                is_empty_now = self._is_work_box_empty_floor(
                    [ax1, ay1, ax2, ay2], aligned, init_u8, all_neural_work=all_neural_work
                )

                if is_empty_now:
                    if ab["empty_since"] is None:
                        ab["empty_since"] = now
                    if now - ab["empty_since"] >= 1.5:
                        # Temiz ilk zemini geri yükle ki ileride bu noktaya YENİ cisim atılırsa algılansın
                        px1, py1, px2, py2 = self._pad_work_box(ab["wbox"], ww, wh, frac=0.16, min_px=12)
                        self._bg[py1:py2, px1:px2] = self._init_bg[py1:py2, px1:px2]
                        if self._bg_orig is not None and self._init_bg_orig is not None:
                            ob_r = self._work_to_orig([px1, py1, px2, py2])
                            oh_r, ow_r = self._bg_orig.shape[:2]
                            rx1o, ry1o = max(0, ob_r[0]), max(0, ob_r[1])
                            rx2o, ry2o = min(ow_r, ob_r[2]), min(oh_r, ob_r[3])
                            if rx2o > rx1o and ry2o > ry1o:
                                self._bg_orig[ry1o:ry2o, rx1o:rx2o] = self._init_bg_orig[ry1o:ry2o, rx1o:rx2o]
                        continue
                    kept_abs.append(ab)
                else:
                    ab["empty_since"] = None
                    # Emme sonrası 2.5 sn boyunca cismin son oturma/gölge değişimlerini sessizce zemine işle
                    if now <= ab["settle_until"] and global_calm:
                        px1, py1, px2, py2 = self._pad_work_box(ab["wbox"], ww, wh, frac=0.16, min_px=12)
                        sub_pm = person_mask[py1:py2, px1:px2]
                        sub_upd = (sub_pm == 0).astype(np.uint8) * 255
                        cv2.accumulateWeighted(aligned[py1:py2, px1:px2], self._bg[py1:py2, px1:px2], 0.35, mask=sub_upd)
                    kept_abs.append(ab)
            self._absorbed_boxes = kept_abs

        # ---------------- 7) Parçaları tek nesnede grupla
        roi_w, roi_h = max(1, rx2 - rx1), max(1, ry2 - ry1)
        gk = max(5, int(float(_fs("group_dist_frac", 0.032)) * max(roi_w, roi_h)) | 1)
        group = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gk, gk)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(group, connectivity=8)

        min_area = float(_fs("min_blob_area_px", 40)) * (scale if scale < 1.0 else 1.0)
        min_area = max(16.0, min_area)
        min_side = max(4, int(_fs("min_blob_side_px", 6) * (scale if scale < 1.0 else 1.0)))
        max_area = roi_area * float(_fs("max_blob_roi_frac", 0.6))
        border_m = int(_fs("border_margin_px", 4))

        candidates: List[List[int]] = []
        for i in range(1, n):
            gx, gy, gw, gh, _ = stats[i]
            comp = (labels[gy:gy + gh, gx:gx + gw] == i)
            sub_fg = fg[gy:gy + gh, gx:gx + gw].copy()
            sub_fg[~comp] = 0
            area = float(np.count_nonzero(sub_fg))
            if area < min_area:
                continue
            ys, xs = np.nonzero(sub_fg)
            x1, y1 = gx + int(xs.min()), gy + int(ys.min())
            x2, y2 = gx + int(xs.max()) + 1, gy + int(ys.max()) + 1
            bw, bh = x2 - x1, y2 - y1
            if min(bw, bh) < min_side:
                continue
            mask = fg[y1:y2, x1:x2].copy()
            mask[labels[y1:y2, x1:x2] != i] = 0
            box_motion = float(np.count_nonzero(motion_mask[y1:y2, x1:x2])) / float(max(1, bw * bh))

            if self.debug is not None:
                self.debug.append(([x1, y1, x2, y2], "aday"))
            if area > max_area:
                if global_calm and box_motion < 0.02 and not np.any(person_mask[y1:y2, x1:x2]):
                    self._bg[y1:y2, x1:x2] = aligned[y1:y2, x1:x2].astype(np.float32)
                continue
            if box_motion > 0.25:
                self._dbg([x1, y1, x2, y2], "hareket")
                continue

            cur_p = aligned[y1:y2, x1:x2]
            ex1, ey1 = max(0, x1 - 6), max(0, y1 - 6)
            ex2, ey2 = min(ww, x2 + 6), min(wh, y2 + 6)
            if np.any(person_mask[ey1:ey2, ex1:ex2]):
                self._dbg([x1, y1, x2, y2], "insan")
                continue

            # Mobilya (sandalye sırtı / ayağı / yatak kenarı) ROI içine taşarsa asla atık sayma!
            if np.any(furniture_mask[y1:y2, x1:x2]):
                f_cov = float(np.count_nonzero(furniture_mask[y1:y2, x1:x2])) / float(max(1, bw * bh))
                if f_cov > 0.25:
                    self._dbg([x1, y1, x2, y2], "mobilya")
                    continue

            # Akıllı kenar kontrolü: hareketliyse, ten rengi (uzanan kol) ise VEYA
            # ROI kenarı boyunca çok uzun bir şerit oluşturuyorsa (sandalye sırtı / bacak) ele;
            # ROI kenarına yakın bırakılmış normal boyutlu sabit cisimleri ASLA kaçırma!
            touches_lr = (x1 <= rx1 + border_m) or (x2 >= rx2 - border_m)
            touches_tb = (y1 <= ry1 + border_m) or (y2 >= ry2 - border_m)
            touches_border = touches_lr or touches_tb
            if touches_border and _fs("reject_border_touch", True):
                long_edge_intrusion = (touches_lr and bh > roi_h * 0.35 and bw < bh * 0.65) or (
                    touches_tb and bw > roi_w * 0.35 and bh < bw * 0.65
                )
                if box_motion > 0.04 or skin_ratio(cur_p, mask) > 0.22 or long_edge_intrusion:
                    self._dbg([x1, y1, x2, y2], "kenar-kol-mobilya")
                    continue

            near_motion = now - self._last_any_motion_ts < 0.3 and box_motion > 0.02
            if near_motion and skin_ratio(cur_p, mask) > float(_fs("max_skin_ratio", 0.30)):
                self._dbg([x1, y1, x2, y2], "ten")
                continue

            # Eski bir çöp kaldırıldı -> altından gerçekten tamamen ilk temiz zemin çıktı: sessizce geri yükle
            if self._is_work_box_empty_floor([x1, y1, x2, y2], aligned, init_u8, all_neural_work=all_neural_work):
                self._bg[y1:y2, x1:x2] = cur_p.astype(np.float32)
                if self._bg_orig is not None and self._init_bg_orig is not None:
                    ob_r = self._work_to_orig([x1, y1, x2, y2])
                    oh_r, ow_r = self._bg_orig.shape[:2]
                    rx1o, ry1o = max(0, ob_r[0]), max(0, ob_r[1])
                    rx2o, ry2o = min(ow_r, ob_r[2]), min(oh_r, ob_r[3])
                    if rx2o > rx1o and ry2o > ry1o:
                        self._bg_orig[ry1o:ry2o, rx1o:rx2o] = self._init_bg_orig[ry1o:ry2o, rx1o:rx2o]
                self._absorbed_boxes = [
                    ab for ab in self._absorbed_boxes
                    if self._box_iou(ab["wbox"], [x1, y1, x2, y2]) < 0.25
                    and self._box_overlap_min(ab["wbox"], [x1, y1, x2, y2]) < 0.45
                ]
                self._dbg([x1, y1, x2, y2], "ilk-zemin")
                continue

            # Hâlen zeminde duran, ZATEN SAYILMIŞ (emilmiş) bir cismin kenar/gölge/ışık şeridi mi?
            matched_ab = self._matches_absorbed_work([x1, y1, x2, y2], ww, wh)
            if matched_ab is not None:
                if global_calm and box_motion < 0.05 and not np.any(person_mask[ey1:ey2, ex1:ex2]):
                    self._bg[y1:y2, x1:x2] = cur_p.astype(np.float32)
                self._dbg([x1, y1, x2, y2], "emilmis-cisim")
                continue

            if self._is_shadow_or_light(cur_p, bg_u8[y1:y2, x1:x2], mask):
                self._dbg([x1, y1, x2, y2], "golge")
                continue
            candidates.append([x1, y1, x2, y2])

        # ---------------- 7b) GPU Yapay Zeka (YOLOE) yeni-cisim kurtarma ve parça birleştirme füzyonu
        # 1) Aynı fiziksel cismin 2 köşesi/kenarı ayrı leke çıktıysa tek bütün kutuda birleştirir
        # 2) Düz zemindeki şeffaf cam veya arka planla aynı tondaki cisimleri kurtarır
        if neural_boxes:
            for nb_orig in neural_boxes:
                wb = self._orig_to_work(nb_orig[:4])
                nx1 = max(rx1, wb[0])
                ny1 = max(ry1, wb[1])
                nx2 = min(rx2, wb[2])
                ny2 = min(ry2, wb[3])
                if nx2 - nx1 < min_side * 2 or ny2 - ny1 < min_side * 2:
                    continue
                n_area = float((nx2 - nx1) * (ny2 - ny1))
                if n_area > max_area:
                    continue
                # Zaten emilmiş (sayılmış) bir cisimle örtüşüyorsa veya kenarındaysa atla
                nb = [nx1, ny1, nx2, ny2]
                if self._matches_absorbed_work(nb, ww, wh) is not None:
                    continue
                # İnsan, mobilya maskesi veya yüksek hareket varsa bekle
                if np.any(person_mask[ny1:ny2, nx1:nx2]):
                    continue
                if np.any(furniture_mask[ny1:ny2, nx1:nx2]):
                    f_cov = float(np.count_nonzero(furniture_mask[ny1:ny2, nx1:nx2])) / max(1.0, n_area)
                    if f_cov > 0.25:
                        continue
                nb_motion = float(np.count_nonzero(motion_mask[ny1:ny2, nx1:nx2])) / max(1.0, n_area)
                if nb_motion > 0.20:
                    continue
                # Bu YOLOE cisminin içinde veya örtüşen TÜM zemin-farkı parçalarını tek bütün nesnede birleştir!
                hit_indices: List[int] = []
                for idx_c, cb in enumerate(candidates):
                    iou_c = self._box_iou(cb, nb)
                    ovm_c = self._box_overlap_min(cb, nb)
                    if iou_c > 0.20 or ovm_c > 0.45:
                        hit_indices.append(idx_c)
                if hit_indices:
                    if n_area <= roi_area * 0.35:
                        ux1, uy1, ux2, uy2 = nx1, ny1, nx2, ny2
                        for hi in hit_indices:
                            cb = candidates[hi]
                            ux1, uy1 = min(ux1, cb[0]), min(uy1, cb[1])
                            ux2, uy2 = max(ux2, cb[2]), max(uy2, cb[3])
                        merged_box = [ux1, uy1, ux2, uy2]
                        # İlk indeksi bütünleşik kutu yap, diğer alt-parçaları sil (çift sayım sıfır!)
                        candidates[hit_indices[0]] = merged_box
                        for hi in reversed(hit_indices[1:]):
                            candidates.pop(hi)
                else:
                    # Önerilen kutunun altında ilk zeminden gerçek bir değişim var mı doğrula:
                    # tol=1 kullanarak H.265 sıkıştırma titremesindeki sabit halı desenlerini (çiçek/motif) %100 ele,
                    # buna karşın ince kenarlı şeffaf camı (en az %4 piksel >10 br veya medyan NCC <0.65) yakala!
                    sub_d = self._tolerant_diff(aligned[ny1:ny2, nx1:nx2], bg_u8[ny1:ny2, nx1:nx2], tol=1)
                    sub_ncc = ncc[ny1:ny2, nx1:nx2]
                    changed_frac = float(np.mean(sub_d > 10))
                    if (changed_frac > 0.04 and float(np.percentile(sub_d, 95)) > 12.0) or float(np.median(sub_ncc)) < 0.65:
                        candidates.append(nb)
                        self._dbg(nb, "yoloe-kurtarma")

        # ---------------- 8) Takip ve onay
        matched = set()
        for wb in candidates:
            cx, cy = (wb[0] + wb[2]) * 0.5, (wb[1] + wb[3]) * 0.5
            best, best_score = None, 0.0
            for tr in self._tracks:
                if tr["track_id"] in matched:
                    continue
                iou = self._box_iou(tr["wbox"], wb)
                tcx, tcy = (tr["wbox"][0] + tr["wbox"][2]) * 0.5, (tr["wbox"][1] + tr["wbox"][3]) * 0.5
                d = math.hypot(cx - tcx, cy - tcy) / float(max(roi_w, roi_h))
                score = iou if iou > 0.1 else (0.05 if d < 0.05 else 0.0)
                if score > best_score:
                    best, best_score = tr, score
            if best is not None:
                matched.add(best["track_id"])
                iou = self._box_iou(best["wbox"], wb)
                if iou < float(_fs("stable_iou", 0.55)):
                    best["stable_since"] = now
                best["wbox"] = wb
                best["last_seen"] = now
                best["missing_since"] = None
                best["hits"] += 1
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                matched.add(tid)
                self._tracks.append({
                    "track_id": tid, "wbox": wb, "first_seen": now, "stable_since": now,
                    "last_seen": now, "missing_since": None, "hits": 1,
                })

        keep_missing = float(_fs("track_keep_missing_sec", 1.5))
        kept = []
        for tr in self._tracks:
            if tr["track_id"] not in matched:
                if tr["missing_since"] is None:
                    tr["missing_since"] = now
                if now - tr["missing_since"] <= keep_missing:
                    kept.append(tr)
            else:
                kept.append(tr)
        self._tracks = kept

        stable_time = float(_fs("stable_time_sec", 0.55))
        calm_person = float(_fs("calm_after_person_sec", 0.6))
        calm_motion = float(_fs("calm_after_motion_sec", 0.45))
        near_frac = float(_fs("near_zone_frac", 0.6))
        local_ratio = float(_fs("roi_motion_ratio", 0.015)) * 2.0
        any_person = any_motion = False
        confirmed: List[Dict[str, Any]] = []
        for tr in self._tracks:
            if tr["missing_since"] is not None:
                continue
            x1, y1, x2, y2 = tr["wbox"]
            pad = max(12, int(max(x2 - x1, y2 - y1) * near_frac))
            nx1, ny1, nx2, ny2 = max(0, x1 - pad), max(0, y1 - pad), min(ww, x2 + pad), min(wh, y2 + pad)
            ring = motion_mask[ny1:ny2, nx1:nx2].copy()
            ring[(y1 - ny1):(y2 - ny1), (x1 - nx1):(x2 - nx1)] = 0
            ring_moving = float(np.count_nonzero(ring)) / float(max(1, ring.size)) > local_ratio
            # Doğrudan cismin üstünde insan/el varsa her zaman beklet;
            # yakındaki sandalyede sabit oturan insan ise yalnız hareket ediyorsa beklet!
            dx1, dy1 = max(0, x1 - 6), max(0, y1 - 6)
            dx2, dy2 = min(ww, x2 + 6), min(wh, y2 + 6)
            direct_person = bool(np.any(person_mask[dy1:dy2, dx1:dx2]))
            near_moving_person = ring_moving and bool(np.any(person_mask[ny1:ny2, nx1:nx2]))
            if direct_person or near_moving_person:
                tr["person_ts"] = now
            if ring_moving:
                tr["motion_ts"] = now
            pw = now - tr.get("person_ts", 0.0) < calm_person
            mw = (not global_calm) or (now - tr.get("motion_ts", 0.0) < calm_motion)
            if pw or mw:
                tr["stable_since"] = max(tr["stable_since"], now - stable_time * 0.5)
                any_person |= pw
                any_motion |= mw
                continue
            if tr["hits"] >= 3 and now - tr["stable_since"] >= stable_time:
                ob = self._work_to_orig(self._to_current(tr["wbox"]))
                ob = [max(0, ob[0]), max(0, ob[1]), min(fw - 1, ob[2]), min(fh - 1, ob[3])]
                confirmed.append({
                    "track_id": tr["track_id"],
                    "bbox": ob,
                    "cx": (ob[0] + ob[2]) * 0.5 / max(1, fw),
                    "cy": (ob[1] + ob[3]) * 0.5 / max(1, fh),
                })
        if any_person:
            self._scene_state = "insan/kol var"
        elif any_motion:
            self._scene_state = "hareket var"
        else:
            self._scene_state = "sakin"
        return confirmed

    def _to_current(self, wb: List[int]) -> List[float]:
        """Zemin (hizalanmış) koordinatındaki kutuyu güncel karenin koordinatına taşır."""
        W = self._W
        pts = np.array([[wb[0], wb[1]], [wb[2], wb[1]], [wb[0], wb[3]], [wb[2], wb[3]]], np.float32)
        cur = pts @ W[:, :2].T + W[:, 2]
        return [float(cur[:, 0].min()), float(cur[:, 1].min()), float(cur[:, 0].max()), float(cur[:, 1].max())]

    def _dbg(self, box, reason: str) -> None:
        if self.debug is not None:
            self.debug.append((box, reason))

    def _hold_all(self, now: float) -> None:
        for tr in self._tracks:
            tr["stable_since"] = now

    def _relearn(self, state: str) -> None:
        nid = self._next_track_id
        key = self._geom_key
        self.reset_background()
        self._next_track_id = nid
        self._geom_key = key
        self._scene_state = state
