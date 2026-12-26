"""
Yeni Atılan Cisimleri Algılayan, Tekil Sayımlı 4 Kategorili Akıllı Atık Motoru
=============================================================================
- Yalnızca 4 kategori: Metal, Cam, Kağıt / Karton, Plastik
- GPU (RTX CUDA) varsa:
    * Qwen3-VL-4B-Instruct (4-bit) yerel Görsel-Dil Modeli ile dünya bilgisi + OCR +
      ÖNCE/SONRA karşılaştırmalı kesin malzeme sınıflandırması (tüm gerçek dünya cisimleri!)
    * YOLOE-11s-seg-pf (4585+ evrensel sınıf) ile anlık el/kol/parmak maskeleme ve
      şeffaf cam / düşük kontrastlı cisim kurtarma
    * YOLOv8s CUDA ile anlık insan/gövde algılama
- GPU yoksa (CPU yedek modu):
    * Özel-Atık-Modeli + ViT-Atık + YOLO-World + YOLOv8s ham kırpıntı topluluğu
- KRİTİK: Sınıflandırıcılara ve VLM'ye her zaman doğal HAM kamera görüntüsü verilir
  (CLAHE / keskinleştirme yalnızca canlı ekran görüntüsünde hafif uygulanır).
- Her yeni cisme kalıcı track_id verir: aynı cisim orada durduğu sürece ASLA 2 kez sayılmaz,
  2 kez geçmişe yazılmaz ve 2 kez sesli söylenmez.
"""

from __future__ import annotations

import math
import os
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import (
    COCO_TO_CATEGORY,
    CUSTOM_MODEL_SETTINGS,
    DATA_DIR,
    DEFAULT_DETECTOR_SETTINGS,
    FILTER_SETTINGS,
    HF_CACHE_DIR,
    MODELS_DIR,
    NON_WASTE_COCO_CLASSES,
    PHOTOS_DIR,
    PROMPT_TO_CATEGORY,
    SITE_CROPS_DIR,
    SITE_DATA_DIR,
    SNAPSHOTS_DIR,
    VIT_TO_CATEGORY,
    VLM_SETTINGS,
    WASTE_CATEGORIES,
    YOLOE_SETTINGS,
)
from drop_detector import NewObjectDropDetector, skin_ratio
from enhancer import FrameEnhancer

os.environ.setdefault("YOLO_CONFIG_DIR", str(DATA_DIR / "ultralytics"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# YOLOE-11s-seg-pf (4585 sınıf) insan / el / kol / ayak anahtar kelimeleri
_HUMAN_PART_WORDS = (
    "person", "human", "man", "woman", "boy", "girl", "child", "people",
    "hand", "finger", "thumb", "palm", "wrist", "arm", "elbow", "forearm",
    "foot", "feet", "leg", "knee", "ankle", "face", "head", "body", "skin",
)

# YOLOE arka plan / zemin yüzey sınıfları (bunlar yeni atılan cisim önerisi yapmamalı)
_SURFACE_IGNORE_WORDS = (
    "floor", "carpet", "rug", "mat", "doormat", "ground", "wall", "ceiling",
    "table", "desk", "counter", "shelf", "bed", "couch", "sofa", "chair",
    "shadow", "light", "reflection", "pattern", "texture", "wood", "tile",
    "curtain", "window", "door", "carpet", "linoleum", "pavement", "road",
    "sidewalk", "grass", "dirt", "soil", "blanket", "bedsheet", "sheet",
)


def _match_word(label: str, words: Tuple[str, ...]) -> bool:
    s = f" {label.lower().replace('_', ' ').replace('-', ' ')} "
    return any(f" {w} " in s or s.strip() == w for w in words)


def _load_turkish_font(size: int = 22) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for font_path in candidates:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


class WasteDetector:
    """Yeni atılan cisimleri tekil olarak yakalayan ve kesin çöp kategorisini döndüren motor."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vlm = None
        self._yoloe_model = None
        self._world_model = None
        self._coco_model = None
        self._vit_pipe = None
        self._custom_clf = None
        self._sr = None
        self._prev_frames: List[Tuple[float, np.ndarray]] = []
        self._last_tiled_run = 0.0
        self._coco_tile_model = None
        self._tiled_busy = False
        self._tiled_person: List[Tuple[List[float], float]] = []
        self._tiled_person_ts = 0.0
        self._last_yoloe_run: float = 0.0
        self._cached_neural_boxes: List[List[int]] = []
        self._cached_all_yoloe_objs: List[List[int]] = []
        self._cached_yoloe_humans: List[List[int]] = []
        self._baseline_neural_boxes: List[List[int]] = []
        self._baseline_captured: bool = False
        self._votes: Dict[int, Dict[str, Any]] = {}
        self._bg_crops_pending: bool = False
        self._last_raw_crop: Optional[np.ndarray] = None
        self._last_evidence: Dict[str, Any] = {}
        self._saved_crops_today: Tuple[str, int] = ("", 0)

        self._model_mode: str = "loading"  # loading | ready | error
        self._model_name: str = "Yapay Zeka Yükleniyor..."
        self._model_error: Optional[str] = None
        self._device: str = "cpu"

        self._detection_active: bool = False
        self._roi_drawn: bool = False
        self._roi_enabled: bool = False
        self._roi: Dict[str, float] = dict(DEFAULT_DETECTOR_SETTINGS["roi"])
        self._enhance_settings: Dict[str, Any] = dict(DEFAULT_DETECTOR_SETTINGS)

        self._active_detections: List[Dict[str, Any]] = []
        self._last_inference_ms: float = 0.0
        self._counts: Dict[str, int] = {k: 0 for k in WASTE_CATEGORIES}
        self._history: List[Dict[str, Any]] = []
        self._event_seq: int = 0

        self._locked_tracks: Dict[int, Dict[str, Any]] = {}
        self._logged_track_ids: Set[int] = set()
        self._logged_spots: List[Dict[str, Any]] = []
        self._present_objects: List[Dict[str, Any]] = []
        self._display_overlays: List[Dict[str, Any]] = []
        self._unknown_overlays: List[Dict[str, Any]] = []
        self._person_boxes: List[List[int]] = []
        self._furniture_boxes: List[List[int]] = []
        self._last_person_run: float = 0.0
        self._last_person_boxes_ts: float = 0.0

        self._font_label = _load_turkish_font(22)
        self._font_small = _load_turkish_font(15)
        self._font_stamp_lg = _load_turkish_font(24)
        self._font_stamp_md = _load_turkish_font(17)
        self._font_stamp_sm = _load_turkish_font(14)
        self._enhancer = FrameEnhancer()
        self._drop_detector = NewObjectDropDetector()

    def load_model(self) -> None:
        """GPU varsa Qwen3-VL-4B + YOLOE + YOLOv8s; CPU'da yedek topluluk modellerini yükler."""
        import torch
        from ultralytics import YOLO, YOLOE, YOLOWorld

        has_cuda = torch.cuda.is_available()
        self._device = "cuda:0" if has_cuda else "cpu"
        gpu_tag = f" ({torch.cuda.get_device_name(0)})" if has_cuda else " (CPU)"
        print(f"[Sistem] Hesaplama cihazı: {self._device}{gpu_tag}")

        loaded: List[str] = []
        vlm = None
        yoloe_model = None
        coco_model = None
        world_model = None
        vit_pipe = None
        custom_clf = None
        sr = None

        # 1) Birincil Beyin: Yerel Qwen3-VL-4B-Instruct (4-bit CUDA)
        if VLM_SETTINGS.get("enabled", True) and has_cuda:
            try:
                from vlm_classifier import VLMClassifier

                vlm = VLMClassifier(
                    model_id=str(VLM_SETTINGS["model_id"]),
                    cache_dir=HF_CACHE_DIR,
                    max_side=int(VLM_SETTINGS.get("max_side", 448)),
                    bg_max_side=int(VLM_SETTINGS.get("bg_max_side", 256)),
                    max_new_tokens=int(VLM_SETTINGS.get("max_new_tokens", 72)),
                    local_files_only=True,
                )
                if vlm.ok:
                    if VLM_SETTINGS.get("warmup", True):
                        vlm.warmup()
                    loaded.append("Qwen3-VL-4B")
                else:
                    vlm = None
            except Exception as exc:
                print(f"[VLM Uyarı] Yüklenemedi, yedek sınıflandırıcıya geçiliyor: {exc}")
                vlm = None

        # 2) Evrensel Prompt-Free Nesne + El/Kol Dedektörü (YOLOE-11s-seg-pf)
        yoloe_weights = YOLOE_SETTINGS.get("weights")
        if (
            YOLOE_SETTINGS.get("enabled", True)
            and yoloe_weights is not None
            and Path_exists(yoloe_weights)
            and (has_cuda or not YOLOE_SETTINGS.get("gpu_only", True))
        ):
            try:
                yoloe_model = YOLOE(str(yoloe_weights))
                yoloe_model.to(self._device)
                loaded.append("YOLOE")
                print(f"[YOLOE] yüklendi: {yoloe_weights} ({len(yoloe_model.names)} evrensel sınıf)")
            except Exception as exc:
                print(f"[YOLOE Uyarı] {exc}")
                yoloe_model = None

        # 3) YOLOv8s (COCO) — hızlı insan/gövde algılama
        # Not: GPU modunda VRAM tasarrufu için ikinci bir kopya (_coco_tile_model) GPU'ya yüklenmez;
        # parçalı tarama gerekirse CPU'da veya aynı modelle kilitli çalışır.
        coco_path = MODELS_DIR / "yolov8s.pt"
        try:
            if coco_path.exists():
                coco_model = YOLO(str(coco_path))
                if FILTER_SETTINGS.get("person_tiled_enabled", True) and not has_cuda:
                    self._coco_tile_model = YOLO(str(coco_path))
                coco_model.to(self._device)
                loaded.append("YOLOv8s")
        except Exception as exc:
            print(f"[YOLOv8s Uyarı] {exc}")

        # 4) Yedek Sınıflandırıcılar (YALNIZCA VLM aktif değilse yüklenir -> VRAM ve açılış hızı tasarrufu!)
        if vlm is None:
            from transformers import AutoImageProcessor, AutoModelForImageClassification, pipeline

            prompt_list = list(PROMPT_TO_CATEGORY.keys())
            baked_path = MODELS_DIR / "trash_yoloworld.pt"
            base_world_path = MODELS_DIR / "yolov8s-worldv2.pt"
            try:
                need_rebuild = True
                if baked_path.exists():
                    m = YOLO(str(baked_path))
                    existing_names = m.names
                    existing_list = (
                        list(existing_names.values())
                        if isinstance(existing_names, dict)
                        else list(existing_names)
                    )
                    if existing_list == prompt_list:
                        need_rebuild = False
                        world_model = m
                if need_rebuild and base_world_path.exists():
                    wm = YOLOWorld(str(base_world_path))
                    wm.set_classes(prompt_list)
                    wm.save(str(baked_path))
                    world_model = YOLO(str(baked_path))
                if world_model is not None:
                    world_model.to(self._device)
                    loaded.append("YOLO-World")
            except Exception as exc:
                print(f"[YOLO-World Uyarı] {exc}")

            try:
                proc = AutoImageProcessor.from_pretrained(
                    "yangy50/garbage-classification",
                    cache_dir=str(HF_CACHE_DIR),
                    local_files_only=True,
                )
                clf_model = AutoModelForImageClassification.from_pretrained(
                    "yangy50/garbage-classification",
                    cache_dir=str(HF_CACHE_DIR),
                    local_files_only=True,
                )
                device_idx = 0 if "cuda" in self._device else -1
                vit_pipe = pipeline(
                    "image-classification",
                    model=clf_model,
                    image_processor=proc,
                    device=device_idx,
                )
                loaded.append("ViT-Atık")
            except Exception as exc:
                print(f"[ViT Uyarı] {exc}")

            if CUSTOM_MODEL_SETTINGS.get("enabled", True):
                try:
                    from custom_classifier import CustomWasteClassifier

                    mdir = CUSTOM_MODEL_SETTINGS.get("model_dir")
                    if mdir is not None and (mdir / "model.pt").exists():
                        custom_clf = CustomWasteClassifier(mdir, device=self._device)
                        custom_clf.predict_bgr(np.zeros((64, 64, 3), dtype=np.uint8))
                        loaded.append("Özel-Atık-Modeli")
                except Exception as exc:
                    print(f"[Özel Model Uyarı] {exc}")
                    custom_clf = None

            if FILTER_SETTINGS.get("super_res_enabled", False):
                try:
                    from super_res import SuperResolver

                    sr = SuperResolver(MODELS_DIR / "sr" / "realesr-general-x4v3.pth")
                    if sr.ok:
                        sr.upscale(np.zeros((48, 48, 3), dtype=np.uint8))
                        loaded.append("Süper-Çözünürlük")
                    else:
                        sr = None
                except Exception as exc:
                    print(f"[Süper Çözünürlük Uyarı] {exc}")
                    sr = None

        # Isınma (ilk karede gecikme olmasın)
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        if coco_model is not None:
            coco_model.predict(dummy, imgsz=320, conf=0.5, verbose=False, device=self._device)
        if yoloe_model is not None:
            yoloe_model.predict(dummy, imgsz=320, conf=0.5, verbose=False, device=self._device)
        if world_model is not None:
            world_model.predict(dummy, imgsz=320, conf=0.5, verbose=False, device=self._device)

        with self._lock:
            self._vlm = vlm
            self._yoloe_model = yoloe_model
            self._world_model = world_model
            self._coco_model = coco_model
            self._vit_pipe = vit_pipe
            self._custom_clf = custom_clf
            self._sr = sr
            if loaded:
                suffix = " [GPU]" if has_cuda else " [CPU]"
                self._model_mode = "ready"
                self._model_name = " + ".join(loaded) + suffix
                self._model_error = None
            else:
                self._model_mode = "error"
                self._model_name = "Model Hatası"
                self._model_error = "Yapay zeka modelleri yüklenemedi."

    def set_roi(self, enabled: bool, roi: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        with self._lock:
            self._roi_enabled = bool(enabled)
            if roi is not None and isinstance(roi, dict):
                x1 = min(max(float(roi.get("x1", 0.0)), 0.0), 1.0)
                y1 = min(max(float(roi.get("y1", 0.0)), 0.0), 1.0)
                x2 = min(max(float(roi.get("x2", 1.0)), 0.0), 1.0)
                y2 = min(max(float(roi.get("y2", 1.0)), 0.0), 1.0)
                if x2 > x1 + 0.03 and y2 > y1 + 0.03:
                    self._roi = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
                    self._roi_drawn = True
            if not self._roi_enabled:
                self._roi_drawn = False
                self._detection_active = False
            self._drop_detector.reset_background()
            self._baseline_neural_boxes.clear()
            self._baseline_captured = False
            self._cached_neural_boxes.clear()
            self._cached_all_yoloe_objs.clear()
            self._cached_yoloe_humans.clear()
            self._locked_tracks.clear()
            self._present_objects.clear()
            self._active_detections = []
            return {
                "roi_enabled": self._roi_enabled,
                "roi_drawn": self._roi_drawn,
                "roi": dict(self._roi),
                "detection_active": self._detection_active,
            }

    def start_detection(self) -> Dict[str, Any]:
        """Zemin çizildikten sonra mevcut boş zemini referans alarak algılamayı başlatır."""
        with self._lock:
            if not self._roi_drawn or not self._roi_enabled:
                return {
                    "ok": False,
                    "message": "Önce görüntü üzerinde zemin bölgesini (ROI) çizin.",
                    "detection_active": False,
                }
            self._drop_detector.reset_background()
            self._baseline_neural_boxes.clear()
            self._baseline_captured = False
            self._cached_neural_boxes.clear()
            self._cached_all_yoloe_objs.clear()
            self._cached_yoloe_humans.clear()
            self._locked_tracks.clear()
            self._logged_track_ids.clear()
            self._votes.clear()
            self._logged_spots.clear()
            self._present_objects.clear()
            self._display_overlays.clear()
            self._unknown_overlays.clear()
            self._active_detections = []
            self._detection_active = True
            self._bg_crops_pending = True
            return {
                "ok": True,
                "message": "Algılama başlatıldı! Çizili zemin öğreniliyor...",
                "detection_active": True,
            }

    def stop_detection(self) -> Dict[str, Any]:
        with self._lock:
            self._detection_active = False
            self._drop_detector.reset_background()
            self._baseline_neural_boxes.clear()
            self._baseline_captured = False
            self._locked_tracks.clear()
            self._present_objects.clear()
            self._display_overlays.clear()
            self._unknown_overlays.clear()
            self._active_detections = []
            return {"ok": True, "detection_active": False}

    def reset_ground_background(self, keep_detection_state: bool = False) -> None:
        with self._lock:
            if not keep_detection_state:
                self._detection_active = False
            self._drop_detector.reset_background()
            self._baseline_neural_boxes.clear()
            self._baseline_captured = False
            self._cached_neural_boxes.clear()
            self._cached_all_yoloe_objs.clear()
            self._cached_yoloe_humans.clear()
            self._bg_crops_pending = True
            self._locked_tracks.clear()
            self._logged_track_ids.clear()
            self._votes.clear()
            self._logged_spots.clear()
            self._present_objects.clear()
            self._display_overlays.clear()
            self._unknown_overlays.clear()
            self._active_detections = []

    def relearn_environment(self) -> Dict[str, Any]:
        self.reset_ground_background(keep_detection_state=True)
        return {"ok": True, "message": "Ortam yeniden öğreniliyor... Zemin boş olmalı."}

    def reset_stats(self, clear_roi: bool = True) -> None:
        with self._lock:
            self._counts = {k: 0 for k in WASTE_CATEGORIES}
            self._history = []
            self._event_seq = 0
            self._logged_track_ids.clear()
            self._votes.clear()
            self._logged_spots.clear()
            self._present_objects.clear()
            self._locked_tracks.clear()
            self._display_overlays.clear()
            self._unknown_overlays.clear()
            self._active_detections = []
            self._baseline_neural_boxes.clear()
            self._baseline_captured = False
            self._drop_detector.reset_background()
            if clear_roi:
                self._roi_enabled = False
                self._roi_drawn = False
                self._detection_active = False

    # ------------------------------------------------------------------ YOLOE & İnsan Algılama
    @staticmethod
    def _box_iou(a: List[int], b: List[int]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / float(area_a + area_b - inter)

    @staticmethod
    def _box_overlap_min(a: List[int], b: List[int]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / float(min(area_a, area_b))

    def _dedup_boxes(self, boxes_with_scores: List[Tuple[List[int], float]]) -> List[List[int]]:
        """Sınıftan bağımsız NMS + kapsama elemesi: üst üste binen etiket/kapak/logo alt-kutularını temizler."""
        if not boxes_with_scores:
            return []
        # Önce alan x güvene göre büyük/güvenilir kapsayıcı kutuları öne al
        ranked = sorted(
            boxes_with_scores,
            key=lambda it: (it[0][2] - it[0][0]) * (it[0][3] - it[0][1]) * (0.5 + it[1]),
            reverse=True,
        )
        kept: List[List[int]] = []
        for box, _ in ranked:
            if any(self._box_iou(box, kb) > 0.35 or self._box_overlap_min(box, kb) > 0.55 for kb in kept):
                continue
            kept.append(box)
        return kept

    def _run_yoloe_roi(
        self, frame_bgr: np.ndarray, roi: Optional[Dict[str, float]] = None, conf_override: Optional[float] = None
    ) -> Tuple[List[List[int]], List[List[int]]]:
        """
        YOLOE-11s-seg-pf ile ROI içindeki:
          1) İnsan / el / kol / parmak kutularını (human_boxes)
          2) Yeni cisim önerilerini (object_boxes)
        ~10 ms'de (GPU) çıkarır.
        """
        if self._yoloe_model is None or frame_bgr is None:
            return [], []
        fh, fw = frame_bgr.shape[:2]
        ox, oy = 0, 0
        search = frame_bgr
        if roi is not None:
            rw, rh = roi["x2"] - roi["x1"], roi["y2"] - roi["y1"]
            sx1 = int(max(0.0, roi["x1"] - rw * 0.08) * fw)
            sy1 = int(max(0.0, roi["y1"] - rh * 0.08) * fh)
            sx2 = int(min(1.0, roi["x2"] + rw * 0.08) * fw)
            sy2 = int(min(1.0, roi["y2"] + rh * 0.08) * fh)
            if sx2 - sx1 > 32 and sy2 - sy1 > 32:
                search = frame_bgr[sy1:sy2, sx1:sx2]
                ox, oy = sx1, sy1

        conf_th = float(conf_override if conf_override is not None else YOLOE_SETTINGS.get("confidence", 0.24))
        imgsz = int(YOLOE_SETTINGS.get("imgsz", 640))
        human_boxes: List[List[int]] = []
        obj_scored: List[Tuple[List[int], float]] = []
        roi_area = float(max(1, search.shape[0] * search.shape[1]))

        try:
            res = self._yoloe_model.predict(
                search, conf=conf_th, imgsz=imgsz, verbose=False, device=self._device
            )
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                names = res[0].names or {}
                xyxys = res[0].boxes.xyxy.cpu().numpy()
                clss = res[0].boxes.cls.cpu().numpy().astype(int)
                confs = res[0].boxes.conf.cpu().numpy()
                for b, cid, sc in zip(xyxys, clss, confs):
                    lbl = str(names.get(int(cid), "")).lower()
                    box = [int(b[0] + ox), int(b[1] + oy), int(b[2] + ox), int(b[3] + oy)]
                    bw, bh = box[2] - box[0], box[3] - box[1]
                    if bw < 8 or bh < 8:
                        continue
                    if _match_word(lbl, _HUMAN_PART_WORDS):
                        human_boxes.append(box)
                        continue
                    if _match_word(lbl, _SURFACE_IGNORE_WORDS):
                        continue
                    if (bw * bh) / roi_area > 0.60:
                        continue
                    obj_scored.append((box, float(sc)))
        except Exception as exc:
            print(f"[YOLOE Çıkarım Uyarı] {exc}")
        return human_boxes, self._dedup_boxes(obj_scored)

    def _detect_persons(
        self, frame_bgr: np.ndarray, roi: Optional[Dict[str, float]] = None, allow_tiled: bool = True
    ) -> Tuple[List[List[int]], List[List[int]]]:
        """İnsanları (class 0) ve ROI kenarına taşabilen sandalye/mobilyaları (class 56,57,59,60)
        tek bir YOLOv8s geçişinde sıfır ek maliyetle bulur."""
        if self._coco_model is None or not FILTER_SETTINGS.get("person_detect_enabled", True):
            return [], []
        fh, fw = frame_bgr.shape[:2]
        ox, oy = 0, 0
        search = frame_bgr
        if roi is not None:
            mx = float(FILTER_SETTINGS.get("person_search_margin", 0.35))
            rw, rh = roi["x2"] - roi["x1"], roi["y2"] - roi["y1"]
            sx1 = int(max(0.0, roi["x1"] - rw * mx) * fw)
            sy1 = int(max(0.0, roi["y1"] - rh * mx) * fh)
            sx2 = int(min(1.0, roi["x2"] + rw * mx) * fw)
            sy2 = int(min(1.0, roi["y2"] + rh * mx) * fh)
            if sx2 - sx1 > 32 and sy2 - sy1 > 32:
                search = frame_bgr[sy1:sy2, sx1:sx2]
                ox, oy = sx1, sy1
        conf_th = float(FILTER_SETTINGS.get("person_confidence", 0.30))
        furn_conf = float(FILTER_SETTINGS.get("furniture_confidence", 0.25))
        furn_on = bool(FILTER_SETTINGS.get("furniture_mask_enabled", True))
        target_classes = [0, 56, 57, 59, 60] if furn_on else [0]
        imgsz = int(FILTER_SETTINGS.get("person_imgsz", 640))
        cand: List[Tuple[List[float], float]] = []
        furniture: List[List[int]] = []
        try:
            res = self._coco_model.predict(
                search, conf=min(conf_th, furn_conf), classes=target_classes, imgsz=imgsz, verbose=False, device=self._device
            )
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                for b, c, cid in zip(
                    res[0].boxes.xyxy.cpu().numpy(),
                    res[0].boxes.conf.cpu().numpy(),
                    res[0].boxes.cls.cpu().numpy().astype(int),
                ):
                    box_f = [b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy]
                    if cid == 0 and float(c) >= conf_th:
                        cand.append((box_f, float(c)))
                    elif cid in (56, 57, 59, 60) and float(c) >= furn_conf:
                        furniture.append([int(box_f[0]), int(box_f[1]), int(box_f[2]), int(box_f[3])])
        except Exception as exc:
            print(f"[İnsan Algılama Uyarı] {exc}")
            return [], []

        now = time.time()
        sh, sw = search.shape[:2]
        if (
            FILTER_SETTINGS.get("person_tiled_enabled", True)
            and allow_tiled
            and max(sw, sh) > imgsz * float(FILTER_SETTINGS.get("person_tile_trigger", 2.0))
        ):
            interval = float(FILTER_SETTINGS.get("person_tile_interval_sec", 1.0))
            if self._coco_tile_model is not None and not self._tiled_busy and now - self._last_tiled_run >= interval:
                self._tiled_busy = True
                self._last_tiled_run = now
                snap = search.copy()

                def _work() -> None:
                    try:
                        found = self._tiled_person_scan(snap, ox, oy, conf_th, imgsz)
                        self._tiled_person = found
                        self._tiled_person_ts = time.time()
                    finally:
                        self._last_tiled_run = time.time()
                        self._tiled_busy = False

                if FILTER_SETTINGS.get("person_tiled_async", True):
                    threading.Thread(target=_work, daemon=True).start()
                else:
                    _work()
            if time.time() - self._tiled_person_ts < interval + 1.5:
                cand.extend(self._tiled_person)
        boxes: List[List[int]] = []
        if cand:
            rects = [[int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1])] for b, _ in cand]
            keep = cv2.dnn.NMSBoxes(rects, [c for _, c in cand], conf_th, 0.5)
            for i in np.array(keep).reshape(-1):
                b = cand[int(i)][0]
                boxes.append([int(b[0]), int(b[1]), int(b[2]), int(b[3])])
        return boxes, furniture

    def _tiled_person_scan(
        self, search: np.ndarray, ox: int, oy: int, conf_th: float, imgsz: int
    ) -> List[Tuple[List[float], float]]:
        sh, sw = search.shape[:2]
        tile = int(imgsz * float(FILTER_SETTINGS.get("person_tile_scale", 1.5)))
        overlap = 0.2
        step = max(1, int(tile * (1.0 - overlap)))
        xs = list(range(0, max(1, sw - tile) + 1, step))
        ys = list(range(0, max(1, sh - tile) + 1, step))
        if xs[-1] + tile < sw:
            xs.append(sw - tile)
        if ys[-1] + tile < sh:
            ys.append(sh - tile)
        tiles, origins = [], []
        for ty in ys:
            for tx in xs:
                tx0, ty0 = max(0, tx), max(0, ty)
                tiles.append(search[ty0 : ty0 + tile, tx0 : tx0 + tile])
                origins.append((tx0, ty0))
        out: List[Tuple[List[float], float]] = []
        try:
            results = self._coco_tile_model.predict(
                tiles, conf=conf_th, classes=[0], imgsz=imgsz, verbose=False, device=self._device
            )
        except Exception as exc:
            print(f"[Parçalı Tarama Uyarı] {exc}")
            return out
        for r, (tx0, ty0) in zip(results or [], origins):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            th, tw = r.orig_shape[:2]
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                cut = (
                    (b[0] < 2 and tx0 > 0)
                    or (b[1] < 2 and ty0 > 0)
                    or (b[2] > tw - 2 and tx0 + tw < sw)
                    or (b[3] > th - 2 and ty0 + th < sh)
                )
                if cut:
                    continue
                out.append(([b[0] + tx0 + ox, b[1] + ty0 + oy, b[2] + tx0 + ox, b[3] + ty0 + oy], float(c)))
        return out

    # ------------------------------------------------------------------ Kırpma & Sınıflandırma
    @staticmethod
    def _upscale_gentle(img: np.ndarray, min_side: int) -> np.ndarray:
        """Küçük kırpmayı yapay CLAHE/halka bozulması OLMADAN temiz bikübik büyütür."""
        if img is None or img.size == 0:
            return img
        h, w = img.shape[:2]
        short = min(h, w)
        if short >= min_side:
            return img
        f = min(3.5, float(min_side) / float(max(1, short)))
        return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)

    def _super_res(self, img: np.ndarray) -> Optional[np.ndarray]:
        fs = FILTER_SETTINGS
        if self._sr is None or img is None or img.size == 0 or not fs.get("super_res_enabled", False):
            return None
        if min(img.shape[:2]) >= int(fs.get("super_res_max_side", 96)) or min(img.shape[:2]) < 8:
            return None
        return self._sr.upscale(img)

    @staticmethod
    def _crop_bounds(frame_shape: Tuple[int, ...], bbox: List[int], pad_frac: float = 0.22, min_span: int = 120) -> List[int]:
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = max(int(bw * pad_frac), max(0, (min_span - bw) // 2))
        pad_y = max(int(bh * pad_frac), max(0, (min_span - bh) // 2))
        return [max(0, x1 - pad_x), max(0, y1 - pad_y), min(w, x2 + pad_x), min(h, y2 + pad_y)]

    @staticmethod
    def _tight_crop(raw_frame: np.ndarray, bbox: List[int]) -> np.ndarray:
        h, w = raw_frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        t_pad_x = max(int(bw * 0.18), (96 - bw) // 2, 0)
        t_pad_y = max(int(bh * 0.18), (96 - bh) // 2, 0)
        return raw_frame[
            max(0, y1 - t_pad_y) : min(h, y2 + t_pad_y),
            max(0, x1 - t_pad_x) : min(w, x2 + t_pad_x),
        ]

    def _classify_with_vlm(
        self, raw_frame: np.ndarray, bbox: List[int]
    ) -> Tuple[Optional[str], float, Dict[str, Any]]:
        """
        Birincil VLM (Qwen3-VL-4B-Instruct) sınıflandırması.
        Doğal HAM kırpıntı + (varsa) ÖNCE boş zemin kırpıntısıyla kesin karar verir.
        YOLOE bu kutunun içinde daha sıkı bir cisim kutusu bulduysa kırpmayı ona odaklar.
        """
        focus_box = bbox
        b_area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        best_tight = None
        best_tight_area = 0
        for nb in self._cached_neural_boxes:
            nw, nh = nb[2] - nb[0], nb[3] - nb[1]
            n_area = max(1, nw * nh)
            if (
                min(nw, nh) >= 36
                and self._box_overlap_min(nb, bbox) >= 0.70
                and 0.12 * b_area <= n_area <= 0.92 * b_area
                and n_area > best_tight_area
            ):
                best_tight = nb
                best_tight_area = n_area
        if best_tight is not None:
            focus_box = best_tight

        cb = self._crop_bounds(raw_frame.shape, focus_box, pad_frac=0.16, min_span=128)
        raw_crop = raw_frame[cb[1]:cb[3], cb[0]:cb[2]]
        self._last_raw_crop = raw_crop.copy() if raw_crop.size > 0 else None

        bg_crop = None
        if VLM_SETTINGS.get("use_before_after", False):
            bg_crop = self._drop_detector.get_bg_patch_orig(cb)

        res = self._vlm.classify(raw_crop, bg_bgr=bg_crop)
        cat = res.get("category")
        conf = float(res.get("confidence", 0.0))
        min_conf = float(VLM_SETTINGS.get("min_confidence", 0.55))

        # Sınırda / düşük güvenli kaldıysa ÖNCE/SONRA zemin karşılaştırması veya geniş bağlamla doğrula
        if (cat is None or (cat in WASTE_CATEGORIES and conf < 0.72)) and raw_crop.size > 0:
            bg_verify = self._drop_detector.get_bg_patch_orig(cb) if VLM_SETTINGS.get("verify_with_before_after", True) else None
            if bg_verify is not None and bg_crop is None:
                res2 = self._vlm.classify(raw_crop, bg_bgr=bg_verify)
            else:
                wb = self._crop_bounds(raw_frame.shape, bbox, pad_frac=0.35, min_span=192)
                wide_crop = raw_frame[wb[1]:wb[3], wb[0]:wb[2]]
                res2 = self._vlm.classify(wide_crop, bg_bgr=None)
            if res2.get("ok") and float(res2.get("confidence", 0.0)) >= conf:
                res = res2
                cat = res.get("category")
                conf = float(res.get("confidence", 0.0))

        self._last_evidence = {"vlm": res}
        obj_name = res.get("object_name", "")
        mat = res.get("material", "")
        ms = res.get("ms", 0.0)
        print(f"[VLM] {ms:.0f}ms | nesne='{obj_name}' malzeme='{mat}' -> {cat} (%{int(round(conf * 100))})", flush=True)

        if cat in WASTE_CATEGORIES and conf >= min_conf:
            return cat, min(0.99, conf), res
        return None, conf, res

    def _quick_evidence(self, raw_frame: np.ndarray, bbox: List[int]) -> Dict[str, Any]:
        x1, y1, x2, y2 = bbox
        ev: Dict[str, Any] = {"skin": skin_ratio(raw_frame[y1:y2, x1:x2]), "custom": None}
        if self._custom_clf is None:
            return ev
        tight = self._tight_crop(raw_frame, bbox)
        if tight.size == 0:
            return ev
        try:
            ev["custom"] = self._custom_clf.predict_bgr(tight)
        except Exception as exc:
            print(f"[Özel Model Hata] {exc}")
        return ev

    @staticmethod
    def _merge_votes(evs: List[Dict[str, Any]]) -> Dict[str, Any]:
        merged = dict(evs[0])
        customs = [e["custom"] for e in evs if e.get("custom")]
        if len(customs) > 1:
            keys = set().union(*[c.keys() for c in customs])
            merged["custom"] = {k: float(np.mean([c.get(k, 0.0) for c in customs])) for k in keys}
        skins = [e["skin"] for e in evs if "skin" in e]
        if skins:
            merged["skin"] = float(np.median(skins))
        merged["votes"] = len(evs)
        return merged

    def _decide_votes(self, evs: List[Dict[str, Any]]) -> Tuple[Optional[str], float]:
        merged = self._merge_votes(evs)
        self._last_evidence = merged
        cat_id, conf_val = self._decide(merged)
        if cat_id is not None and len(evs) > 1 and FILTER_SETTINGS.get("vote_require_agreement", True):
            base = evs[0]
            for e in evs:
                one = dict(base, custom=e.get("custom"), skin=e.get("skin", base.get("skin", 0.0)))
                if self._decide(one)[0] != cat_id:
                    return None, conf_val
        return cat_id, conf_val

    def _classify_crop(
        self, raw_frame: np.ndarray, bbox: List[int]
    ) -> Tuple[Optional[str], float]:
        """
        Yeni atılan cismin kırpılmış HAM görüntüsünü dört kategoriye sınıflandırır.
        VLM hazırsa birincil karar vericidir; yoksa klasik topluluk yedek olarak çalışır.
        """
        if self._vlm is not None and self._vlm.ok:
            cat, conf, _ = self._classify_with_vlm(raw_frame, bbox)
            return cat, conf

        h, w = raw_frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)

        pad_x = max(int(bw * 0.55), max(0, (220 - bw) // 2))
        pad_y = max(int(bh * 0.55), max(0, (220 - bh) // 2))
        rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = raw_frame[ry1:ry2, rx1:rx2]
        tight_crop = self._tight_crop(raw_frame, bbox)

        self._last_raw_crop = tight_crop.copy() if tight_crop.size > 0 else None
        ev = self._gather_evidence(raw_frame, bbox, crop, (rx1, ry1), tight_crop)
        self._last_evidence = ev
        return self._decide(ev)

    def _gather_evidence(self, raw_frame, bbox, crop, crop_origin, tight_crop) -> Dict[str, Any]:
        """Yedek CPU topluluk kanıt toplayıcısı (doğal ham kırpıntı kullanır, çift-CLAHE yok)."""
        fs = FILTER_SETTINGS
        x1, y1, x2, y2 = bbox
        rx1, ry1 = crop_origin
        ev: Dict[str, Any] = {
            "hard_reject": None, "det": {}, "custom": None, "vit": None, "vit_trash": 0.0,
            "person_conf": 0.0, "non_waste": ("", 0.0),
        }
        ev["skin"] = skin_ratio(raw_frame[y1:y2, x1:x2])

        detector_votes: Dict[str, float] = ev["det"]
        raw_tight = tight_crop
        tight_up = self._upscale_gentle(tight_crop, 224)
        cls_imgsz = int(fs.get("classify_imgsz", 640))

        if crop.size > 0 and crop.shape[0] >= 16 and crop.shape[1] >= 16:
            zoom_crop = self._upscale_gentle(crop, int(fs.get("crop_min_side_px", 384)))
            zf = zoom_crop.shape[1] / float(max(1, crop.shape[1]))
            obj_cx = ((x1 + x2) * 0.5 - rx1) * zf
            obj_cy = ((y1 + y2) * 0.5 - ry1) * zf

            if self._coco_model is not None:
                c_res = self._coco_model.predict(
                    zoom_crop, conf=0.22, iou=0.45, imgsz=cls_imgsz, verbose=False, device=self._device
                )
                if c_res and c_res[0].boxes is not None and len(c_res[0].boxes) > 0:
                    names = c_res[0].names or {}
                    for conf, cls_id, xyxy in zip(
                        c_res[0].boxes.conf.cpu().numpy(),
                        c_res[0].boxes.cls.cpu().numpy().astype(int),
                        c_res[0].boxes.xyxy.cpu().numpy(),
                    ):
                        raw = str(names.get(cls_id, "")).lower()
                        inside = xyxy[0] <= obj_cx <= xyxy[2] and xyxy[1] <= obj_cy <= xyxy[3]
                        if raw == "person" and inside:
                            ev["person_conf"] = max(ev["person_conf"], float(conf))
                        if raw in NON_WASTE_COCO_CLASSES and inside and float(conf) > ev["non_waste"][1]:
                            ev["non_waste"] = (raw, float(conf))
                        if raw in COCO_TO_CATEGORY:
                            cat_id = COCO_TO_CATEGORY[raw][0]
                            sc = min(0.99, float(conf) * 1.12)
                            detector_votes[cat_id] = max(detector_votes.get(cat_id, 0.0), sc)

            if self._world_model is not None:
                w_res = self._world_model.predict(
                    zoom_crop, conf=0.20, iou=0.45, imgsz=cls_imgsz, verbose=False, device=self._device
                )
                if w_res and w_res[0].boxes is not None and len(w_res[0].boxes) > 0:
                    names = w_res[0].names or {}
                    for conf, cls_id in zip(
                        w_res[0].boxes.conf.cpu().numpy(),
                        w_res[0].boxes.cls.cpu().numpy().astype(int),
                    ):
                        raw = (
                            str(names[cls_id]).lower()
                            if isinstance(names, (list, tuple)) and cls_id < len(names)
                            else str(names.get(cls_id, "")).lower()
                        )
                        if raw in PROMPT_TO_CATEGORY:
                            cat_id = PROMPT_TO_CATEGORY[raw][0]
                            detector_votes[cat_id] = max(detector_votes.get(cat_id, 0.0), float(conf))

        if self._custom_clf is not None and raw_tight.size > 0:
            try:
                ev["custom"] = self._custom_clf.predict_bgr(raw_tight)
            except Exception as exc:
                print(f"[Özel Model Hata] {exc}")

        if self._vit_pipe is not None and tight_up.size > 0 and min(tight_up.shape[:2]) >= 14:
            try:
                n_views = int(fs.get("vit_views", 3))
                views = [tight_up]
                if n_views >= 2:
                    views.append(cv2.flip(tight_up, 1))
                if n_views >= 3 and crop.size > 0 and min(crop.shape[:2]) >= 14:
                    views.append(self._upscale_gentle(crop, 224))
                pil_views = [Image.fromarray(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)) for v in views]
                all_preds = self._vit_pipe(pil_views, top_k=6)
                acc: Dict[str, float] = {}
                for preds in all_preds or []:
                    for p in preds or []:
                        lbl = str(p["label"]).lower().replace("_", " ").strip()
                        acc[lbl] = acc.get(lbl, 0.0) + float(p["score"]) / len(pil_views)
                vit_scores: Dict[str, float] = {c: 0.0 for c in WASTE_CATEGORIES}
                for lbl, sc in acc.items():
                    if lbl == "trash":
                        ev["vit_trash"] = sc
                        continue
                    cat_id = VIT_TO_CATEGORY.get(lbl)
                    if cat_id is not None:
                        vit_scores[cat_id] = max(vit_scores[cat_id], sc)
                ev["vit"] = vit_scores
            except Exception as exc:
                print(f"[ViT Hata] {exc}")
        return ev

    @staticmethod
    def _decide(ev: Dict[str, Any], params: Optional[Dict[str, float]] = None) -> Tuple[Optional[str], float]:
        from config import DECISION_SETTINGS

        p = dict(DECISION_SETTINGS)
        if params:
            p.update(params)
        if ev.get("hard_reject"):
            return None, 0.0
        cats = list(WASTE_CATEGORIES.keys())
        custom, vit = ev.get("custom"), ev.get("vit")
        if ev.get("person_conf", 0.0) >= p["person_reject_conf"]:
            return None, 0.0
        if ev.get("non_waste", ("", 0.0))[1] >= p["non_waste_reject_conf"]:
            return None, 0.0
        skin_lim = p["skin_reject_with_custom"] if custom else p["skin_reject"]
        if ev.get("skin", 0.0) >= skin_lim:
            return None, 0.0
        score = {c: 0.0 for c in cats}
        wsum = 0.0
        if custom:
            if custom.get("atik_degil", 0.0) >= p["custom_non_waste_reject"]:
                return None, custom.get("atik_degil", 0.0)
            if custom.get("diger_atik", 0.0) >= p["custom_other_reject"]:
                return None, custom.get("diger_atik", 0.0)
            tot = sum(custom.get(c, 0.0) for c in cats) + 1e-6
            for c in cats:
                score[c] += p["custom_weight"] * custom.get(c, 0.0) / tot
            wsum += p["custom_weight"]
        if vit:
            if ev.get("vit_trash", 0.0) >= p["vit_trash_reject"]:
                return None, ev.get("vit_trash", 0.0)
            tot = sum(vit.values()) + 1e-6
            for c in cats:
                score[c] += p["vit_weight"] * vit.get(c, 0.0) / tot
            wsum += p["vit_weight"]
        if wsum <= 0:
            return None, 0.0
        for c in cats:
            score[c] /= wsum
        for c, conf in (ev.get("det") or {}).items():
            if c in score:
                score[c] = min(0.99, score[c] + p["detector_bonus"] * conf)
        ranked = sorted(score.items(), key=lambda kv: kv[1], reverse=True)
        best_cat, best = ranked[0]
        margin = best - ranked[1][1]
        need = p["min_score"] + (p["paper_extra"] if best_cat == "kagit" else 0.0)
        if best < need or margin < p["min_margin"]:
            return None, best
        return best_cat, min(0.99, best)

    # ------------------------------------------------------------------ Kalıcı Tekil Cisim Koruması
    @staticmethod
    def _pad_orig_box(bbox: List[int], fw: int, fh: int, frac: float = 0.18, min_px: int = 16) -> List[int]:
        bw = max(1, bbox[2] - bbox[0])
        bh = max(1, bbox[3] - bbox[1])
        pad = max(min_px, int(frac * max(bw, bh)))
        return [
            max(0, int(bbox[0]) - pad),
            max(0, int(bbox[1]) - pad),
            min(fw, int(bbox[2]) + pad),
            min(fh, int(bbox[3]) + pad),
        ]

    @staticmethod
    def _compute_patch_hist(frame_bgr: np.ndarray, bbox: List[int]) -> Optional[np.ndarray]:
        fh, fw = frame_bgr.shape[:2]
        x1, y1 = max(0, min(fw - 1, int(bbox[0]))), max(0, min(fh - 1, int(bbox[1])))
        x2, y2 = max(x1 + 1, min(fw, int(bbox[2]))), max(y1 + 1, min(fh, int(bbox[3])))
        patch = frame_bgr[y1:y2, x1:x2]
        if patch.size == 0 or min(patch.shape[:2]) < 10:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h_hs = cv2.calcHist([hsv], [0, 1], None, [16, 12], [0, 180, 0, 256]).flatten()
        h_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
        vec = np.concatenate([h_hs, h_v * 0.5]).astype(np.float32)
        s = float(vec.sum())
        return (vec / s) if s > 1e-6 else None

    @staticmethod
    def _hist_similarity(h1: Optional[np.ndarray], h2: Optional[np.ndarray]) -> float:
        if h1 is None or h2 is None or h1.shape != h2.shape:
            return 0.0
        # Histogram kesişimi (0..1): aynı cisim biraz dönse veya kaydırılsa bile yüksek (>0.65) kalır
        return float(np.minimum(h1, h2).sum())

    def _prune_present_objects(self, now: float) -> None:
        """Zeminden gerçekten kaldırılan cisimleri kayıttan düşürür; hâlen yerde duranlar kalır."""
        if not self._present_objects:
            return
        kept: List[Dict[str, Any]] = []
        removed_boxes: List[List[int]] = []
        for obj in self._present_objects:
            if self._drop_detector.is_region_empty_floor(obj["bbox"]):
                if obj["empty_since"] is None:
                    obj["empty_since"] = now
                # 3.5 sn boyunca tamamen boşsa cisim gerçekten alınmıştır (kayma/itilme değil)
                if now - obj["empty_since"] >= 3.5:
                    removed_boxes.append(obj["bbox"])
                    continue
            else:
                obj["empty_since"] = None
            kept.append(obj)
        self._present_objects = kept
        if removed_boxes and self._baseline_neural_boxes:
            self._baseline_neural_boxes = [
                bb for bb in self._baseline_neural_boxes
                if not any(self._box_iou(bb, rb) > 0.35 for rb in removed_boxes)
            ]

    def _snap_to_full_yoloe_box(
        self, bbox: List[int], frame_shape: Tuple[int, ...], roi_enabled: bool, roi: Dict[str, float]
    ) -> List[int]:
        """Küçük bir kenar/parça kutusu yeni bir YOLOE bütün nesne kutusunun içindeyse
        kırpmayı ve emmeyi bütün cisme genişletir ki cismin geri kalanı ikinci kez tetiklenmesin."""
        if not self._cached_neural_boxes:
            return bbox
        fh, fw = frame_shape[:2]
        roi_w = int((roi["x2"] - roi["x1"]) * fw) if roi_enabled else fw
        roi_h = int((roi["y2"] - roi["y1"]) * fh) if roi_enabled else fh
        roi_area = float(max(1, roi_w * roi_h))
        b_area = float(max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])))
        best = None
        best_area = 0.0
        for nb in self._cached_neural_boxes:
            nw, nh = nb[2] - nb[0], nb[3] - nb[1]
            n_area = float(max(1, nw * nh))
            if n_area > roi_area * 0.35 or n_area < b_area * 1.15:
                continue
            if self._box_overlap_min(bbox, nb) < 0.65:
                continue
            # Zaten sayılmış başka bir cismin kutusunu yutma
            if any(self._box_iou(nb, po["bbox"]) > 0.30 for po in self._present_objects):
                continue
            if n_area > best_area:
                best = nb
                best_area = n_area
        if best is not None:
            return [
                min(bbox[0], best[0]), min(bbox[1], best[1]),
                max(bbox[2], best[2]), max(bbox[3], best[3]),
            ]
        return bbox

    def _match_present_object(
        self,
        bbox: List[int],
        full_bbox: List[int],
        frame_bgr: np.ndarray,
        cat_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Yeni adayın zeminde hâlen duran veya az önce birkaç cm kaymış/itilmiş aynı cisim
        olup olmadığını kontrol eder."""
        if not self._present_objects:
            return None
        fh, fw = frame_bgr.shape[:2]
        frame_diag = math.hypot(fw, fh)
        bx1, by1, bx2, by2 = bbox
        bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
        b_area = float(max(1, (bx2 - bx1) * (by2 - by1)))

        cand_hist = self._compute_patch_hist(frame_bgr, full_bbox) if cat_id is not None else None

        for obj in self._present_objects:
            ob = obj["bbox"]
            ob_pad = self._pad_orig_box(ob, fw, fh, frac=0.20, min_px=16)
            ob_pad_area = float(max(1, (ob_pad[2] - ob_pad[0]) * (ob_pad[3] - ob_pad[1])))

            # 1) Doğrudan örtüşme veya aynı cismin kenar/gölge şeridi
            if (
                self._box_iou(bbox, ob) >= 0.18
                or self._box_iou(full_bbox, ob) >= 0.18
                or (self._box_overlap_min(bbox, ob_pad) >= 0.50 and b_area <= ob_pad_area * 1.45)
                or (
                    ob_pad[0] <= bcx <= ob_pad[2]
                    and ob_pad[1] <= bcy <= ob_pad[3]
                    and b_area <= ob_pad_area * 1.05
                )
            ):
                return obj

            # 2) Az önce yeri boşalmış (hafifçe itilmiş / yuvarlanmış) aynı cismin ikizi mi?
            if cat_id is not None and obj["empty_since"] is not None and obj["category_id"] == cat_id:
                ocx, ocy = (ob[0] + ob[2]) * 0.5, (ob[1] + ob[3]) * 0.5
                obj_diag = math.hypot(ob[2] - ob[0], ob[3] - ob[1])
                dist = math.hypot(bcx - ocx, bcy - ocy)
                if dist <= max(0.14 * frame_diag, 1.8 * obj_diag):
                    sim = self._hist_similarity(cand_hist, obj.get("hist"))
                    if sim >= 0.65:
                        return obj
        return None

    # ------------------------------------------------------------------ Ana Algılama Döngüsü
    def detect(self, frame_bgr: np.ndarray, has_osd: bool = True) -> List[Dict[str, Any]]:
        """
        Çizili zemin içinde yeni atılan cisimleri eksiksiz yakalar, 4 kategoriden birine
        kesin doğrulukla atar, 1 kez kaydedip sayar ve piksellerini güncel zemine emer.
        """
        with self._lock:
            ready = (
                (self._vlm is not None and self._vlm.ok)
                or self._world_model is not None
                or self._coco_model is not None
            )
            detection_active = self._detection_active
            roi_enabled = self._roi_enabled
            roi = dict(self._roi)

        if not ready or not detection_active or frame_bgr is None:
            with self._lock:
                self._active_detections = []
                self._display_overlays = []
            return []

        t0 = time.perf_counter()
        now_p = time.time()
        busy = self._drop_detector.wants_person_check()
        bg_ready = bool(self._drop_detector.get_status().get("bg_ready"))
        is_gpu = "cuda" in self._device

        # 1) İnsan (gövde) + mobilya (sandalye) algılama — GPU'da tek geçiş (~6 ms)
        person_interval = 0.12 if is_gpu else 0.50
        if busy or now_p - self._last_person_run >= person_interval:
            person_boxes, furniture_boxes = self._detect_persons(frame_bgr, roi if roi_enabled else None, allow_tiled=busy)
            self._last_person_run = now_p
            self._last_person_boxes_ts = now_p
        else:
            if now_p - self._last_person_boxes_ts < 0.7:
                person_boxes = self._person_boxes
                furniture_boxes = self._furniture_boxes
            else:
                person_boxes, furniture_boxes = [], []

        # 2) YOLOE-11s-seg-pf (GPU): el/kol/parmak maskesi + şeffaf/düşük kontrastlı yeni cisim kurtarma
        neural_boxes: List[List[int]] = []
        all_yoloe_objs: List[List[int]] = []
        if not bg_ready:
            self._baseline_captured = False
            self._baseline_neural_boxes.clear()
            self._cached_all_yoloe_objs.clear()
        elif self._yoloe_model is not None:
            yoloe_interval = float(YOLOE_SETTINGS.get("interval_sec", 0.12))
            if not self._baseline_captured:
                # Taban yakalamayı düşük güvenle (0.14) yap ki sabit halı desenleri/çiçekler baştan elensin
                _, base_objs = self._run_yoloe_roi(frame_bgr, roi if roi_enabled else None, conf_override=0.14)
                self._baseline_neural_boxes = base_objs
                self._cached_all_yoloe_objs = list(base_objs)
                self._baseline_captured = True
                self._last_yoloe_run = now_p
            elif now_p - self._last_yoloe_run >= yoloe_interval:
                y_humans, y_objs = self._run_yoloe_roi(frame_bgr, roi if roi_enabled else None)
                self._cached_yoloe_humans = y_humans
                self._cached_all_yoloe_objs = list(y_objs)
                self._cached_neural_boxes = [
                    ob for ob in y_objs
                    if not any(
                        self._box_iou(ob, bb) > 0.25 or self._box_overlap_min(ob, bb) > 0.55
                        for bb in self._baseline_neural_boxes
                    )
                ]
                self._last_yoloe_run = now_p
            neural_boxes = list(self._cached_neural_boxes)
            all_yoloe_objs = list(self._cached_all_yoloe_objs)
            if self._cached_yoloe_humans:
                person_boxes = list(person_boxes) + list(self._cached_yoloe_humans)

        with self._lock:
            self._person_boxes = person_boxes
            self._furniture_boxes = furniture_boxes

        confirmed_drops = self._drop_detector.update(
            frame_bgr,
            roi_enabled=roi_enabled,
            roi=roi,
            person_boxes=person_boxes,
            neural_boxes=neural_boxes,
            furniture_boxes=furniture_boxes,
            has_osd=has_osd,
            all_neural_boxes=all_yoloe_objs if self._yoloe_model is not None else None,
        )

        if self._bg_crops_pending and not confirmed_drops and not person_boxes:
            if self._drop_detector.get_status().get("bg_ready"):
                self._bg_crops_pending = False
                self._save_background_crops(frame_bgr, roi if roi_enabled else None)

        now = time.time()
        if bg_ready:
            self._prune_present_objects(now)
        new_events_to_log: List[Dict[str, Any]] = []
        vlm_active = self._vlm is not None and self._vlm.ok
        fh, fw = frame_bgr.shape[:2]

        # Büyük kutular önce işlensin ki aynı cismin küçük köşe/kenar parçaları çift sayılmasın
        confirmed_drops.sort(
            key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]),
            reverse=True,
        )

        # KRİTİK: Sınıflandırma her zaman DOĞAL HAM kare üzerinde yapılır (çift-CLAHE bozulması yok!)
        handled_boxes_this_frame: List[List[int]] = []
        for drop in confirmed_drops:
            tid = drop["track_id"]
            if tid in self._logged_track_ids:
                continue

            bbox = drop["bbox"]
            full_bbox = self._snap_to_full_yoloe_box(bbox, frame_bgr.shape, roi_enabled, roi)

            # Aynı karede işlenen bir cisimle örtüşen / kenarına yapışık parça mı?
            if any(
                self._box_iou(bbox, hb) > 0.18
                or self._box_iou(full_bbox, hb) > 0.18
                or self._box_overlap_min(bbox, self._pad_orig_box(hb, fw, fh, frac=0.16, min_px=12)) > 0.45
                for hb in handled_boxes_this_frame
            ):
                self._drop_detector.absorb_box(bbox)
                self._logged_track_ids.add(tid)
                continue

            # VLM öncesi hızlı tekil cisim kapısı: hâlen yerde duran / zaten emilmiş cisimse ASLA tekrar sayma!
            if self._drop_detector.is_absorbed_region(bbox) or (
                self._match_present_object(bbox, full_bbox, frame_bgr, cat_id=None) is not None
            ):
                self._drop_detector.absorb_box(bbox)
                self._logged_track_ids.add(tid)
                continue

            cx = (full_bbox[0] + full_bbox[2]) * 0.5 / max(1, fw)
            cy = (full_bbox[1] + full_bbox[3]) * 0.5 / max(1, fh)

            if vlm_active:
                self._last_raw_crop = None
                cat_id, conf_val, vlm_res = self._classify_with_vlm(frame_bgr, full_bbox)
                self._save_site_crop(self._last_raw_crop, cat_id, conf_val)
                if cat_id is None:
                    vlm_cat = vlm_res.get("category")
                    obj_l = str(vlm_res.get("object_name", "")).lower()
                    is_empty_bg = vlm_cat == "atik_degil" and any(
                        w in obj_l for w in (
                            "boş", "zemin", "halı", "gölge", "shadow", "empty", "carpet",
                            "floor", "parlama", "surface", "ground", "blank", "rug", "pattern", "texture", "nothing",
                        )
                    )
                    self._drop_detector.absorb_box(full_bbox)
                    self._logged_track_ids.add(tid)
                    # Boş halı / gölge için ekranda gereksiz gri "BELİRSİZ" kutusu gösterme
                    if FILTER_SETTINGS.get("show_unknown", True) and not is_empty_bg:
                        with self._lock:
                            self._unknown_overlays.append(
                                {"bbox": full_bbox, "confidence_pct": int(round(conf_val * 100)), "expires_at": now + 3.0}
                            )
                    continue
            else:
                # Yedek CPU topluluk yolu (çoklu kare oylaması)
                vote_n = max(1, int(FILTER_SETTINGS.get("vote_frames", 3)))
                pend = self._votes.get(tid)
                if pend is None:
                    self._last_raw_crop = None
                    first = self._classify_crop(frame_bgr, full_bbox)
                    pend = {"evs": [self._last_evidence], "crop": self._last_raw_crop, "ts": now}
                    self._votes[tid] = pend
                    max_age = float(FILTER_SETTINGS.get("vote_past_max_age_sec", 0.9))
                    for ts_prev, fr_prev in reversed(self._prev_frames):
                        if len(pend["evs"]) >= vote_n:
                            break
                        if now - ts_prev > max_age or fr_prev.shape != frame_bgr.shape:
                            continue
                        try:
                            pend["evs"].append(self._quick_evidence(fr_prev, full_bbox))
                        except Exception as exc:
                            print(f"[Oy Uyarı] {exc}")
                    if first[0] is not None and first[1] >= float(FILTER_SETTINGS.get("vote_early_accept", 0.92)):
                        vote_n = 1
                elif now - pend["ts"] >= float(FILTER_SETTINGS.get("vote_interval_sec", 0.15)):
                    pend["evs"].append(self._quick_evidence(frame_bgr, full_bbox))
                    pend["ts"] = now
                pend["seen"] = now
                if len(pend["evs"]) < vote_n:
                    continue
                self._votes.pop(tid, None)
                cat_id, conf_val = self._decide_votes(pend["evs"])
                self._save_site_crop(pend["crop"], cat_id, conf_val)
                if cat_id is None:
                    self._drop_detector.absorb_box(full_bbox)
                    self._logged_track_ids.add(tid)
                    if FILTER_SETTINGS.get("show_unknown", True):
                        with self._lock:
                            self._unknown_overlays.append(
                                {"bbox": full_bbox, "confidence_pct": int(round(conf_val * 100)), "expires_at": now + 3.0}
                            )
                    continue

            # VLM sonrası kayma/itilme kontrolü: yerinden birkaç cm kayan AYNI cisimse tekrar sayma!
            moved_twin = self._match_present_object(bbox, full_bbox, frame_bgr, cat_id=cat_id)
            if moved_twin is not None:
                moved_twin["bbox"] = full_bbox
                moved_twin["cx"] = cx
                moved_twin["cy"] = cy
                moved_twin["empty_since"] = None
                new_h = self._compute_patch_hist(frame_bgr, full_bbox)
                if new_h is not None:
                    moved_twin["hist"] = new_h
                self._drop_detector.absorb_box(full_bbox)
                self._baseline_neural_boxes.append(full_bbox)
                self._logged_track_ids.add(tid)
                handled_boxes_this_frame.append(full_bbox)
                continue

            cat_info = WASTE_CATEGORIES[cat_id]
            det = {
                "track_id": tid,
                "category_id": cat_id,
                "category_name": cat_info["name"],
                "bin_name": cat_info["bin_name"],
                "color_hex": cat_info["color_hex"],
                "confidence": round(float(conf_val), 3),
                "confidence_pct": int(round(float(conf_val) * 100)),
                "bbox": full_bbox,
                "cx": cx,
                "cy": cy,
                "expires_at": now + 4.5,
            }
            new_events_to_log.append(det)
            handled_boxes_this_frame.append(full_bbox)
            self._present_objects.append({
                "bbox": full_bbox,
                "cx": cx,
                "cy": cy,
                "category_id": cat_id,
                "hist": self._compute_patch_hist(frame_bgr, full_bbox),
                "ts": now,
                "empty_since": None,
            })
            if len(self._present_objects) > 80:
                self._present_objects = self._present_objects[-80:]
            # Sayılan cismi YOLOE tabanına da ekle ki ileriki karelerde yeniden önermesin
            self._baseline_neural_boxes.append(full_bbox)
            if len(self._baseline_neural_boxes) > 120:
                self._baseline_neural_boxes = self._baseline_neural_boxes[-120:]
            self._logged_track_ids.add(tid)
            self._drop_detector.absorb_box(full_bbox)

        self._prev_frames.append((now, frame_bgr))
        del self._prev_frames[:-2]

        for k in [k for k, v in self._votes.items() if now - v.get("seen", now) > 3.0]:
            self._votes.pop(k, None)

        inference_ms = (time.perf_counter() - t0) * 1000.0

        with self._lock:
            self._display_overlays = [ov for ov in self._display_overlays if ov["expires_at"] > now]
            self._display_overlays.extend(new_events_to_log)
            self._active_detections = list(self._display_overlays)
            self._unknown_overlays = [ov for ov in self._unknown_overlays if ov["expires_at"] > now]
            self._last_inference_ms = round(inference_ms, 1)

        if new_events_to_log:
            # Temiz doğal ham kareden küçük resim kaydet
            self._record_unique_events(frame_bgr, new_events_to_log)

        return list(self._active_detections)

    def _save_site_crop(self, crop: Optional[np.ndarray], cat_id: Optional[str], conf: float) -> None:
        if not CUSTOM_MODEL_SETTINGS.get("save_crops", True) or crop is None or crop.size == 0:
            return
        try:
            day = datetime.now().strftime("%Y-%m-%d")
            d0, n = self._saved_crops_today
            if d0 != day:
                n = 0
            if n >= int(CUSTOM_MODEL_SETTINGS.get("save_crops_max_per_day", 3000)):
                return
            self._saved_crops_today = (day, n + 1)
            folder = SITE_CROPS_DIR / day / (cat_id or "belirsiz")
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{datetime.now().strftime('%H%M%S')}_{int(round(conf * 100)):02d}_{uuid.uuid4().hex[:5]}.jpg"
            cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(folder / name))
        except Exception as exc:
            print(f"[Kırpıntı kayıt uyarı] {exc}")

    def _save_background_crops(self, frame_bgr: np.ndarray, roi: Optional[Dict[str, float]]) -> None:
        n_want = int(CUSTOM_MODEL_SETTINGS.get("auto_background_crops", 30))
        if n_want <= 0 or frame_bgr is None:
            return
        try:
            fh, fw = frame_bgr.shape[:2]
            if roi:
                x1, y1 = int(roi["x1"] * fw), int(roi["y1"] * fh)
                x2, y2 = int(roi["x2"] * fw), int(roi["y2"] * fh)
            else:
                x1, y1, x2, y2 = 0, 0, fw, fh
            rw, rh = x2 - x1, y2 - y1
            if rw < 40 or rh < 40:
                return
            folder = SITE_DATA_DIR / "atik_degil_otomatik"
            folder.mkdir(parents=True, exist_ok=True)
            existing = len(list(folder.glob("*.jpg")))
            if existing > 1500:
                return
            rng = np.random.default_rng()
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            for i in range(n_want):
                side = int(rng.integers(max(24, min(rw, rh) // 20), max(25, min(rw, rh) // 4) + 1))
                cx = int(rng.integers(x1, max(x1 + 1, x2 - side)))
                cy = int(rng.integers(y1, max(y1 + 1, y2 - side)))
                crop = frame_bgr[cy : cy + side, cx : cx + side]
                if crop.size == 0:
                    continue
                cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
                    str(folder / f"zemin_{stamp}_{i:02d}.jpg")
                )
        except Exception as exc:
            print(f"[Zemin örneği uyarı] {exc}")

    def _save_stamped_photo(
        self, frame_bgr: np.ndarray, det: Dict[str, Any], event_seq: int, dt_now: datetime
    ) -> Tuple[str, str]:
        """
        Algılanan her cisim için tarih, saat, gün, kategori, güven oranı, yakın çekim eki
        ve kutu işaretlemesi içeren yüksek çözünürlüklü arşiv fotoğrafı kaydeder.
        Kayıt yeri: data/fotograflar/YYYY-AA-GG/YYYY-AA-GG_SS-DD-sn_#No_kategori_guven.jpg
        """
        try:
            fh0, fw0 = frame_bgr.shape[:2]
            max_w = 1600
            ds = 1.0
            if fw0 > max_w:
                ds = max_w / float(fw0)
                base_bgr = cv2.resize(frame_bgr, (max_w, int(round(fh0 * ds))), interpolation=cv2.INTER_AREA)
            else:
                base_bgr = frame_bgr.copy()

            h, w = base_bgr.shape[:2]
            x1, y1, x2, y2 = [int(round(v * ds)) for v in det["bbox"][:4]]
            x1, y1 = max(0, min(w - 2, x1)), max(0, min(h - 2, y1))
            x2, y2 = max(x1 + 1, min(w - 1, x2)), max(y1 + 1, min(h - 1, y2))

            cat_id = det["category_id"]
            cat_info = WASTE_CATEGORIES[cat_id]
            rgb = cat_info["color_rgb"]

            # Alt bilgi şeridi (92 px) ile temiz tuval oluştur
            banner_h = 92
            canvas = Image.new("RGB", (w, h + banner_h), (13, 20, 34))
            scene_pil = Image.fromarray(cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB))
            canvas.paste(scene_pil, (0, 0))
            draw = ImageDraw.Draw(canvas)

            # 1) Cisim kutusu + köşe çerçeveleri + üst etiket
            draw.rectangle([x1, y1, x2, y2], outline=rgb, width=4)
            corner = max(12, min(26, (x2 - x1) // 4, (y2 - y1) // 4))
            for (px, py, dx, dy) in (
                (x1, y1, corner, corner),
                (x2, y1, -corner, corner),
                (x1, y2, corner, -corner),
                (x2, y2, -corner, -corner),
            ):
                draw.line([(px, py), (px + dx, py)], fill=rgb, width=6)
                draw.line([(px, py), (px, py + dy)], fill=rgb, width=6)

            tag = f"#{event_seq:03d}  {det['category_name'].upper()}  %{det['confidence_pct']}"
            tb = draw.textbbox((0, 0), tag, font=self._font_label)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            lx1 = max(4, min(x1, w - tw - 22))
            ly1 = y1 - th - 18 if y1 - th - 18 >= 6 else min(h - th - 18, y2 + 6)
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            txt_col = (15, 23, 42) if lum > 165 else (255, 255, 255)
            draw.rounded_rectangle([lx1, ly1, lx1 + tw + 18, ly1 + th + 14], radius=6, fill=rgb)
            draw.text((lx1 + 9 - tb[0], ly1 + 7 - tb[1]), tag, font=self._font_label, fill=txt_col)

            # 2) Sol üstte (cisim oradaysa sağ üstte) yakın çekim penceresi (Picture-in-Picture)
            ox1, oy1, ox2, oy2 = det["bbox"][:4]
            obw, obh = max(1, ox2 - ox1), max(1, oy2 - oy1)
            px_o, py_o = int(obw * 0.22), int(obh * 0.22)
            crop_bgr = frame_bgr[
                max(0, oy1 - py_o) : min(fh0, oy2 + py_o),
                max(0, ox1 - px_o) : min(fw0, ox2 + px_o),
            ]
            if crop_bgr.size > 0 and min(crop_bgr.shape[:2]) >= 12:
                pip_max = min(240, max(140, w // 6))
                ch, cw = crop_bgr.shape[:2]
                ps = pip_max / float(max(ch, cw))
                pw, ph = max(48, int(round(cw * ps))), max(48, int(round(ch * ps)))
                pip_bgr = cv2.resize(crop_bgr, (pw, ph), interpolation=cv2.INTER_AREA if ps < 1 else cv2.INTER_CUBIC)
                pip_pil = Image.fromarray(cv2.cvtColor(pip_bgr, cv2.COLOR_BGR2RGB))
                # Cisim sol üstteyse sağ üste yerleştir
                put_right = (x1 < pw + 40 and y1 < ph + 50)
                box_w = max(pw, 112)
                ix = (w - box_w - 16) if put_right else 16
                iy = 16
                draw.rounded_rectangle([ix - 4, iy - 4, ix + box_w + 4, iy + ph + 26], radius=8, fill=(13, 20, 34), outline=rgb, width=3)
                canvas.paste(pip_pil, (ix + (box_w - pw) // 2, iy))
                draw.text((ix + 6, iy + ph + 4), "YAKIN ÇEKİM", font=self._font_stamp_sm, fill=rgb)

            # 3) Alt detaylı tarih-saat ve kategori şeridi
            days_tr = ("Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar")
            day_name = days_tr[dt_now.weekday()]
            date_tr = dt_now.strftime("%d.%m.%Y")
            time_tr = dt_now.strftime("%H:%M:%S")

            draw.rectangle([0, h, w, h + banner_h], fill=(13, 20, 34))
            draw.rectangle([0, h, w, h + 3], fill=rgb)
            draw.rectangle([0, h, 10, h + banner_h], fill=rgb)

            line1 = f"#{event_seq:03d}  •  {det['category_name'].upper()}  —  {det['bin_name']}  •  Güven: %{det['confidence_pct']}"
            line2 = f"Tarih: {date_tr} ({day_name})   |   Saat: {time_tr}   |   Çözünürlük: {fw0}×{fh0}"
            l1b = draw.textbbox((0, 0), line1, font=self._font_stamp_lg)
            l2b = draw.textbbox((0, 0), line2, font=self._font_stamp_md)
            draw.text((24, h + 14), line1, font=self._font_stamp_lg, fill=(248, 250, 252))
            draw.text((24, h + 52), line2, font=self._font_stamp_md, fill=(148, 163, 184))

            # Sağ alt köşe: Yalnız geniş (yatay) karelerde sol yazıyla çakışmayacaksa çiz
            right1 = "Akıllı Atık Algılama"
            right2 = self._model_name
            r1b = draw.textbbox((0, 0), right1, font=self._font_stamp_md)
            r2b = draw.textbbox((0, 0), right2, font=self._font_stamp_sm)
            r_max = max(r1b[2] - r1b[0], r2b[2] - r2b[0])
            l_max = max(l1b[2] - l1b[0], l2b[2] - l2b[0])
            if 24 + l_max + 30 < w - r_max - 20:
                draw.text((w - (r1b[2] - r1b[0]) - 20, h + 18), right1, font=self._font_stamp_md, fill=rgb)
                draw.text((w - (r2b[2] - r2b[0]) - 20, h + 52), right2, font=self._font_stamp_sm, fill=(148, 163, 184))

            day_folder = dt_now.strftime("%Y-%m-%d")
            target_dir = PHOTOS_DIR / day_folder
            target_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{dt_now.strftime('%Y-%m-%d_%H-%M-%S')}_{event_seq:03d}_{cat_id}_{det['confidence_pct']:02d}.jpg"
            out_path = target_dir / fname
            out_bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
            cv2.imencode(".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(out_path))

            rel = f"{day_folder}/{fname}"
            return f"/photos/{rel}", rel
        except Exception as exc:
            print(f"[Fotoğraf Kayıt Uyarı] {exc}")
            return "", ""

    def _record_unique_events(
        self, frame_bgr: np.ndarray, new_dets: List[Dict[str, Any]]
    ) -> None:
        h, w = frame_bgr.shape[:2]
        now = time.time()

        with self._lock:
            self._logged_spots = [s for s in self._logged_spots if now - s["ts"] <= 4.0]

            for det in new_dets:
                cx, cy = det["cx"], det["cy"]
                db = det["bbox"]
                if any(
                    math.hypot(cx - s["cx"], cy - s["cy"]) < 0.045
                    or self._box_iou(db, s["bbox"]) > 0.20
                    or self._box_overlap_min(db, s["bbox"]) > 0.45
                    for s in self._logged_spots
                ):
                    continue

                self._logged_spots.append({"cx": cx, "cy": cy, "bbox": db, "ts": now})
                cat_id = det["category_id"]
                self._counts[cat_id] = self._counts.get(cat_id, 0) + 1
                self._event_seq += 1
                dt_now = datetime.now()

                x1, y1, x2, y2 = det["bbox"]
                snap_name = f"waste_{dt_now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
                snap_path = SNAPSHOTS_DIR / snap_name
                pad_x, pad_y = int((x2 - x1) * 0.15), int((y2 - y1) * 0.15)
                crop = frame_bgr[
                    max(0, y1 - pad_y) : min(h, y2 + pad_y),
                    max(0, x1 - pad_x) : min(w, x2 + pad_x),
                ]
                snapshot_url = ""
                if crop.size > 0:
                    try:
                        cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(snap_path))
                        snapshot_url = f"/snapshots/{snap_name}"
                    except Exception:
                        snapshot_url = ""

                photo_url, photo_file = self._save_stamped_photo(frame_bgr, det, self._event_seq, dt_now)

                event = {
                    "id": self._event_seq,
                    "timestamp": dt_now.strftime("%d.%m.%Y %H:%M:%S"),
                    "date_str": dt_now.strftime("%d.%m.%Y"),
                    "time_short": dt_now.strftime("%H:%M:%S"),
                    "category_id": cat_id,
                    "category_name": det["category_name"],
                    "bin_name": det["bin_name"],
                    "color_hex": det["color_hex"],
                    "confidence_pct": det["confidence_pct"],
                    "snapshot_url": snapshot_url,
                    "photo_url": photo_url or snapshot_url,
                    "photo_file": photo_file,
                }
                self._history.insert(0, event)
                if len(self._history) > 200:
                    self._history = self._history[:200]

    def draw_annotations(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Canlı ekrana hafif iyileştirme uygular ve kutu üzerine SADECE çöp kategorisini yazar."""
        with self._lock:
            dets = list(self._active_detections)
            unknowns = list(self._unknown_overlays)
            persons = list(self._person_boxes) if self._detection_active else []
            roi_enabled = self._roi_enabled
            roi = dict(self._roi)
            enh_settings = dict(self._enhance_settings)

        disp_max = int(FILTER_SETTINGS.get("display_max_width", 1920))
        fh0, fw0 = frame_bgr.shape[:2]
        if fw0 > disp_max:
            ds = disp_max / float(fw0)
            frame_bgr = cv2.resize(frame_bgr, (disp_max, int(round(fh0 * ds))), interpolation=cv2.INTER_AREA)

            def _sb(b):
                return [int(round(v * ds)) for v in b[:4]]

            dets = [dict(d, bbox=_sb(d["bbox"])) for d in dets]
            unknowns = [dict(u, bbox=_sb(u["bbox"])) for u in unknowns]
            persons = [_sb(p) for p in persons]

        annotated = self._enhancer.enhance(frame_bgr, enh_settings).copy()
        h, w = annotated.shape[:2]

        if roi_enabled:
            rx1, ry1 = int(roi["x1"] * w), int(roi["y1"] * h)
            rx2, ry2 = int(roi["x2"] * w), int(roi["y2"] * h)
            overlay = annotated.copy()
            cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (245, 190, 50), -1)
            cv2.addWeighted(overlay, 0.08, annotated, 0.92, 0, annotated)
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (245, 190, 50), 2)

        if not dets and not roi_enabled and not unknowns and not persons:
            return annotated

        pil_img = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        if roi_enabled:
            rx1, ry1 = int(roi["x1"] * w), int(roi["y1"] * h)
            roi_tag = "ZEMİN ALGILAMA BÖLGESİ (ROI)"
            tb = draw.textbbox((0, 0), roi_tag, font=self._font_small)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(4, ry1 - th - 10)
            draw.rounded_rectangle(
                [rx1, ty, rx1 + tw + 16, ty + th + 8],
                radius=6,
                fill=(15, 23, 42),
                outline=(50, 190, 245),
                width=1,
            )
            draw.text((rx1 + 8, ty + 3), roi_tag, font=self._font_small, fill=(56, 189, 248))

        for (px1, py1, px2, py2) in persons:
            draw.rectangle([px1, py1, px2, py2], outline=(239, 68, 68), width=2)
            draw.text((px1 + 6, py1 + 4), "İNSAN / KOL - YOK SAYILIYOR", font=self._font_small, fill=(239, 68, 68))

        for ov in unknowns:
            ux1, uy1, ux2, uy2 = ov["bbox"]
            draw.rectangle([ux1, uy1, ux2, uy2], outline=(148, 148, 148), width=2)
            draw.text((ux1 + 4, max(2, uy1 - 20)), "ATIK DEĞİL / BELİRSİZ", font=self._font_small, fill=(200, 200, 200))

        for det in dets:
            x1, y1, x2, y2 = det["bbox"]
            cat_info = WASTE_CATEGORIES[det["category_id"]]
            rgb = cat_info["color_rgb"]

            draw.rectangle([x1, y1, x2, y2], outline=rgb, width=3)

            corner = max(10, min(22, (x2 - x1) // 5, (y2 - y1) // 5))
            for (px, py, dx, dy) in (
                (x1, y1, corner, corner),
                (x2, y1, -corner, corner),
                (x1, y2, corner, -corner),
                (x2, y2, -corner, -corner),
            ):
                draw.line([(px, py), (px + dx, py)], fill=rgb, width=5)
                draw.line([(px, py), (px, py + dy)], fill=rgb, width=5)

            label_text = f"{det['category_name'].upper()} %{det['confidence_pct']}"
            tb = draw.textbbox((0, 0), label_text, font=self._font_label)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]

            lx1 = max(2, min(x1, w - tw - 20))
            ly1 = y1 - th - 14
            if ly1 < 4:
                ly1 = min(h - th - 14, y1 + 4)

            luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            text_color = (15, 23, 42) if luminance > 165 else (255, 255, 255)

            draw.rounded_rectangle([lx1, ly1, lx1 + tw + 16, ly1 + th + 10], radius=6, fill=rgb)
            draw.text((lx1 + 8, ly1 + 4), label_text, font=self._font_label, fill=text_color)

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "model_mode": self._model_mode,
                "model_name": self._model_name,
                "model_error": self._model_error,
                "inference_ms": self._last_inference_ms,
                "active_detections": list(self._active_detections),
                "counts": dict(self._counts),
                "total_logged": sum(self._counts.values()),
                "history": list(self._history[:50]),
                "latest_event_id": self._event_seq,
                "ground_status": self._drop_detector.get_status(),
                "detection_active": self._detection_active,
                "roi_drawn": self._roi_drawn,
                "roi_enabled": self._roi_enabled,
                "roi": dict(self._roi),
            }

    def get_all_history(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._history)


def Path_exists(p: Any) -> bool:
    try:
        from pathlib import Path

        return Path(p).exists()
    except Exception:
        return False
