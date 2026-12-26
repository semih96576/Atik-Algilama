"""
Görsel-Dil Modeli (VLM) Tabanlı Evrensel Cisim ve Malzeme Sınıflandırıcısı
==========================================================================
Model: Qwen3-VL-4B-Instruct (4-bit NF4, RTX CUDA GPU'da ~3.2 GB VRAM, ~0.7-1.1 sn/cisim)

Neden VLM?
- Klasik TrashNet / EfficientNet modelleri yalnızca ~30 tipik çöp örneğini ezberler;
  renkli cam bardak, deodorant kutusu, gözlük, baskılı karton kutu, çay bardağı, anahtar,
  çatal/kaşık gibi gerçek dünya cisimlerinde sıkça yanılır.
- Qwen3-VL-4B-Instruct dünya bilgisi + 32 dilde OCR + malzeme/yansıma/şeffaflık
  anlayışıyla her türlü cismi önce tanır ("green Coca-Cola glass cup",
  "Old Spice plastic deodorant", "Dahua cardboard box", "empty carpet/shadow"),
  ardından birincil malzemesine göre 4 geri dönüşüm kategorisinden birine
  (metal, cam, kagit, plastik) veya diger_atik / atik_degil sınıfına ayırır.

Çevrimdışı çalışma:
- Model ağırlıkları data/models/hf_cache içine indirildikten sonra tamamen
  yerelden (local_files_only=True) çalışır, internet gerektirmez.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image


VALID_CATEGORIES = ("metal", "cam", "kagit", "plastik", "diger_atik", "atik_degil")

_CAT_ALIASES = {
    "metal": "metal",
    "aluminum": "metal",
    "aluminium": "metal",
    "aluminyum": "metal",
    "alüminyum": "metal",
    "tin": "metal",
    "teneke": "metal",
    "steel": "metal",
    "iron": "metal",
    "brass": "metal",
    "copper": "metal",
    "foil": "metal",
    "folyo": "metal",
    "cam": "cam",
    "glass": "cam",
    "crystal": "cam",
    "kristal": "cam",
    "kagit": "kagit",
    "kağıt": "kagit",
    "karton": "kagit",
    "paper": "kagit",
    "cardboard": "kagit",
    "carton": "kagit",
    "plastik": "plastik",
    "plastic": "plastik",
    "pet": "plastik",
    "pvc": "plastik",
    "foam": "plastik",
    "styrofoam": "plastik",
    "diger_atik": "diger_atik",
    "diğer_atık": "diger_atik",
    "diger": "diger_atik",
    "diğer": "diger_atik",
    "other": "diger_atik",
    "organic": "diger_atik",
    "food": "diger_atik",
    "textile": "diger_atik",
    "fabric": "diger_atik",
    "cloth": "diger_atik",
    "wood": "diger_atik",
    "atik_degil": "atik_degil",
    "atık_değil": "atik_degil",
    "atik degil": "atik_degil",
    "atık değil": "atik_degil",
    "none": "atik_degil",
    "empty": "atik_degil",
    "background": "atik_degil",
    "floor": "atik_degil",
    "carpet": "atik_degil",
    "shadow": "atik_degil",
    "person": "atik_degil",
    "hand": "atik_degil",
}

# Nesne adında açıkça boş zemin / gölge / insan / kişisel elektronik geçiyorsa koruma kalkanı
_FORCE_NOT_WASTE_WORDS = (
    "empty floor", "empty carpet", "empty ground", "empty surface", "empty rug",
    "just floor", "just carpet", "carpet texture", "carpet pattern", "floor texture",
    "wood texture", "tile floor", "textured surface", "unknown surface", "dark surface",
    "shadow only", "only shadow", "cast shadow", "no object", "nothing", "blank",
    "boş zemin", "boş halı", "sadece gölge",
    "human hand", "human arm", "human foot", "person", "finger", "palm",
    "smartphone", "cell phone", "mobile phone", "iphone", "tv remote", "remote control",
    "wristwatch", "smartwatch", "laptop", "computer mouse", "keyboard",
    "chair", "chair leg", "chair back", "furniture", "table leg", "bed frame", "sandalye", "mobilya",
)

_FORCE_OTHER_WASTE_WORDS = (
    "tekstil", "fabric", "cloth", "towel", "sock", "shirt", "clothing", "garment",
    "banana peel", "apple core", "food waste", "bread", "fruit", "vegetable",
    "leather shoe", "sneaker", "slipper",
)

# Kompakt, yüksek isabetli İngilizce istem (~185 token -> 2.5x daha hızlı ön-işleme + en yüksek Qwen3-VL doğruluğu)
SINGLE_IMAGE_PROMPT = """You are a precision recycling material classifier. Identify the object on the surface and classify its PRIMARY material into ONE of 6 classes.
IMPORTANT: Even if the item is clean, new, or reusable (e.g., drinking glass, deodorant stick, sunglasses, product box, pen, key, spoon), ALWAYS classify it by its primary material!

Classes:
- cam: ANY glass item — clear or colored drinking glass (e.g. green Coca-Cola glass cup, tea glass, wine glass), glass bottle (soda/beer/wine/perfume/oil), glass jar, mirror, broken glass. Thick rounded rim, embossed glass logo, refraction = cam (NOT plastik!).
- plastik: ANY plastic item — PET water/drink bottle, deodorant/shampoo/lotion stick or bottle (e.g. Old Spice), plastic-frame sunglasses/eyewear, headband/clip, plastic bag/wrapper/chip bag, pen, toothbrush, lighter, bottle cap, plastic cup/container, styrofoam, plastic-coated cable/cord. Glossy molded colored plastic = plastik (NOT metal!).
- kagit: ANY paper/cardboard — cardboard/product box (including glossy printed electronics/camera/medicine boxes), corrugated carton, milk/juice carton (Tetra Pak), paper sheet, receipt, tissue/napkin, book, notebook, newspaper, paper cup/bag.
- metal: ANY metal item — aluminum soda/beverage can, tin food can, aerosol spray can, aluminum foil, metal lid/cap, metal cutlery (fork/spoon/knife/scissors), key, coin, screw/nail/metal tool, metal bottle/tin.
- diger_atik: Real objects NOT made of the 4 materials above — food/organic waste, fabric/cloth/clothing/towel, shoes/leather, raw wood.
- atik_degil: NO new object present (empty floor/carpet/rug/wood/tile texture, shadow, glare), OR furniture/room parts (chair, chair leg/backrest, table, bed, wall), OR human hand/arm/foot/person, animal, OR personal electronics (smartphone, TV remote, wristwatch, laptop, mouse, keyboard).

Reply ONLY with one plain line separated by | (no angle brackets, no extra text):
object name|class|confidence"""

COMPARE_IMAGE_PROMPT = """You are a precision recycling material classifier comparing 2 photos of the same floor spot:
- Image 1 (BEFORE): empty floor/surface.
- Image 2 (AFTER): current view where a new object may have been dropped.

Step 1: If Image 2 has NO real new physical object (only shadow, lighting change, glare, or shifted empty carpet/floor texture), reply: empty surface|atik_degil|98
Step 2: If Image 2 shows furniture (chair, chair leg/backrest, table, bed), a human hand/arm/foot/person, animal, or personal electronics (smartphone, TV remote, wristwatch, laptop, mouse), reply: object name|atik_degil|96
Step 3: Otherwise identify the new object (even if clean/new/reusable!) and classify its PRIMARY material:
- cam: clear or colored glass cup (e.g. green Coca-Cola glass, tea glass), glass bottle/jar/perfume, broken glass. (Thick rim, embossed logo, refraction = cam, NOT plastik!)
- plastik: PET bottle, deodorant/shampoo stick or bottle (e.g. Old Spice), plastic-frame sunglasses/eyewear, headband/clip, plastic bag/wrapper/chip bag, pen, toothbrush, lighter, cap, plastic cup/container, foam, plastic-coated cable. (Glossy colored molded plastic = plastik, NOT metal!)
- kagit: cardboard/product box (even glossy printed boxes), carton, Tetra Pak, paper, receipt, napkin, book/notebook, newspaper, paper cup/bag.
- metal: aluminum/soda/tin/aerosol can, aluminum foil, metal lid/cap, metal fork/spoon/knife/scissors, key, coin, screw/tool, metal tin.
- diger_atik: food/organic, cloth/fabric/towel/clothing, shoe, raw wood.

Reply ONLY with one plain line separated by | (no angle brackets, no extra text):
object name|class|confidence"""


def _normalize_category(raw: str, obj_name: str = "") -> Optional[str]:
    def _clean(s: str) -> str:
        return re.sub(r"\s+", " ", str(s or "").strip().lower())

    n = _clean(obj_name)
    # Tutarlılık kalkanı: model nesneyi açıkça boş halı/gölge/el/telefon/tekstil olarak tanımladıysa
    # yanlışlıkla 4 geri dönüşüm sınıfına düşmesini engelle.
    if n:
        if any(w in n for w in _FORCE_NOT_WASTE_WORDS) or n in (
            "carpet", "rug", "floor", "ground", "shadow", "surface", "texture", "pattern", "empty", "none", "hand", "arm",
        ):
            return "atik_degil"
        if any(w in n for w in _FORCE_OTHER_WASTE_WORDS):
            # Halı/zemin dokusu tek başına "tekstil" diye okunabilir -> geri dönüşüm kutusuna sayma
            return "diger_atik"

    c = _clean(raw)
    if c in VALID_CATEGORIES:
        return c
    if c in _CAT_ALIASES:
        return _CAT_ALIASES[c]
    for k, v in _CAT_ALIASES.items():
        if k and k in c:
            return v
    return None


def _prepare_pil(bgr: np.ndarray, min_side: int = 160, max_side: int = 384) -> Image.Image:
    """Ham BGR kırpıntıyı bozmadan (CLAHE/keskinleştirme OLMADAN) VLM için uygun boyuta getirir."""
    h, w = bgr.shape[:2]
    long_side = max(h, w)
    short_side = min(h, w)
    if long_side > max_side:
        scale = max_side / float(long_side)
        bgr = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    elif short_side < min_side and long_side < max_side:
        scale = min(3.0, min_side / float(max(1, short_side)), max_side / float(max(1, long_side)))
        if scale > 1.05:
            bgr = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                             interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _parse_response(text: str) -> Dict[str, Any]:
    """Hem hızlı 'nesne|kategori|guven' biçimini hem yedek JSON yanıtlarını güvenle ayrıştırır."""
    s = (text or "").strip()
    if not s:
        return {"obj": "", "cat": "", "conf": 0.0}

    # İlk dolu satırı al
    lines = [ln.strip().strip("`") for ln in s.splitlines() if ln.strip() and not ln.strip().startswith("```")]
    first = lines[0] if lines else s

    # 1) Pipe biçimi: green glass cup|cam|96
    if "|" in first:
        parts = [p.strip() for p in first.split("|")]
        obj = parts[0] if len(parts) >= 1 else ""
        cat = parts[1] if len(parts) >= 2 else ""
        conf_s = parts[2] if len(parts) >= 3 else "85"
        m_num = re.search(r"\d+(?:\.\d+)?", conf_s)
        conf = float(m_num.group(0)) if m_num else 85.0
        return {"obj": obj, "cat": cat, "conf": conf}

    # 2) Yedek JSON ayrıştırma
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict):
                return {
                    "obj": str(data.get("obj") or data.get("nesne") or ""),
                    "cat": str(data.get("cat") or data.get("kategori") or data.get("class") or ""),
                    "conf": float(data.get("conf") or data.get("guven") or 85.0),
                }
        except Exception:
            pass

    # 3) Son çare: metin içinde geçerli sınıf adı ara
    low = s.lower()
    for vc in VALID_CATEGORIES:
        if re.search(rf"\b{vc}\b", low):
            return {"obj": first[:40], "cat": vc, "conf": 75.0}
    return {"obj": first[:40], "cat": "", "conf": 0.0}


class VLMClassifier:
    """Yerel Qwen3-VL-4B-Instruct (4-bit CUDA) tabanlı evrensel cisim ve malzeme sınıflandırıcısı."""

    def __init__(
        self,
        model_id: str,
        cache_dir: Path,
        max_side: int = 384,
        bg_max_side: int = 224,
        max_new_tokens: int = 28,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.cache_dir = Path(cache_dir)
        self.max_side = int(max_side)
        self.bg_max_side = int(bg_max_side)
        self.max_new_tokens = int(max_new_tokens)
        self.ok = False
        self.error: Optional[str] = None
        self.device = "cpu"
        self.model = None
        self.processor = None
        self._lock = threading.Lock()
        self._load(local_files_only=local_files_only)

    def _load(self, local_files_only: bool = True) -> None:
        import torch
        from transformers import AutoConfig, AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        if not torch.cuda.is_available():
            self.error = "CUDA GPU bulunamadı; VLM devre dışı (yedek sınıflandırıcı kullanılacak)."
            print(f"[VLM Bilgi] {self.error}")
            return

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        t0 = time.perf_counter()
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        # transformers 5.x uyumu: Unsloth bnb-4bit kontrol noktasında görsel kodlayıcı (model.visual)
        # tam BF16 olarak saklanır; skip listesinde "model.visual" mutlaka yer almalıdır.
        skip_modules = [
            "embed_tokens", "embedding", "lm_head", "multi_modal_projector",
            "merger", "modality_projection", "router", "visual", "model.visual",
            "vision_tower", "model.vision_tower",
        ]
        cfg = AutoConfig.from_pretrained(
            self.model_id,
            cache_dir=str(self.cache_dir),
            local_files_only=local_files_only,
        )
        if getattr(cfg, "quantization_config", None):
            qc = dict(cfg.quantization_config)
            existing_skip = list(qc.get("llm_int8_skip_modules") or [])
            for sm in skip_modules:
                if sm not in existing_skip:
                    existing_skip.append(sm)
            qc["llm_int8_skip_modules"] = existing_skip
            cfg.quantization_config = qc

        load_kwargs: Dict[str, Any] = {
            "config": cfg,
            "cache_dir": str(self.cache_dir),
            "local_files_only": local_files_only,
            "device_map": {"": 0},
            "attn_implementation": "sdpa",
            "dtype": compute_dtype,
        }
        if not getattr(cfg, "quantization_config", None):
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=skip_modules,
            )

        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_id,
                cache_dir=str(self.cache_dir),
                local_files_only=local_files_only,
                min_pixels=64 * 32 * 32,
                max_pixels=self.max_side * self.max_side,
            )
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_id,
                **load_kwargs,
            )
            self.model.eval()
            self.device = "cuda:0"
            self.ok = True
            vram_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
            dt = time.perf_counter() - t0
            print(f"[VLM Hazır] {self.model_id} yüklendi ({dt:.1f}s, VRAM: {vram_gb:.2f} GB)")
        except Exception as exc:
            self.error = str(exc)
            self.ok = False
            print(f"[VLM Uyarı] {self.model_id} yüklenemedi: {exc}")

    def warmup(self) -> None:
        if not self.ok:
            return
        import torch

        dummy = np.full((160, 160, 3), 120, dtype=np.uint8)
        try:
            self.classify(dummy, max_new_tokens=10)
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[VLM Isınma Uyarı] {exc}")

    def classify(
        self,
        crop_bgr: np.ndarray,
        bg_bgr: Optional[np.ndarray] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Kırpılmış HAM (işlenmemiş) cisim görüntüsünü sınıflandırır.
        bg_bgr verilirse 2 görüntülü ÖNCE/SONRA karşılaştırması yapar.
        """
        if not self.ok or crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 8:
            return {"ok": False, "category": None, "confidence": 0.0, "object_name": "", "material": "", "raw": "", "ms": 0.0}

        import torch

        t0 = time.perf_counter()
        use_compare = (
            bg_bgr is not None
            and bg_bgr.size > 0
            and min(bg_bgr.shape[:2]) >= 16
        )

        if use_compare:
            bg_pil = _prepare_pil(bg_bgr, min_side=112, max_side=self.bg_max_side)
            obj_pil = _prepare_pil(crop_bgr, min_side=160, max_side=self.max_side)
            content = [
                {"type": "image", "image": bg_pil},
                {"type": "image", "image": obj_pil},
                {"type": "text", "text": COMPARE_IMAGE_PROMPT},
            ]
        else:
            obj_pil = _prepare_pil(crop_bgr, min_side=160, max_side=self.max_side)
            content = [
                {"type": "image", "image": obj_pil},
                {"type": "text", "text": SINGLE_IMAGE_PROMPT},
            ]

        messages = [{"role": "user", "content": content}]
        tokens_limit = int(max_new_tokens or self.max_new_tokens)

        with self._lock:
            try:
                inputs = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                inputs.pop("token_type_ids", None)
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                in_len = inputs["input_ids"].shape[1]

                with torch.inference_mode():
                    gen_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=tokens_limit,
                        do_sample=False,
                        use_cache=True,
                    )

                out_ids = gen_ids[:, in_len:]
                text = self.processor.batch_decode(
                    out_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0].strip()
                del inputs, gen_ids, out_ids
                torch.cuda.empty_cache()
            except Exception as exc:
                print(f"[VLM Çıkarım Hata] {exc}")
                return {
                    "ok": False,
                    "category": None,
                    "confidence": 0.0,
                    "object_name": "",
                    "material": "",
                    "raw": str(exc),
                    "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }

        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        parsed = _parse_response(text)
        obj_name = str(parsed.get("obj", "")).strip()
        raw_cat = str(parsed.get("cat", "")).strip()
        cat = _normalize_category(raw_cat, obj_name=obj_name)

        try:
            conf = float(parsed.get("conf", 85.0))
            if conf > 1.0:
                conf /= 100.0
            conf = min(0.99, max(0.0, conf))
        except Exception:
            conf = 0.85

        return {
            "ok": cat is not None,
            "category": cat,
            "confidence": conf,
            "object_name": obj_name,
            "material": cat or "",
            "raw": text,
            "ms": ms,
        }
