"""
Dahua DH-IPC-HFW1230TC1-SA PoE 2MP Akıllı Atık Kategorilendirme Sistemi
4 Kategori Yapılandırması: Metal, Cam, Kağıt / Karton, Plastik
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_local_env() -> None:
    """İsteğe bağlı yerel .env dosyasındaki kamera bilgilerini okur (.env GitHub'a yüklenmez)."""
    env_path = BASE_DIR / ".env"
    if not env_path.is_file():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


_load_local_env()

DATA_DIR = BASE_DIR / "data"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
PHOTOS_DIR = DATA_DIR / "fotograflar"
UPLOADS_DIR = DATA_DIR / "uploads"
MODELS_DIR = DATA_DIR / "models"
HF_CACHE_DIR = MODELS_DIR / "hf_cache"

for d in (DATA_DIR, SNAPSHOTS_DIR, PHOTOS_DIR, UPLOADS_DIR, MODELS_DIR, HF_CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Dahua PoE IP Kamera Varsayılan Ayarları (yerel .env varsa oradan okunur)
DAHUA_DEFAULTS = {
    "model": "Dahua PoE IP Kamera (2MP / 4MP)",
    "ip": os.environ.get("DAHUA_IP", ""),
    "port": int(os.environ.get("DAHUA_PORT", "554")),
    "username": os.environ.get("DAHUA_USER", "admin"),
    "password": os.environ.get("DAHUA_PASSWORD", ""),
    "channel": int(os.environ.get("DAHUA_CHANNEL", "1")),
    "subtype": int(os.environ.get("DAHUA_SUBTYPE", "0")),  # 0: Ana Akış (2MP/4MP), 1: Alt Akış
}

# DroidCam Telefon Kamerası Varsayılan Ayarları
DROIDCAM_DEFAULTS = {
    "ip": "",
    "port": 4747,
    "quality": "auto",  # auto (1080p->720p->/video) | 1080p | 720p | standard
}

# 4 Geri Dönüşüm Kategorisi: Metal, Cam, Kağıt / Karton, Plastik
WASTE_CATEGORIES = {
    "metal": {
        "id": "metal",
        "name": "Metal",
        "bin_name": "Gri Kutu (Metal)",
        "color_hex": "#94a3b8",
        "color_bgr": (184, 163, 148),
        "color_rgb": (148, 163, 184),
    },
    "cam": {
        "id": "cam",
        "name": "Cam",
        "bin_name": "Yeşil Kutu (Cam)",
        "color_hex": "#22c55e",
        "color_bgr": (94, 197, 34),
        "color_rgb": (34, 197, 94),
    },
    "kagit": {
        "id": "kagit",
        "name": "Kağıt / Karton",
        "bin_name": "Mavi Kutu (Kağıt / Karton)",
        "color_hex": "#3b82f6",
        "color_bgr": (246, 130, 59),
        "color_rgb": (59, 130, 246),
    },
    "plastik": {
        "id": "plastik",
        "name": "Plastik",
        "bin_name": "Sarı Kutu (Plastik)",
        "color_hex": "#facc15",
        "color_bgr": (21, 204, 250),
        "color_rgb": (250, 204, 21),
    },
}

# 4 kategori için somut, net YOLO-World sınıfları
PROMPT_TO_CATEGORY = {
    # Metal
    "aluminum can": ("metal", "Alüminyum Kutu"),
    "soda can": ("metal", "İçecek Kutusu"),
    "tin can": ("metal", "Teneke Kutu"),
    "metal can": ("metal", "Metal Kutu"),
    "aluminum foil": ("metal", "Alüminyum Folyo"),
    "metal lid": ("metal", "Metal Kapak"),
    # Cam
    "glass bottle": ("cam", "Cam Şişe"),
    "glass jar": ("cam", "Cam Kavanoz"),
    "wine bottle": ("cam", "Cam Şişe"),
    "beer bottle": ("cam", "Cam Şişe"),
    "glass cup": ("cam", "Cam Bardak"),
    "broken glass": ("cam", "Cam Parçası"),
    # Kağıt / Karton
    "cardboard box": ("kagit", "Karton Kutu"),
    "cardboard": ("kagit", "Karton"),
    "crumpled paper": ("kagit", "Buruşuk Kağıt"),
    "paper": ("kagit", "Kağıt"),
    "paper cup": ("kagit", "Karton Bardak"),
    "paper bag": ("kagit", "Kese Kağıdı"),
    "newspaper": ("kagit", "Gazete / Kağıt"),
    "tissue paper": ("kagit", "Kağıt Peçete"),
    "milk carton": ("kagit", "Karton İçecek Kutusu"),
    # Plastik
    "plastic bottle": ("plastik", "Plastik Şişe"),
    "water bottle": ("plastik", "Su Şişesi"),
    "plastic bag": ("plastik", "Plastik Poşet"),
    "plastic cup": ("plastik", "Plastik Bardak"),
    "plastic wrapper": ("plastik", "Plastik Ambalaj"),
    "candy wrapper": ("plastik", "Çikolata / Şeker Ambalajı"),
    "chip bag": ("plastik", "Cips / Atıştırmalık Paketi"),
    "toothbrush": ("plastik", "Diş Fırçası"),
    "ballpoint pen": ("plastik", "Kalem"),
    "plastic container": ("plastik", "Plastik Kap"),
}

# Belirsiz genel nesneler (ör. bottle/cup) tek başına kategoriye zorlanmaz.
# Bunlar yalnızca YOLO-World/ViT sonuçlarıyla desteklendiğinde değerlendirilir.
COCO_TO_CATEGORY = {
    "wine glass": ("cam", "Cam Bardak"),
    "vase": ("cam", "Cam Şişe / Kavanoz"),
    "toothbrush": ("plastik", "Diş Fırçası"),
    "fork": ("metal", "Çatal"),
    "book": ("kagit", "Kağıt / Karton"),
    "scissors": ("metal", "Metal"),
    "spoon": ("metal", "Metal"),
    "knife": ("metal", "Metal"),
}

# Atık OLMAYAN COCO sınıfları: yalnızca gerçekten yere konabilecek canlı/elektronik kişisel eşyalar.
# (Not: suitcase, dining table, tv, oven gibi büyük eşyalar çıkarıldı; YOLOv8s bunları sıkça
#  deodorant kutusu, karton kutu veya cam bardakla karıştırıp gerçek atıkları reddediyordu.)
NON_WASTE_COCO_CLASSES = {
    "person", "cat", "dog", "bird", "cell phone", "remote", "laptop", "mouse", "keyboard", "clock",
}

# ViT TrashNet (yangy50/garbage-classification) -> 4 kategori birebir eşleşme
VIT_TO_CATEGORY = {
    "metal": "metal",
    "glass": "cam",
    "paper": "kagit",
    "cardboard": "kagit",
    "plastic": "plastik",
}

DEFAULT_DETECTOR_SETTINGS = {
    "confidence": 0.18,
    "coco_confidence": 0.25,
    "iou": 0.45,
    "imgsz": 640,
    "roi_enabled": False,
    "roi": {"x1": 0.05, "y1": 0.35, "x2": 0.95, "y2": 0.98},
    "detect_interval_ms": 150,
    "log_cooldown_sec": 6.0,
    # Görüntü iyileştirme YALNIZCA canlı ekran önizlemesinde hafif düzeyde uygulanır;
    # sınıflandırıcılar ve VLM her zaman doğal HAM kamera görüntüsünü görür!
    "enhance_enabled": True,
    "enhance_clahe": True,
    "enhance_clahe_clip": 1.2,
    "enhance_sharpen": 0.18,
    "enhance_denoise": False,
    "enhance_white_balance": False,
    "enhance_gamma": 1.02,
    "enhance_brightness": 0,
}

# ---------------------------------------------------------------------------
# Yanlış alarm filtreleri (kol / el / insan / sabit nesne / kağıt-karton yanlılığı)
# Değerleri buradan ayarlayabilirsiniz.
# ---------------------------------------------------------------------------
FILTER_SETTINGS = {
    # İnsan (kol, el, gövde) algılama: YOLOv8s COCO "person" sınıfı
    "person_detect_enabled": True,
    "person_confidence": 0.30,
    "person_mask_pad": 0.06,          # insan kutusu payı (oturan kişide halıya taşmasın; maks 24 px ile sınırlı)
    "person_mask_max_pad_px": 24,
    "furniture_mask_enabled": True,   # ROI kenarına değen sandalye/mobilya kenarlarını yok say
    "furniture_confidence": 0.25,
    # İnsan / hareket zemin bölgesinden çıktıktan sonra beklenecek süre (sn)
    "calm_after_person_sec": 0.55,
    "calm_after_motion_sec": 0.45,
    "roi_motion_ratio": 0.015,        # nesne çevresindeki hareket eşiği (x2 uygulanır)
    "global_motion_ratio": 0.10,      # zeminin %10'undan fazlası aynı anda değişirse (ışık vb.) herkes bekler
    "near_zone_frac": 0.6,            # kol/hareket sadece nesnenin bu oranda genişletilmiş çevresinde aranır
    # Nesne yere düştükten sonra kutusu bu kadar süre sabit kalmalı (sn)
    "stable_time_sec": 0.50,
    "stable_iou": 0.55,
    # Zemin kenarına değen leke = dışarıdan uzanan kol/gölge -> yok sayılır
    "reject_border_touch": True,
    "border_margin_px": 4,
    # Ten rengi oranı bu değeri aşan leke el/kol kabul edilir
    "max_skin_ratio": 0.30,
    # Sınıflandırıcı eşikleri
    "min_score": 0.55,                # genel en düşük güven
    "min_margin": 0.08,               # 1. ve 2. kategori arası en az fark
    "vit_only_min_score": 0.68,       # sadece ViT oy verdiyse (dedektör desteği yok)
    "paper_min_score": 0.78,          # kağıt/karton için ekstra yüksek eşik (dedektör desteği yoksa)
    "vit_trash_reject": 0.40,         # ViT "trash/diğer" olasılığı bunu aşarsa belirsiz say
    "show_unknown": True,             # belirsiz nesneleri ekranda gri kutu ile göster (sayılmaz)

    # --- Yüksek duvara monte kamera / uzak ve küçük nesneler ---
    # Zemin (ROI) en az bu kadar piksel genişlikte işlenir; küçük ROI'de tam çözünürlüğe çıkılır.
    "roi_target_width_px": 1100,
    "max_work_width_px": 2560,        # 4MP kamerada küçük ROI tam çözünürlükte işlenebilir
    "min_blob_area_px": 40,           # çalışma çözünürlüğünde en küçük nesne alanı
    "min_blob_side_px": 6,            # en küçük kenar
    "stable_center_shift": 0.006,     # küçük nesnede kutu titremesi toleransı (kare oranı)
    "person_imgsz": 640,              # yukarıdan bakan kamerada insanı daha iyi bulmak için
    # 21.12 parçalı tarama (SAHI benzeri) — geniş alanda uzaktaki küçük insanı bulmak için
    "person_tiled_enabled": True,
    "person_tile_trigger": 2.0,       # arama alanı imgsz'nin bu katından büyükse karolara böl
    "person_tile_scale": 1.5,         # karo boyu = imgsz x bu oran
    "person_tile_interval_sec": 1.0,  # parçalı tarama en fazla bu sıklıkla (CPU tasarrufu)
    # 21.12 nesne takibi + oy: karar birkaç karenin birleşik görüşüyle verilir
    "vote_frames": 3,                 # 1 = eski davranış (tek kare)
    "vote_interval_sec": 0.15,
    "vote_past_max_age_sec": 0.9,     # onaydan önceki bu kadar yakın kareler oy sayılır (ek bekleme olmaz)
    "vote_require_agreement": True,   # kareler aynı etikette anlaşamazsa "Belirsiz" (yanlışı azaltır)
    "vote_early_accept": 0.97,        # ilk karar bu kadar netse beklemeden kaydet
    # 21.12 süper çözünürlük (Real-ESRGAN x4, data/models/sr): kırpıntının kısa kenarı bundan küçükse.
    # KAPALI: gerçek fotoğraf testinde (28/48 px uzak nesne) yanlış etiketi ve yanlış alarmı ~2 katına
    # çıkardı (Real-ESRGAN küçük nesnede sahte doku uyduruyor, modeller bunu yanlış okuyor).
    # Özel model SR'lı örneklerle yeniden eğitilirse tekrar denenebilir.
    "super_res_enabled": False,
    "super_res_max_side": 96,
    "super_res_custom": True,         # büyütülmüş kırpıntı özel modele verilsin mi
    "super_res_vit": True,            # büyütülmüş kırpıntı ViT'ye verilsin mi
    "classify_imgsz": 640,            # kırpılan nesne YOLO'ya bu boyutta verilir
    "crop_min_side_px": 384,          # küçük kırpmalar bu boyuta kadar büyütülür (en fazla 4x)
    "crop_enhance": True,             # kırpılan küçük nesneye CLAHE + keskinleştirme
    "person_search_margin": 0.35,     # insan araması ROI çevresinde bu oranda pay bırakılarak yapılır
    "display_max_width": 1920,
    # --- Ortamdaki atık olmayan nesneler (mobilya, çanta, telefon vb.) ---
    "max_blob_roi_frac": 0.60,        # zeminin %60'ından büyük "yeni nesne" atık sayılmaz (sandalye, çanta...)
    "non_waste_confidence": 0.40,     # atık olmayan COCO sınıfı bu güvenle görülürse atık sayılmaz

    # --- 21.12: Zemin farkı dedektörü (drop_detector.py) ---
    "work_width_px": 1280,            # zemin bu genişlikte işlenir (uzak 15-20 px nesneler için; 800 = daha hızlı)
    "warmup_frames": 8,               # boş zemin bu kadar karenin medyanıyla öğrenilir
    "osd_cut_frac": 0.08,             # karenin üst %8'i (kamera tarih/saat yazısı) yok sayılır
    # Kamera titremesi telafisi: telefon kamerasında şart, sabit kamerada zararsız (kayma ~0)
    "stabilize_enabled": True,
    "stabilize_ecc": True,            # dönme dahil ince hizalama
    "align_margin_frac": 0.06,        # hizalama için zemin çevresinde bırakılan pay
    "align_tolerance_px": 1,          # 1-2 px artık kaymayı fark saymayan tolerans
    "max_camera_shift_frac": 0.05,    # bundan fazla kayma = kamera oynatıldı
    "relearn_after_camera_move_sec": 2.0,   # kamera kalıcı oynatılırsa zemini yeniden öğren
    "relearn_after_big_change_sec": 4.0,    # ışık açılıp kapanırsa zemini yeniden öğren
    "big_change_ratio": 0.45,         # zeminin bu kadarı aynı anda değişirse "ani ışık değişimi"
    "fg_threshold": 18,               # zemin farkı alt eşiği (sabit Dahua kamerada yüksek hassasiyet)
    "fg_chroma_threshold": 10.5,      # LAB renk farkı eşiği (açık/desenli halıda net cisim ayrımı)
    "fg_ncc_threshold": 0.45,         # yerel yapısal/doku bozulması eşiği (beyaz kağıt, şeffaf cam & metal için)
    "motion_threshold": 18,
    "bg_learn_rate": 0.005,           # boş zeminin yavaş ışık uyumu (yalnız sahne tamamen sakinken)
    "group_dist_frac": 0.032,         # bu mesafedeki parçalar tek nesne sayılır (zemin boyuna oranla)
    "track_keep_missing_sec": 1.5,
    "shadow_max_chroma": 9.0,         # gölge/ışık: renk değişimi bu değerin altında
    "shadow_min_texture_ncc": 0.55,   # desenli zeminde: desen korunuyorsa gölgedir
    "shadow_max_sharpness": 0.30,     # düz zeminde: kenar bu kadar yumuşaksa gölgedir
}

# --- Özel atık modeli (internetteki açık veri setleriyle eğitilen; egitim/egit.bat) ---
# Model dosyası yoksa veya enabled=False ise eski ViT (yangy50/garbage-classification) kullanılır.
SITE_DATA_DIR = DATA_DIR / "saha_veri"            # elle sınıflandırılmış saha görüntüleri (eğitime eklenir)
SITE_CROPS_DIR = DATA_DIR / "saha_kirpintilari"   # uygulamanın otomatik kaydettiği kırpıntılar
CUSTOM_MODEL_SETTINGS = {
    "enabled": True,  # 21.12: tekrar açıldı. Mesafe testinde ViT tek başına yanlışların çoğunu üretiyordu
                      # (13.12'de kapatılmıştı; kapatmak için False). v2 eğitimi: data/models/ozel_atik_v2
    "model_dir": MODELS_DIR / "ozel_atik",
    "non_waste_reject": 0.45,       # "atık değil" olasılığı bunu aşarsa sayılmaz (el, kol, zemin, mobilya)
    "other_waste_reject": 0.40,     # "diğer atık" (yemek, tekstil...) bunu aşarsa 4 kutuya yazılmaz
    "custom_only_min_score": 0.70,  # YOLO desteği yoksa özel modelin en az güveni
    "paper_min_score": 0.78,        # kağıt/karton için (YOLO desteği yoksa)
    "save_crops": True,             # her algılanan nesnenin kırpıntısını saha_kirpintilari/ altına kaydet
    "save_crops_max_per_day": 3000,
    "auto_background_crops": 30,    # algılama başlarken boş zeminden kaç "atık değil" örneği kaydedilsin
}

# --- 21.12: Kategori karar eşikleri (detector._decide) ---
# Özel model + ViT birlikte oy verir; YOLO dedektörü o kategoriyi de görürse bonus eklenir.
# Değerler gerçek atık fotoğraflarının zemin görüntüleri üzerinde 28/48/96 px testinden seçildi.
DECISION_SETTINGS = {
    # 21.12: gerçek zemin + eğitimde görülmemiş fotoğraflarla 28/48/96 px mesafe testinden ayarlandı
    "custom_weight": 0.8,
    "vit_weight": 0.2,
    "custom_non_waste_reject": 0.35,  # özel model "atık değil" olasılığı bunu aşarsa sayılmaz
    "custom_other_reject": 0.55,      # "diğer atık" (yemek, tekstil) bunu aşarsa 4 kutuya yazılmaz
    "vit_trash_reject": 0.70,
    "detector_bonus": 0.25,
    "min_score": 0.60,
    "paper_extra": 0.10,              # kağıt/karton biraz daha emin olmalı
    "min_margin": 0.05,
    "person_reject_conf": 0.50,       # kırpmada nesnenin üstünde insan/kol (YOLO) bu güvenle görülürse
    "non_waste_reject_conf": 0.55,    # sandalye, telefon, kumanda, saat... bu güvenle görülürse
    "skin_reject": 0.45,              # özel model yokken ten rengi oranı sınırı
    "skin_reject_with_custom": 0.60,  # özel model varken (karton/kahverengi kağıt ten rengine benzer)
}

# --- Yerel Görsel-Dil Modeli (VLM: Qwen3-VL-4B-Instruct 4-bit CUDA) ---
# RTX/CUDA GPU varsa birincil evrensel malzeme & cisim karar motorudur.
# GPU yoksa veya model dosyaları henüz indirilmediyse klasik yedek motor otomatik devreye girer.
VLM_SETTINGS = {
    "enabled": True,
    "model_id": "unsloth/Qwen3-VL-4B-Instruct-bnb-4bit",
    "max_side": 448,
    "bg_max_side": 224,
    "use_before_after": False,         # İlk geçişte tüm görsel dikkat tek yüksek çözünürlüklü kırpıntıda (~1.3 sn)
    "verify_with_before_after": True,  # Güven sınırda (<0.72) ise ÖNCE/SONRA 2 görüntülü doğrulama yapar
    "max_new_tokens": 28,
    "min_confidence": 0.55,
    "warmup": True,
}

# --- Evrensel Prompt-Free Nesne & El Dedektörü (YOLOE-11s-seg-pf, 4585+ sınıf) ---
# GPU'da ~10 ms'de hem insan eli/kolu/parmağı maskeler hem şeffaf cam / düşük kontrastlı cisimleri kurtarır.
YOLOE_SETTINGS = {
    "enabled": True,
    "weights": MODELS_DIR / "yoloe-11s-seg-pf.pt",
    "confidence": 0.24,
    "imgsz": 640,
    "interval_sec": 0.12,
    "gpu_only": True,
}
