"""
Özel Atık Modeli Eğitimi
========================
İnternetteki açık lisanslı veri setlerini indirir, hazırlar ve
EfficientNet-B0 tabanlı 6 sınıflı bir sınıflandırıcı eğitir:

    metal, cam, kagit, plastik, diger_atik, atik_degil

Veri setleri (Hugging Face):
  - TrashNet            garythung/trashnet               MIT        (karton, cam, metal, kağıt, plastik, çöp)
  - RealWaste           shahzaibvohra/realwaste          CC BY 4.0  (gerçek çöp sahası fotoğrafları)
  - HaGRID (alt küme)   neilrigaud/hagrid-subset         MIT (HF sayfası; orijinali CC BY-SA 4.0)
                                                         -> el, kol, insan  = "atik_degil"
  - İç mekan sahneleri  keremberke/indoor-scene-classification  MIT
                                                         -> zemin, mobilya, oda = "atik_degil"
Sahadan veri (isteğe bağlı, en değerlisi):
  - data/saha_veri/<sinif>/*.jpg   (kendi kameranızdan, elle doğru klasöre taşınmış kırpıntılar)
  - data/saha_veri/atik_degil_otomatik/*.jpg  (uygulama, algılama başlarken boş zeminden otomatik kaydeder)

Kullanım:  egit.bat   (veya)   .venv\\Scripts\\python.exe egitim\\egit.py [--epochs 8] [--sadece-indir]
Sonuç:     data/models/ozel_atik/model.pt + meta.json + rapor.txt
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from custom_classifier import CLASSES, IMG_SIZE, build_model, letterbox_rgb, to_tensor  # noqa: E402

DATA = ROOT / "data"
RAW = DATA / "egitim_verisi" / "ham"
PREP = DATA / "egitim_verisi" / "hazir"
SITE = DATA / "saha_veri"
OUT = DATA / "models" / "ozel_atik"

# Uygulama HF'yi çevrimdışı kullanıyor; eğitimde indirmeye izin ver
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TRASHNET_MAP = {
    "cardboard": "kagit", "paper": "kagit", "glass": "cam",
    "metal": "metal", "plastic": "plastik", "trash": "diger_atik",
}
REALWASTE_MAP = {
    "Cardboard": "kagit", "Paper": "kagit", "Glass": "cam", "Metal": "metal",
    "Plastic": "plastik", "Food Organics": "diger_atik", "Miscellaneous Trash": "diger_atik",
    "Textile Trash": "diger_atik", "Vegetation": "diger_atik",
}
REALWASTE_CAP = {"diger_atik": 220}  # kaynak sınıf başına en fazla
HAGRID_CLASSES = ["no_gesture", "grabbing", "grip", "palm", "fist", "point", "one", "like", "stop", "ok"]
HAGRID_PER_CLASS = 70
INDOOR_MAX = 1400


LOG_FILE = ROOT / "egitim" / "egitim_log.txt"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


# --------------------------------------------------------------------------- indirme
def _hf():
    from huggingface_hub import HfApi, hf_hub_download
    return HfApi(), hf_hub_download


def download_trashnet() -> Path:
    dst = RAW / "trashnet"
    if (dst / ".tamam").exists():
        return dst
    _, dl = _hf()
    log("TrashNet indiriliyor (~43 MB)...")
    zp = dl("garythung/trashnet", "dataset-resized.zip", repo_type="dataset", cache_dir=str(RAW / "_hf"))
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            p = Path(n)
            if p.suffix.lower() in IMG_EXT and "__MACOSX" not in n and len(p.parts) >= 2:
                cls = p.parts[-2].lower()
                if cls in TRASHNET_MAP:
                    (dst / cls).mkdir(exist_ok=True)
                    (dst / cls / p.name).write_bytes(z.read(n))
    (dst / ".tamam").write_text("ok")
    return dst


def download_realwaste() -> Path:
    dst = RAW / "realwaste"
    if (dst / ".tamam").exists():
        return dst
    api, dl = _hf()
    log("RealWaste dosya listesi alınıyor...")
    files = [f for f in api.list_repo_files("shahzaibvohra/realwaste", repo_type="dataset")
             if Path(f).suffix.lower() in IMG_EXT]
    by_cls: Dict[str, List[str]] = defaultdict(list)
    for f in files:
        name = Path(f).name
        cls = Path(f).parent.name if "/" in f else name.rsplit("_", 1)[0]
        if cls in REALWASTE_MAP:
            by_cls[cls].append(f)
    want: List[str] = []
    rng = random.Random(0)
    for cls, fl in by_cls.items():
        fl = sorted(fl)
        cap = REALWASTE_CAP.get(REALWASTE_MAP[cls])
        if cap and len(fl) > cap:
            fl = rng.sample(fl, cap)
        want.extend(fl)
    log(f"RealWaste: {len(want)} görüntü indirilecek (~{len(want) * 0.14:.0f} MB)...")
    from huggingface_hub import snapshot_download
    snap = snapshot_download("shahzaibvohra/realwaste", repo_type="dataset", allow_patterns=want,
                             cache_dir=str(RAW / "_hf"), max_workers=8)
    for f in want:
        src = Path(snap) / f
        if src.exists():
            name = Path(f).name
            cls = Path(f).parent.name if "/" in f else name.rsplit("_", 1)[0]
            (dst / cls).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst / cls / name)
    (dst / ".tamam").write_text("ok")
    return dst


def download_hagrid() -> Path:
    dst = RAW / "hagrid"
    if (dst / ".tamam").exists():
        return dst
    api, dl = _hf()
    repo = "neilrigaud/hagrid-subset"
    dst.mkdir(parents=True, exist_ok=True)
    for cls in HAGRID_CLASSES:
        try:
            entries = api.list_repo_tree(repo, path_in_repo=f"data/train/{cls}", repo_type="dataset")
            names = sorted(e.path for e in entries if hasattr(e, "size"))
        except Exception as exc:
            log(f"  HaGRID {cls} listelenemedi: {exc}")
            continue
        imgs = [n for n in names if Path(n).suffix.lower() in IMG_EXT]
        pq = [n for n in names if n.endswith(".parquet")]
        got = 0
        if imgs:
            for n in random.Random(1).sample(imgs, min(HAGRID_PER_CLASS, len(imgs))):
                try:
                    p = dl(repo, n, repo_type="dataset", cache_dir=str(RAW / "_hf"))
                    _save_small(Path(p).read_bytes(), dst / f"{cls}_{Path(n).stem}.jpg", 640)
                    got += 1
                except Exception as exc:
                    log(f"  {n}: {exc}")
        elif pq:
            got += _parquet_images(dl(repo, pq[0], repo_type="dataset", cache_dir=str(RAW / "_hf")),
                                   dst, f"{cls}_", HAGRID_PER_CLASS, 640)
        log(f"  HaGRID {cls}: {got} görüntü")
    (dst / ".tamam").write_text("ok")
    return dst


def download_indoor() -> Path:
    dst = RAW / "icmekan"
    if (dst / ".tamam").exists():
        return dst
    api, dl = _hf()
    repo = "keremberke/indoor-scene-classification"
    dst.mkdir(parents=True, exist_ok=True)
    log("İç mekan sahneleri indiriliyor (~330 MB)...")
    files = api.list_repo_files(repo, repo_type="dataset", revision="refs/convert/parquet")
    pq = sorted(f for f in files if f.endswith(".parquet") and "/train/" in f)
    got = 0
    for f in pq:
        p = dl(repo, f, repo_type="dataset", revision="refs/convert/parquet", cache_dir=str(RAW / "_hf"))
        got += _parquet_images(p, dst, "ic_", INDOOR_MAX - got, 640)
        if got >= INDOOR_MAX:
            break
    log(f"  İç mekan: {got} görüntü")
    (dst / ".tamam").write_text("ok")
    return dst


def _save_small(data: bytes, path: Path, max_side: int) -> bool:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return False
    h, w = arr.shape[:2]
    s = max_side / float(max(h, w))
    if s < 1:
        arr = cv2.resize(arr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(path))
    return True


def _parquet_images(pq_path: str, dst: Path, prefix: str, limit: int, max_side: int) -> int:
    if limit <= 0:
        return 0
    import pyarrow.parquet as pqm
    pf = pqm.ParquetFile(pq_path)
    col = next((n for n in pf.schema_arrow.names if n.lower() in ("image", "img")), None)
    if col is None:
        return 0
    n = 0
    rng = random.Random(2)
    for batch in pf.iter_batches(columns=[col], batch_size=64):
        for item in batch.column(0).to_pylist():
            if n >= limit:
                return n
            if rng.random() > 0.35:  # dosyanın tamamına yayılarak örnekle
                continue
            data = item.get("bytes") if isinstance(item, dict) else item
            if data and _save_small(data, dst / f"{prefix}{n:05d}.jpg", max_side):
                n += 1
    return n


# --------------------------------------------------------------------------- örnek listesi
def imread(path) -> np.ndarray:
    arr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return arr


def prep_copy(src: Path, tag: str, max_side: int = 320) -> Path:
    """Görüntüyü küçültüp hazır klasöre önbellekler (eğitim hızlanır)."""
    dst = PREP / tag / (src.parent.name + "__" + src.stem + ".jpg")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = imread(src)
        if img is None:
            return None
        h, w = img.shape[:2]
        s = max_side / float(max(h, w))
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(str(dst))
    return dst


def collect(sources: Dict[str, Path]) -> Tuple[List[dict], List[Path]]:
    """samples: {path, label, kind}  kind: white (beyaz fon, birleştirilebilir) | photo | scene | site
    backgrounds: sahne görüntüleri (birleştirme için zemin)"""
    samples: List[dict] = []
    backgrounds: List[Path] = []
    if "trashnet" in sources:
        for cls_dir in sorted(p for p in sources["trashnet"].iterdir() if p.is_dir()):
            for f in sorted(cls_dir.iterdir()):
                if f.suffix.lower() in IMG_EXT:
                    p = prep_copy(f, "trashnet")
                    if p:
                        samples.append({"path": p, "label": TRASHNET_MAP[cls_dir.name], "kind": "white"})
    if "realwaste" in sources:
        for cls_dir in sorted(p for p in sources["realwaste"].iterdir() if p.is_dir()):
            if cls_dir.name not in REALWASTE_MAP:
                continue
            for f in sorted(cls_dir.iterdir()):
                if f.suffix.lower() in IMG_EXT:
                    p = prep_copy(f, "realwaste")
                    if p:
                        samples.append({"path": p, "label": REALWASTE_MAP[cls_dir.name], "kind": "photo"})
    for key in ("hagrid", "icmekan"):
        if key in sources:
            for f in sorted(sources[key].iterdir()):
                if f.suffix.lower() in IMG_EXT:
                    samples.append({"path": f, "label": "atik_degil", "kind": "scene"})
                    backgrounds.append(f)
    # Saha verisi
    if SITE.exists():
        for cls_dir in sorted(p for p in SITE.iterdir() if p.is_dir()):
            label = "atik_degil" if cls_dir.name.startswith("atik_degil") else cls_dir.name
            if label not in CLASSES:
                continue
            for f in sorted(cls_dir.rglob("*")):
                if f.suffix.lower() in IMG_EXT:
                    samples.append({"path": f, "label": label, "kind": "site"})
                    if cls_dir.name == "atik_degil_otomatik":
                        backgrounds.append(f)
    return samples, backgrounds


# --------------------------------------------------------------------------- artırma
def _object_mask(img: np.ndarray) -> np.ndarray:
    """TrashNet beyaz/gri fonlu: kenar renginden farklı pikselleri nesne say."""
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[:4].reshape(-1, 3), lab[-4:].reshape(-1, 3),
                             lab[:, :4].reshape(-1, 3), lab[:, -4:].reshape(-1, 3)])
    ref = np.median(border, axis=0)
    d = np.linalg.norm(lab - ref, axis=2)
    m = (d > 22).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = np.where(lbl == biggest, 255, 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m, cnts, -1, 255, thickness=cv2.FILLED)
    return cv2.GaussianBlur(m, (5, 5), 0)


def _random_crop(img: np.ndarray, rng: random.Random, lo: float, hi: float) -> np.ndarray:
    h, w = img.shape[:2]
    s = rng.uniform(lo, hi)
    ch = max(16, int(h * s * rng.uniform(0.8, 1.25)))
    cw = max(16, int(w * s * rng.uniform(0.8, 1.25)))
    ch, cw = min(ch, h), min(cw, w)
    y = rng.randint(0, h - ch)
    x = rng.randint(0, w - cw)
    return img[y : y + ch, x : x + cw]


def composite(obj: np.ndarray, bg: np.ndarray, rng: random.Random) -> np.ndarray:
    m = _object_mask(obj)
    frac = (m > 127).mean()
    if frac < 0.04 or frac > 0.92:
        return obj
    ys, xs = np.where(m > 127)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    obj, m = obj[y1:y2, x1:x2], m[y1:y2, x1:x2]
    bgc = _random_crop(bg, rng, 0.25, 0.7)
    oh, ow = obj.shape[:2]
    # Nesne, kırpmanın %45-80'ini kaplasın (uygulamadaki sıkı kırpmaya benzer)
    # 21.12: uzaktaki küçük nesnede uygulama kırpması nesneden çok daha geniş (nesne %30'a iner)
    target = rng.uniform(0.3, 0.85)
    side = int(max(oh, ow) / target)
    bgc = cv2.resize(bgc, (side, side), interpolation=cv2.INTER_LINEAR)
    # Nesnenin rengini zemine biraz uydur (ışık farkı)
    obj = np.clip(obj.astype(np.float32) * rng.uniform(0.7, 1.05), 0, 255)
    y0 = rng.randint(0, side - oh)
    x0 = rng.randint(0, side - ow)
    a = (m.astype(np.float32) / 255.0)[..., None]
    roi = bgc[y0 : y0 + oh, x0 : x0 + ow].astype(np.float32)
    # Basit gölge
    if rng.random() < 0.5:
        sh = cv2.GaussianBlur(a, (0, 0), 6)
        if sh.ndim == 2:
            sh = sh[..., None]
        roi = roi * (1 - 0.35 * sh)
    bgc[y0 : y0 + oh, x0 : x0 + ow] = (obj * a + roi * (1 - a)).astype(np.uint8)
    return bgc


def photometric(img: np.ndarray, rng: random.Random) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
    hsv[..., 1] *= rng.uniform(0.6, 1.3)
    hsv[..., 2] = hsv[..., 2] * rng.uniform(0.6, 1.3) + rng.uniform(-20, 20)
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    r = rng.random()
    if r < 0.55:
        # Uzak / küçük nesne: düşük çözünürlüğe indirip geri büyüt (duvardaki 4MP kamera)
        h, w = img.shape[:2]
        side = rng.randint(12, 100)
        s = side / float(max(h, w))
        if s < 1:
            small = cv2.resize(img, (max(4, int(w * s)), max(4, int(h * s))), interpolation=cv2.INTER_AREA)
            img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    elif r < 0.68:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.6))
    if rng.random() < 0.3:
        q = rng.randint(35, 80)
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    if rng.random() < 0.25:
        noise = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(2, 8), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def geometric(img: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    if rng.random() < 0.5:
        img = cv2.flip(img, 0)  # yukarıdan bakan kamera: yön yok
    if rng.random() < 0.5:
        img = np.ascontiguousarray(np.rot90(img, rng.randint(1, 3)))
    return img


# --------------------------------------------------------------------------- veri kümesi
class WasteDataset:
    def __init__(self, samples, backgrounds, train: bool, seed: int = 0):
        self.samples = samples
        self.backgrounds = backgrounds
        self.train = train
        self.seed = seed
        self.label_idx = {c: i for i, c in enumerate(CLASSES)}
        self._bg_cache: Dict[int, np.ndarray] = {}

    def __len__(self):
        return len(self.samples)

    def _bg(self, rng):
        i = rng.randrange(len(self.backgrounds))
        if i not in self._bg_cache:
            if len(self._bg_cache) > 400:
                self._bg_cache.clear()
            self._bg_cache[i] = imread(self.backgrounds[i])
        return self._bg_cache[i]

    def __getitem__(self, idx):
        import torch
        s = self.samples[idx]
        rng = random.Random() if self.train else random.Random(self.seed * 100003 + idx)
        img = imread(s["path"])
        if img is None:
            img = np.full((64, 64, 3), 128, np.uint8)
        kind = s["kind"]
        if kind == "scene":
            img = _random_crop(img, rng, 0.12, 0.55)
        elif self.train:
            if kind == "white" and self.backgrounds and rng.random() < 0.7:
                bg = self._bg(rng)
                if bg is not None:
                    img = composite(img, bg, rng)
            elif kind in ("photo", "site") and rng.random() < 0.5:
                img = _random_crop(img, rng, 0.7, 1.0)
        if self.train:
            img = photometric(geometric(img, rng), rng)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = to_tensor(letterbox_rgb(rgb, IMG_SIZE))
        return x, self.label_idx[s["label"]]


def split(samples, val_frac=0.12, seed=0):
    rng = random.Random(seed)
    by = defaultdict(list)
    for s in samples:
        by[(s["label"], s["kind"])].append(s)
    tr, va = [], []
    for key, lst in sorted(by.items(), key=lambda kv: str(kv[0])):
        lst = sorted(lst, key=lambda s: str(s["path"]))
        rng.shuffle(lst)
        k = int(round(len(lst) * val_frac)) if len(lst) >= 8 else 0
        va.extend(lst[:k])
        tr.extend(lst[k:])
    return tr, va


# --------------------------------------------------------------------------- eğitim
def evaluate(model, loader, device):
    import torch
    n = len(CLASSES)
    cm = np.zeros((n, n), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            p = model(x.to(device)).argmax(1).cpu().numpy()
            for t, q in zip(y.numpy(), p):
                cm[t, q] += 1
    acc = cm.trace() / max(1, cm.sum())
    per = {CLASSES[i]: float(cm[i, i] / max(1, cm[i].sum())) for i in range(n)}
    return float(acc), per, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=0, help="0 = otomatik (GPU 12, CPU 7)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epoch-size", type=int, default=0, help="her turda görülen örnek sayısı (0=otomatik)")
    ap.add_argument("--sadece-indir", action="store_true")
    ap.add_argument("--indirme-yok", action="store_true", help="internete çıkma, eldeki veriyle eğit")
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--cikti", type=str, default="", help="model klasörü (boş = data/models/ozel_atik)")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    global OUT
    if args.cikti:
        OUT = Path(args.cikti)

    t_start = time.time()
    sources: Dict[str, Path] = {}
    steps = [("trashnet", download_trashnet), ("realwaste", download_realwaste),
             ("hagrid", download_hagrid), ("icmekan", download_indoor)]
    for name, fn in steps:
        d = RAW / name
        if args.indirme_yok:
            if d.exists() and any(d.iterdir()):
                sources[name] = d
            continue
        try:
            sources[name] = fn()
        except Exception as exc:
            log(f"UYARI: {name} indirilemedi, onsuz devam: {exc}")
            if d.exists() and any(d.iterdir()):
                sources[name] = d
    if args.sadece_indir:
        log("İndirme tamam.")
        return

    log("Görüntüler hazırlanıyor (ilk seferde birkaç dakika sürer)...")
    samples, backgrounds = collect(sources)
    cnt = Counter(s["label"] for s in samples)
    log("Sınıf dağılımı: " + ", ".join(f"{c}={cnt.get(c, 0)}" for c in CLASSES))
    missing = [c for c in CLASSES if cnt.get(c, 0) == 0]
    if missing:
        log(f"HATA: şu sınıflar için hiç veri yok: {missing}")
        sys.exit(2)

    train_s, val_s = split(samples)
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    if not cuda:
        torch.set_num_threads(max(1, os.cpu_count() or 4))
    epochs = args.epochs or (12 if cuda else 7)
    epoch_size = args.epoch_size or (len(train_s) if cuda else min(len(train_s), 5000))
    workers = args.workers if args.workers >= 0 else (0 if os.name == "nt" else 2)

    # Sınıf dengesi + saha verisine 4 kat ağırlık
    tcnt = Counter(s["label"] for s in train_s)
    weights = [(1.0 / tcnt[s["label"]]) * (4.0 if s["kind"] == "site" else 1.0) for s in train_s]
    sampler = WeightedRandomSampler(weights, num_samples=epoch_size, replacement=True)
    train_dl = DataLoader(WasteDataset(train_s, backgrounds, True), batch_size=args.batch,
                          sampler=sampler, num_workers=workers)
    val_dl = DataLoader(WasteDataset(val_s, backgrounds, False), batch_size=64, num_workers=workers)

    log(f"Cihaz: {device} | eğitim {len(train_s)} / doğrulama {len(val_s)} örnek | {epochs} tur x {epoch_size}")
    model = build_model(len(CLASSES), pretrained=True).to(device)

    # CPU'da hız için ilk blokları dondur
    freeze_upto = 0 if cuda else 3
    for i, blk in enumerate(model.features):
        if i < freeze_upto:
            for p in blk.parameters():
                p.requires_grad = False
    head = list(model.classifier.parameters())
    body = [p for n, p in model.features.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": 4e-4}, {"params": head, "lr": 2e-3}], weight_decay=1e-4)
    total_steps = epochs * math.ceil(epoch_size / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[4e-4, 2e-3], total_steps=total_steps, pct_start=0.15)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    OUT.mkdir(parents=True, exist_ok=True)
    best = -1.0
    best_info = {}
    for ep in range(1, epochs + 1):
        model.train()
        for i, blk in enumerate(model.features):
            if i < freeze_upto:
                blk.eval()  # donmuş BatchNorm istatistikleri sabit kalsın
        t0 = time.time()
        run_loss, seen = 0.0, 0
        for bi, (x, y) in enumerate(train_dl):
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += loss.item() * len(y)
            seen += len(y)
            if bi % 20 == 0:
                el = time.time() - t0
                eta = el / max(1, seen) * (epoch_size - seen)
                log(f"  tur {ep}/{epochs}  {seen}/{epoch_size}  kayıp {run_loss / seen:.3f}  (tur bitimine ~{eta / 60:.1f} dk)")
        acc, per, cm = evaluate(model, val_dl, device)
        log(f"Tur {ep}: doğrulama doğruluğu %{acc * 100:.1f} | " +
            " ".join(f"{k}:%{v * 100:.0f}" for k, v in per.items()) + f" | {(time.time() - t0) / 60:.1f} dk")
        if acc > best:
            best = acc
            torch.save(model.state_dict(), str(OUT / "model_yeni.pt"))
            best_info = {"epoch": ep, "val_acc": acc, "per_class": per, "confusion": cm.tolist()}

    # Eski modeli yedekle, yenisini yerleştir
    if (OUT / "model.pt").exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        shutil.copyfile(OUT / "model.pt", OUT / f"model_yedek_{stamp}.pt")
    os.replace(OUT / "model_yeni.pt", OUT / "model.pt")
    meta = {
        "classes": CLASSES, "img_size": IMG_SIZE, "arch": "efficientnet_b0",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": device, "epochs": epochs,
        "train_count": len(train_s), "val_count": len(val_s),
        "class_counts": dict(cnt), "site_samples": sum(1 for s in samples if s["kind"] == "site"),
        **best_info,
        "datasets": {
            "TrashNet (garythung/trashnet)": "MIT",
            "RealWaste (shahzaibvohra/realwaste)": "CC BY 4.0 - Single, Wu, et al. 2023",
            "HaGRID subset (neilrigaud/hagrid-subset)": "MIT (HF); original HaGRID CC BY-SA 4.0",
            "Indoor scenes (keremberke/indoor-scene-classification)": "MIT",
        },
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"Özel atık modeli eğitim raporu ({meta['trained_at']})",
             f"En iyi tur: {best_info.get('epoch')}  doğrulama doğruluğu: %{best * 100:.1f}",
             "Sınıf bazında doğruluk:"]
    lines += [f"  {k:12s} %{v * 100:.1f}" for k, v in best_info.get("per_class", {}).items()]
    lines.append("Karışıklık matrisi (satır=gerçek, sütun=tahmin): " + " ".join(CLASSES))
    for c, row in zip(CLASSES, best_info.get("confusion", [])):
        lines.append(f"  {c:12s} " + " ".join(f"{v:5d}" for v in row))
    lines.append(f"Toplam süre: {(time.time() - t_start) / 60:.1f} dk")
    (OUT / "rapor.txt").write_text("\n".join(lines), encoding="utf-8")
    log("\n".join(lines))
    log(f"Model kaydedildi: {OUT / 'model.pt'}  -> Uygulamayı yeniden başlatın.")


if __name__ == "__main__":
    main()
