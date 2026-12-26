# Akıllı Atık Kategori Algılama Sistemi

**IP Kamera (Dahua PoE RTSP)**, **Telefon Kamerası (DroidCam Wi-Fi / USB)** veya **PC Kamerası** üzerinden seçilen zemin bölgesine (ROI) yeni bırakılan atıkları anlık olarak algılayan, **4 geri dönüşüm kategorisine (Metal, Cam, Kağıt / Karton, Plastik)** yüksek doğrulukla ayıran, aynı cismi asla çift saymayan, kategorisini Türkçe sesli bildiren ve her tespiti **tarih, saat, gün ve yakın çekim ekiyle otomatik fotoğraflayan** yerel yapay zeka uygulaması.

## Öne Çıkan Özellikler
- **3 Kamera Kaynağı Tek Arayüzde:**
  - **IP Kamera (Dahua PoE / RTSP):** Ana akış (1080p/1440p) ve düşük gecikmeli RTSP bağlantısı.
  - **DroidCam (Telefon):** Sıfır gecikmeli saf Python MJPEG akış okuyucusu, otomatik 1080p/720p seçimi ve `0° / 90° / 180° / 270°` döndürme.
  - **PC Kamerası:** Otomatik 720p HD açılış, pozlama (AE) ısınması ve anlık kopmalarda otomatik yeniden bağlanma.
- **Evrensel GPU Yapay Zeka Mimarisi (Tamamen Yerel & Çevrimdışı):**
  - **Qwen3-VL-4B-Instruct (4-bit CUDA):** Gerçek dünya cisimlerini (renkli cam bardak, baskılı karton kutu, deodorant, gözlük, folyo vb.) birincil malzemesine göre kesin sınıflandırır; sınırda durumlarda **ÖNCE/SONRA** boş zemin karşılaştırması yapar.
  - **YOLOE-11s-seg-pf (4585+ sınıf):** Anlık el/kol/parmak maskeleme ve şeffaf cam / düşük kontrastlı cisim kurtarma.
  - **YOLOv8s:** İnsan ve sandalye/mobilya koruması.
  - **CPU Yedek Modu:** CUDA GPU olmayan bilgisayarlarda otomatik olarak klasik topluluk motoruna geçer.
- **Hibrit Zemin Dedektörü & Sıfır Çift Sayım (`drop_detector.py`):**
  - RGB farkı + LAB renk (chroma) farkı + yerel yapısal/doku bozulması (NCC) ve piksel bazlı gölge baskılama.
  - Kamera titreme telafisi, pozlama/beyaz dengesi uyumu ve şeffaf cam dahil kalıcı tekil cisim kilidi (aynı cisim yerinden kaldırılana kadar asla ikinci kez sayılmaz).
- **Kanıtlı Fotoğraflama ve Raporlama:**
  - Her tespitte tarih, gün, saniyeli saat, kategori, güven oranı ve yakın çekim (PiP) içeren HD fotoğraf (`data/fotograflar/YYYY-AA-GG/`).
  - Tek tıkla **📷 Fotoğraflar (ZIP)** ve **⬇ CSV** dışa aktarma.

## Kurulum

### 1. Gereksinimler
- Python 3.10 veya 3.11 (64-bit)
- Önerilen: NVIDIA RTX GPU (en az 6 GB VRAM, CUDA 12.4) — CPU-only modda da çalışır.

### 2. Bağımlılıkları Yükleyin
```bash
# NVIDIA GPU (CUDA 12.4) için önce PyTorch CUDA sürümünü kurun:
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124

# Ardından diğer paketleri yükleyin:
pip install -r requirements.txt
```

### 3. Yapay Zeka Modelleri
Büyük model dosyaları (~3,8 GB) GitHub boyut sınırından dolayı depoya dahil edilmemiştir. İlk çalıştırmada indirilir veya `data/models/` altına yerleştirilir:
- **VLM:** `unsloth/Qwen3-VL-4B-Instruct-bnb-4bit` → `data/models/hf_cache/`
- **YOLOE:** `yoloe-11s-seg-pf.pt` → `data/models/yoloe-11s-seg-pf.pt`
- **YOLOv8s:** `yolov8s.pt` → `data/models/yolov8s.pt`

### 4. İsteğe Bağlı Kamera Ayarları (`.env`)
IP kamera bilgilerinizi her seferinde yazmamak için `.env.example` dosyasını `.env` olarak kopyalayıp kendi bilgilerinizi girebilirsiniz (`.env` dosyası `.gitignore` ile gizlidir):
```env
DAHUA_IP=192.168.1.108
DAHUA_PORT=554
DAHUA_USER=admin
DAHUA_PASSWORD=sifreniz
```

## Çalıştırma
```bash
python app.py
```
Tarayıcıda **http://127.0.0.1:5000** adresini açın:
1. Sağ panelden **IP Kamera**, **📱 DroidCam** veya **PC Kamerası** bağlantısını başlatın.
2. **⬚ 1. Zemini Çiz** ile atık bırakılacak alanı fare ile seçin.
3. Zemin boşken **▶ 2. Algılamayı Başlat** butonuna basın.

## Proje Yapısı
- `app.py` — Flask web sunucusu, MJPEG canlı yayın ve REST API
- `camera.py` — Dahua RTSP, DroidCam sıfır gecikmeli MJPEG ve PC kamerası yöneticisi
- `detector.py` — Çoklu model yapay zeka orkestratörü, tekil cisim takibi ve tarih/saat damgalı fotoğraflama
- `drop_detector.py` — Üçlü sinyalli (RGB + LAB + NCC) zemin farkı, gölge baskılama ve titreme telafisi
- `vlm_classifier.py` — 4-bit yerel Qwen3-VL-4B evrensel malzeme sınıflandırıcısı
- `config.py` — Kategori, eşik ve ortam yapılandırması
- `templates/` & `static/` — Canlı izleme ve yönetim arayüzü
- `egitim/` — İsteğe bağlı özel saha sınıflandırıcı eğitim betikleri
- `SUNUM_RAPORU.md` — Proje sunum ve performans raporu
