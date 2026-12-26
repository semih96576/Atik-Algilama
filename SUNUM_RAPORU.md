# Akıllı Atık Kategori Algılama Sistemi — Sunum Raporu

> [!IMPORTANT]
> **Proje Özeti:** Dahua PoE IP kamera (2MP/4MP) veya PC kamerası üzerinden belirlenen zemin alanına (ROI) bırakılan her yeni cismi anlık olarak algılayan, birincil malzemesine göre **4 geri dönüşüm kategorisine (Metal, Cam, Kağıt / Karton, Plastik)** yüksek doğrulukla ayıran, aynı cismi asla çift saymayan, kategorisini sesli bildiren ve her tespiti **tarih, saat, gün ve yakın çekim ekiyle otomatik fotoğraflayan** yerli yapay zeka yazılımı.

---

## 1. Amaç ve Çözülen Problem

Geleneksel atık tanıma sistemleri sınırlı veri setlerini ezberlediği için gerçek ortamda şu sorunlarla karşılaşır:
- Renkli cam bardakların plastik, parlak deodorant/şampuan kutularının metal sanılması,
- Desenli halı/zeminlerde gölge ve ışık değişimlerinin yanlış alarm üretmesi,
- Kamera görüşüne giren el, kol veya sandalye kenarının atık sayılması,
- Aynı cismin yerde durduğu sürece defalarca sayılması.

Bu sistem, **hibrit görüntü işleme + 4-bit GPU Görsel-Dil Modeli (VLM) + evrensel nesne/el dedektörü** mimarisiyle bu sorunların tamamını tamamen **yerel ve çevrimdışı** (internet gerektirmeden) çözer.

---

## 2. Sistem Mimarisi

```mermaid
flowchart LR
    A["Dahua PoE IP Kamera\n1920x1080 @ 25 FPS"] --> B["Hibrit Zemin Dedektörü\nRGB + LAB Renk + NCC Doku\nGölge Baskılama"]
    A --> C["YOLOE + YOLOv8s GPU\nEl/Kol/Sandalye Maskesi\nŞeffaf Cisim Kurtarma"]
    C --> B
    B --> D["Sabitleme ve Tekil Takip\nEl çekilince onaylanır"]
    D --> E["Qwen3-VL-4B GPU 4-bit\nEvrensel Malzeme Karar Motoru\nDoğal Ham Görüntü"]
    E --> F["4 Kategori Çıktısı\nMetal / Cam / Kağıt / Plastik"]
    F --> G["Web Arayüzü + Sesli Okuma"]
    F --> H["Tarih/Saat Damgalı HD Fotoğraf\nCSV + ZIP Rapor"]
```

### Temel Yapay Zeka Bileşenleri
| Bileşen | Görev | Öne Çıkan Özellik |
| :--- | :--- | :--- |
| **Qwen3-VL-4B-Instruct (4-bit CUDA)** | Birincil cisim & malzeme sınıflandırması | Dünya bilgisi + OCR ile yeni/temiz/karmaşık tüm gerçek cisimleri tanır; sınırda durumlarda **ÖNCE/SONRA** boş zemin karşılaştırması yapar. |
| **YOLOE-11s-seg-pf (4585+ sınıf)** | El/kol maskeleme & şeffaf cisim kurtarma | Sabit zemin desenlerini baştan eler; düz zemindeki soluk cam/plastik cisimleri kaçırmaz. |
| **YOLOv8s (CUDA)** | İnsan & mobilya (sandalye) koruması | ROI kenarına değen sandalye ve oturan kişi hareketlerinden kaynaklı yanlış alarmları engeller. |
| **Hibrit Zemin Dedektörü** | Anlık değişiklik ve gölge baskılama | RGB + LAB chroma + yerel NCC doku bozulması ile desenli halıda beyaz kağıt ve şeffaf camı yakalar; gölgeleri kutudan ayıklar. |

---

## 3. Geri Dönüşüm Kategorileri

| Kategori | Kutu | Örnek Cisimler |
| :--- | :--- | :--- |
| **Metal** | Gri Kutu | Alüminyum içecek kutusu, teneke/konserve, sprey kutusu, folyo, metal kapak, çatal/kaşık/anahtar |
| **Cam** | Yeşil Kutu | Renksiz veya renkli cam bardak (çay bardağı, Coca-Cola bardağı), cam şişe, kavanoz, parfüm şişesi |
| **Kağıt / Karton** | Mavi Kutu | Baskılı ürün/kargo kutuları, oluklu mukavva, süt/meyve suyu kartonu (Tetra Pak), kağıt, fiş, peçete, defter |
| **Plastik** | Sarı Kutu | PET su/içecek şişesi, deodorant/şampuan kutusu, poşet, cips/çikolata ambalajı, gözlük çerçevesi, kalem, kapak |

> [!TIP]
> **Akıllı Eleme:** Boş zemin/halı dokusu, gölge, ışık değişimi, insan eli/kolu, sandalye/mobilya ve kişisel elektronikler (telefon, kumanda, saat) **Atık Değil** olarak elenir; sayaçlara eklenmez ve sesli okunmaz.

---

## 4. Kanıtlı Fotoğraflama ve Raporlama

Her yeni tespit anında sistem otomatik olarak:
1. **Tarih & Saat Damgalı HD Fotoğraf** kaydeder (`data/fotograflar/YYYY-AA-GG/`):
   - Tam sahne üzerinde renkli cisim çerçevesi ve kategori etiketi,
   - Köşede otomatik **Yakın Çekim (PiP)** penceresi,
   - Alt şeritte **Tespit No, Kategori, Geri Dönüşüm Kutusu, Güven (%), Tarih + Gün, Saniyeli Saat ve Kamera Çözünürlüğü**.
2. **Web Arayüzünden Tek Tıkla Erişim**: Geçmiş listesinden herhangi bir kayda tıklanarak damgalı tam fotoğraf açılabilir; **📷 Fotoğraflar** butonuyla tüm fotoğraflar ZIP, **⬇ CSV** butonuyla Excel uyumlu tablo olarak indirilebilir.
3. **Sesli Bildirim**: Yalnızca atık kategorisini Türkçe olarak 1 kez sesli okur; cisim yerde kaldığı sürece tekrar etmez.

---

## 5. Teknik Performans ve Doğrulama Sonuçları

| Ölçüt | Sonuç |
| :--- | :--- |
| **Kamera Akışı** | Dahua PoE IP Kamera — **1920×1080 Full HD @ 24.9 FPS** |
| **Donanım & VRAM** | NVIDIA GeForce RTX 4050 (6 GB) — **~3.8 GB VRAM** kullanımı (2.1 GB boş pay) |
| **Sınıflandırma Hızı** | **~1.0 – 1.5 saniye / cisim** (boş zeminde GPU uyku modunda %0 yük) |
| **Sabit Kamera Kayması** | **0.0 px** (medyan doğrulamalı hizalama koruması) |
| **Gerçek Kamera Örnekleri** | **6 / 6 (%100)** (renkli cam bardak, karton kutu, deodorant, gözlük, boş halı/gölge) |
| **Boş Zemin / Halı Yanlış Alarmı** | **0 / 16 (%0 yanlış alarm)** |
| **Zorlu Saha & Canlı Dahua Testleri** | **12 / 12 PASS** (sandalye kayması, beyaz kağıt, şeffaf cam, gölge, el/kol, art arda bırakma) |
| **Çalışma Modu** | %100 Yerel ve Çevrimdışı (CPU-only bilgisayarlarda otomatik yedek mod) |

---

## 6. 3 Adımda Kullanım

1. **Kamerayı Başlatın:** Uygulamayı açıp sağ panelden **IP Kamera**, **DroidCam (Telefon)** veya **PC Kamerası** bağlantısını başlatın.
2. **Zemini Çizin:** **⬚ 1. Zemini Çiz** ile atık bırakılacak alanı seçin.
3. **Algılamayı Başlatın:** Zemin boşken **▶ 2. Algılamayı Başlat** düğmesine basın; bırakılan her yeni cisim otomatik sınıflandırılır, sesli bildirilir ve tarih-saat damgalı fotoğrafı arşivlenir.
