"""
Dahua PoE IP Kamera (RTSP), DroidCam Telefon Kamerası (Wi-Fi MJPEG / USB Sanal Kamera)
ve PC Kamerası (Webcam) Yöneticisi
--------------------------------------------------------------------------------------
- Her akış kendi yerel stop_event ve session_id'siyle yönetilir (kilitlenme/deadlock olmaz).
- DroidCam Wi-Fi için sıfır gecikmeli saf Python MJPEG akış okuyucusu (OpenCV/FFmpeg tampon
  birikmesi ve akış kopması sorunlarını tamamen ortadan kaldırır; gerekirse FFmpeg yedeği).
- DroidCam çözünürlük otomatik seçimi (1080p -> 720p -> /video) ve 0°/90°/180°/270° döndürme.
- DroidCam USB / PC İstemcisi dahil tüm Windows kameralarını tarama ve güvenli açma.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Tuple, Union
from urllib.parse import quote

import cv2
import numpy as np


def build_dahua_rtsp_url(
    ip: str,
    username: str = "admin",
    password: str = "",
    port: int = 554,
    channel: int = 1,
    subtype: int = 0,
) -> str:
    """
    Dahua DH-IPC-HFW1230TC1-SA için standart RTSP URL oluşturur.
    subtype=0 -> Ana Akış (1920x1080 2MP / 2560x1440 4MP)
    subtype=1 -> Alt Akış (Düşük gecikme)
    """
    ip_clean = ip.strip()
    user_enc = quote(username.strip(), safe="")
    pass_enc = quote(password, safe="")
    auth = f"{user_enc}:{pass_enc}@" if user_enc else ""
    return f"rtsp://{auth}{ip_clean}:{int(port)}/cam/realmonitor?channel={int(channel)}&subtype={int(subtype)}"


def build_droidcam_candidates(
    ip_or_url: str,
    port: int = 4747,
    quality: str = "auto",
) -> List[str]:
    """
    Kullanıcı ister sadece IP (192.168.1.50), ister IP:port, ister tam http://... URL'si
    girsin; DroidCam için denenmesi gereken en kaliteli MJPEG adreslerini sırayla üretir.
    """
    raw = (ip_or_url or "").strip()
    if not raw:
        return []

    if raw.lower().startswith(("http://", "https://")):
        # Kullanıcı tam yol verdiyse (ör. /video veya /mjpegfeed) önce onu dene
        tail = raw.split("://", 1)[1]
        if "/" in tail and not tail.endswith("/"):
            return [raw]
        base = raw.rstrip("/")
    else:
        host = raw.rstrip("/")
        if ":" in host and not host.startswith("["):
            base = f"http://{host}"
        else:
            base = f"http://{host}:{int(port)}"

    q = (quality or "auto").strip().lower()
    if q == "1080p":
        paths = ["/mjpegfeed?1920x1080", "/mjpegfeed?1280x720", "/video"]
    elif q == "720p":
        paths = ["/mjpegfeed?1280x720", "/video"]
    elif q in ("standard", "480p", "video"):
        paths = ["/video", "/mjpegfeed?640x480"]
    else:  # auto: en yüksek desteklenen çözünürlükten başla
        paths = ["/mjpegfeed?1920x1080", "/mjpegfeed?1280x720", "/video"]

    return [base + p for p in paths]


def mask_rtsp_url(url: str) -> str:
    if "://" in url and "@" in url:
        scheme, rest = url.split("://", 1)
        creds, host = rest.rsplit("@", 1)
        if ":" in creds:
            user = creds.split(":", 1)[0]
            return f"{scheme}://{user}:****@{host}"
    return url


def _apply_rotation(frame: np.ndarray, degrees: int) -> np.ndarray:
    d = int(degrees) % 360
    if d == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if d == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


class _MjpegStreamReader:
    """
    DroidCam / IP Webcam HTTP MJPEG akışları için sıfır gecikmeli saf Python okuyucu.
    - OpenCV/FFmpeg'in tampon biriktirme (1-3 sn gecikme) ve başlık uyumsuzluğu sorunlarını çözer.
    - Aynı tamponda birden fazla kare biriktiyse eski kareleri atıp her zaman EN GÜNCEL kareyi çözer.
    """

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self._url = url
        self._timeout = timeout
        self._resp = None
        self._buf = bytearray()
        self._opened = False
        self._open()

    def _open(self) -> None:
        try:
            req = urllib.request.Request(
                self._url,
                headers={"User-Agent": "AtikAlgilama/2.0", "Connection": "keep-alive"},
            )
            resp = urllib.request.urlopen(req, timeout=self._timeout)
            if getattr(resp, "status", 200) < 400:
                self._resp = resp
                self._opened = True
            else:
                resp.close()
        except Exception:
            self._opened = False
            self._resp = None

    def isOpened(self) -> bool:
        return self._opened and self._resp is not None

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.isOpened():
            return False, None
        deadline = time.monotonic() + self._timeout
        try:
            read_fn = getattr(self._resp, "read1", self._resp.read)
            while time.monotonic() < deadline:
                chunk = read_fn(16384)
                if not chunk:
                    self._opened = False
                    return False, None
                self._buf.extend(chunk)
                # Tampon aşırı büyümesin (bozuk akış koruması: 2 MB üstü temizle)
                if len(self._buf) > 2 * 1024 * 1024:
                    del self._buf[:-262144]

                # Tampondaki EN SON tam JPEG karesini al (sıfır gecikme!)
                end = self._buf.rfind(b"\xff\xd9")
                if end == -1:
                    continue
                start = self._buf.rfind(b"\xff\xd8", 0, end)
                if start == -1:
                    # Başı eksik parça -> sonrasını koru
                    del self._buf[: end + 2]
                    continue
                jpg = bytes(self._buf[start : end + 2])
                del self._buf[: end + 2]
                arr = np.frombuffer(jpg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None and frame.size > 0:
                    return True, frame
        except Exception:
            self._opened = False
        return False, None

    def get(self, _prop_id: int) -> float:
        return 0.0

    def release(self) -> None:
        self._opened = False
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None
        self._buf.clear()


def _open_http_mjpeg_capture(url: str, timeout: float = 4.5):
    """Önce sıfır gecikmeli saf Python MJPEG okuyucuyu dener; çalışmazsa FFmpeg yedeğini dener."""
    reader = _MjpegStreamReader(url, timeout=timeout)
    if reader.isOpened():
        ok, frame = reader.read()
        if ok and frame is not None and frame.size > 0:
            return reader, frame
    reader.release()

    # Yedek: OpenCV FFmpeg (H.264/HLS vb. HTTP akışları için)
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "fflags;nobuffer|flags;low_delay"
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            return cap, frame
    cap.release()
    return None, None


def _set_ffmpeg_rtsp_options(transport: str = "tcp") -> None:
    """OpenCV 5.x / FFmpeg 7+ uyumlu RTSP seçenekleri (timeout mikrosaniye cinsinden)."""
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        f"rtsp_transport;{transport}|timeout;5000000|fflags;nobuffer|flags;low_delay"
    )


def _open_rtsp_capture(rtsp_url: str) -> Optional[cv2.VideoCapture]:
    """Önce TCP ile RTSP dener, açılmazsa UDP yedeğini dener."""
    for transport in ("tcp", "udp"):
        _set_ffmpeg_rtsp_options(transport)
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if cap.isOpened():
            return cap
        cap.release()
    return None


def _open_webcam_capture(index: int) -> Optional[cv2.VideoCapture]:
    """Windows'ta PC kamerasını (ve USB/sanal kameraları) HD MJPG 720p öncelikli,
    pozlama ısınmalı ve düşük gecikmeli olarak sorunsuz açar."""
    backends = [
        cv2.CAP_DSHOW,
        cv2.CAP_MSMF,
        cv2.CAP_ANY,
    ]
    for api in backends:
        # 1. deneme: MJPG 1280x720 @ 30 FPS (USB2.0 dizüstü kameralarında net HD + yüksek FPS)
        # 2. deneme: doğal kamera çözünürlüğü (bazı sanal kameralar için)
        for try_hd in (True, False):
            cap = None
            try:
                cap = cv2.VideoCapture(int(index), api)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if try_hd:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                ok_frame = None
                prev_mean = None
                stable_reads = 0
                for k in range(12):
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        ok_frame = frame
                        cur_mean = float(frame.mean())
                        # Sensör ilk 1-4 karede siyah/aşırı pozlanmış açılabilir; AE oturana kadar ısın
                        if cur_mean >= 8.0:
                            if prev_mean is not None and abs(cur_mean - prev_mean) < 6.0:
                                stable_reads += 1
                            else:
                                stable_reads = 0
                            prev_mean = cur_mean
                            if (stable_reads >= 2 and k >= 3) or k >= 10:
                                break
                    time.sleep(0.035)
                if ok_frame is not None:
                    return cap
                cap.release()
            except Exception:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                continue
    return None


def _get_windows_camera_names() -> List[str]:
    """Windows'ta kurulu kameraların (DroidCam Source dahil) görünen adlarını alır."""
    if os.name != "nt":
        return []
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-PnpDevice -Class Camera,Image -Status OK -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FriendlyName",
            ],
            timeout=3,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    except Exception:
        return []


def list_webcams(max_index: int = 4, skip_index: Optional[int] = None) -> List[Dict[str, object]]:
    """Bilgisayardaki PC kameralarını ve DroidCam USB sanal kameralarını tarar."""
    win_names = _get_windows_camera_names()
    found: List[Dict[str, object]] = []
    for idx in range(max_index + 1):
        if skip_index is not None and idx == skip_index:
            name = win_names[idx] if idx < len(win_names) else f"PC Kamerası #{idx}"
            found.append({
                "index": idx,
                "name": name,
                "is_droidcam": "droidcam" in name.lower(),
                "active": True,
            })
            continue
        cap = None
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                continue
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                name = win_names[idx] if idx < len(win_names) else f"PC Kamerası #{idx}"
                found.append({
                    "index": idx,
                    "name": name,
                    "is_droidcam": "droidcam" in name.lower(),
                    "active": False,
                })
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return found


def test_rtsp_connection(rtsp_url: str) -> dict:
    """RTSP veya HTTP kamera bağlantısını test eder ve kamera bilgilerini döner."""
    if rtsp_url.lower().startswith(("http://", "https://")):
        return test_droidcam_connection(rtsp_url)
    cap = None
    try:
        cap = _open_rtsp_capture(rtsp_url)
        if cap is None:
            return {
                "ok": False,
                "message": (
                    "Kameraya bağlanılamadı. IP adresi, port (554), kullanıcı adı/şifre "
                    "ve PoE ağ bağlantısını kontrol edin."
                ),
            }
        ret, frame = cap.read()
        if not ret or frame is None:
            return {
                "ok": False,
                "message": (
                    "RTSP portu açık ancak görüntü karesi alınamadı. "
                    "Kullanıcı adı/şifre veya Dahua RTSP yetkisini kontrol edin."
                ),
            }
        h, w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        return {
            "ok": True,
            "width": w,
            "height": h,
            "fps": round(fps, 1),
            "message": f"Bağlantı başarılı! Çözünürlük: {w}x{h}",
        }
    except Exception as exc:
        return {"ok": False, "message": f"Bağlantı hatası: {exc}"}
    finally:
        if cap is not None:
            cap.release()


def test_droidcam_connection(
    ip_or_url: str,
    port: int = 4747,
    quality: str = "auto",
) -> dict:
    """DroidCam Wi-Fi (veya HTTP MJPEG) akışını en yüksek çözünürlükten başlayarak test eder."""
    candidates = build_droidcam_candidates(ip_or_url, port=port, quality=quality)
    if not candidates:
        return {"ok": False, "message": "Lütfen telefonun DroidCam IP adresini girin (ör. 192.168.1.50)."}

    for url in candidates:
        cap, frame = _open_http_mjpeg_capture(url, timeout=3.5)
        if cap is not None and frame is not None:
            h, w = frame.shape[:2]
            cap.release()
            return {
                "ok": True,
                "url": url,
                "width": w,
                "height": h,
                "message": f"DroidCam bağlantısı başarılı! Çözünürlük: {w}x{h}",
            }

    return {
        "ok": False,
        "message": (
            "DroidCam telefon kamerasına bağlanılamadı. Telefonunuzda DroidCam uygulamasının "
            "açık olduğundan, bilgisayar ile aynı Wi-Fi ağında bulunduğundan ve IP/Port (4747) "
            "bilgisinin doğru olduğundan emin olun."
        ),
    }


class CameraManager:
    """
    Thread-safe, kilitlenmeyen canlı kamera yöneticisi.
    Dahua RTSP, DroidCam Wi-Fi MJPEG, DroidCam USB ve PC Kamerasını destekler.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current_stop_event: Optional[threading.Event] = None
        self._session_id: int = 0

        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._source_type: str = "none"
        self._source_label: str = "Bağlı değil"
        self._active_webcam_index: Optional[int] = None
        self._status: str = "idle"
        self._status_message: str = "Kamera bağlantısı bekleniyor"
        self._fps: float = 0.0
        self._resolution: Tuple[int, int] = (0, 0)
        self._rotation: int = 0  # 0 | 90 | 180 | 270

    def get_session_id(self) -> int:
        with self._lock:
            return self._session_id

    def get_active_webcam_index(self) -> Optional[int]:
        with self._lock:
            return self._active_webcam_index if self._source_type == "webcam" else None

    def set_rotation(self, degrees: int) -> int:
        d = (int(degrees) // 90 * 90) % 360
        with self._lock:
            self._rotation = d
            return self._rotation

    def rotate_next(self) -> int:
        with self._lock:
            self._rotation = (self._rotation + 90) % 360
            return self._rotation

    def start_dahua(
        self,
        ip: str,
        username: str = "admin",
        password: str = "",
        port: int = 554,
        channel: int = 1,
        subtype: int = 0,
    ) -> dict:
        url = build_dahua_rtsp_url(
            ip=ip,
            username=username,
            password=password,
            port=port,
            channel=channel,
            subtype=subtype,
        )
        stream_name = "Ana Akış (2MP)" if int(subtype) == 0 else "Alt Akış"
        label = f"Dahua PoE ({ip}) - {stream_name}"
        return self._start_stream(url, source_type="dahua", label=label)

    def start_droidcam(
        self,
        ip_or_url: str,
        port: int = 4747,
        quality: str = "auto",
    ) -> dict:
        candidates = build_droidcam_candidates(ip_or_url, port=port, quality=quality)
        if not candidates:
            return self.get_status()
        host_disp = ip_or_url.strip().replace("http://", "").replace("https://", "").split("/")[0]
        label = f"DroidCam Wi-Fi ({host_disp})"
        return self._start_stream(candidates, source_type="droidcam", label=label)

    def start_rtsp(self, rtsp_url: str) -> dict:
        rtsp_url = rtsp_url.strip()
        if rtsp_url.lower().startswith(("http://", "https://")):
            label = f"Telefon/HTTP ({mask_rtsp_url(rtsp_url)})"
            return self._start_stream([rtsp_url], source_type="droidcam", label=label)
        label = f"RTSP ({mask_rtsp_url(rtsp_url)})"
        return self._start_stream(rtsp_url, source_type="rtsp", label=label)

    def start_webcam(self, index: int = 0, custom_label: str = "") -> dict:
        idx = int(index)
        label = custom_label.strip() or f"PC Kamerası #{idx}"
        return self._start_stream(idx, source_type="webcam", label=label)

    def _start_stream(
        self, target: Union[str, int, List[str]], source_type: str, label: str
    ) -> dict:
        with self._lock:
            if self._current_stop_event is not None:
                self._current_stop_event.set()
            stop_event = threading.Event()
            self._current_stop_event = stop_event
            self._session_id += 1
            my_session = self._session_id

            self._source_type = source_type
            self._source_label = label
            self._active_webcam_index = int(target) if source_type == "webcam" else None
            self._rotation = 0
            self._status = "connecting"
            self._status_message = f"{label} bağlanıyor..."
            self._latest_frame = None
            self._fps = 0.0
            self._resolution = (0, 0)

        t = threading.Thread(
            target=self._capture_loop,
            args=(target, source_type, my_session, stop_event),
            daemon=True,
            name=f"CameraReader-{my_session}",
        )
        t.start()
        return self.get_status()

    def stop(self) -> None:
        with self._lock:
            if self._current_stop_event is not None:
                self._current_stop_event.set()
                self._current_stop_event = None
            self._session_id += 1
            self._status = "idle"
            self._status_message = "Kamera durduruldu"
            self._source_type = "none"
            self._source_label = "Bağlı değil"
            self._active_webcam_index = None
            self._latest_frame = None
            self._fps = 0.0
            self._resolution = (0, 0)

    def _is_active_session(self, session_id: int, stop_event: threading.Event) -> bool:
        return not stop_event.is_set() and self._session_id == session_id

    def _capture_loop(
        self,
        target: Union[str, int, List[str]],
        source_type: str,
        session_id: int,
        stop_event: threading.Event,
    ) -> None:
        retry_count = 0
        had_connected = False
        fps_counter = 0
        fps_start = time.time()
        preferred_url: Optional[str] = None

        while self._is_active_session(session_id, stop_event):
            first_frame = None
            cap = None

            if source_type in ("dahua", "rtsp"):
                cap = _open_rtsp_capture(str(target))
            elif source_type == "webcam":
                cap = _open_webcam_capture(int(target))
            else:
                # DroidCam / HTTP MJPEG: aday URL'leri en yüksek kaliteden başlayarak dene
                urls = list(target) if isinstance(target, list) else [str(target)]
                if preferred_url and preferred_url in urls:
                    urls = [preferred_url] + [u for u in urls if u != preferred_url]
                for u in urls:
                    if not self._is_active_session(session_id, stop_event):
                        break
                    c, fr = _open_http_mjpeg_capture(u, timeout=4.0)
                    if c is not None and fr is not None:
                        cap = c
                        first_frame = fr
                        preferred_url = u
                        break

            if not self._is_active_session(session_id, stop_event):
                if cap is not None:
                    cap.release()
                break

            if cap is None:
                retry_count += 1
                give_up_webcam = source_type == "webcam" and (not had_connected or retry_count >= 5)
                with self._lock:
                    if self._session_id == session_id:
                        self._status = "error" if give_up_webcam else "reconnecting"
                        if source_type == "webcam":
                            self._status_message = (
                                f"PC Kamerası #{target} açılamadı. Başka bir uygulama kullanıyor "
                                "olabilir veya farklı bir kamera seçin."
                                if give_up_webcam
                                else f"PC Kamerası #{target} yeniden bağlanılıyor (deneme #{retry_count})..."
                            )
                        elif source_type == "droidcam":
                            self._status_message = (
                                f"DroidCam bağlantısı bekleniyor (deneme #{retry_count}). "
                                "Telefonda DroidCam uygulamasının açık ve aynı Wi-Fi'de olduğundan emin olun."
                            )
                        else:
                            self._status_message = (
                                f"Dahua kameraya bağlanılamıyor (deneme #{retry_count}). "
                                "IP, kullanıcı adı/şifre ve ağ bağlantısını kontrol edin."
                            )
                if give_up_webcam:
                    break
                stop_event.wait(1.5 if source_type == "webcam" else 2.0)
                continue

            retry_count = 0
            had_connected = True
            with self._lock:
                if self._session_id == session_id:
                    self._status = "connected"
                    self._status_message = "Canlı görüntü alınıyor"

            fail_streak = 0
            while self._is_active_session(session_id, stop_event):
                if first_frame is not None:
                    ret, frame = True, first_frame
                    first_frame = None
                else:
                    ret, frame = cap.read()

                if not ret or frame is None or frame.size == 0:
                    fail_streak += 1
                    limit = 5 if source_type == "droidcam" else 15
                    if fail_streak >= limit:
                        with self._lock:
                            if self._session_id == session_id:
                                self._status = "reconnecting"
                                self._status_message = "Akış koptu, yeniden bağlanılıyor..."
                        break
                    stop_event.wait(0.03)
                    continue

                fail_streak = 0
                rot = self._rotation
                if rot:
                    frame = _apply_rotation(frame, rot)

                h, w = frame.shape[:2]
                fps_counter += 1
                now = time.time()
                elapsed = now - fps_start
                measured_fps = None
                if elapsed >= 1.0:
                    measured_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_start = now

                with self._lock:
                    if self._session_id == session_id:
                        self._latest_frame = frame
                        self._frame_id += 1
                        self._resolution = (w, h)
                        self._status = "connected"
                        if measured_fps is not None:
                            self._fps = round(measured_fps, 1)

            try:
                cap.release()
            except Exception:
                pass

            if not self._is_active_session(session_id, stop_event):
                break
            stop_event.wait(0.8 if source_type == "webcam" else 1.0)

    def get_frame(self) -> Tuple[Optional[np.ndarray], int]:
        with self._lock:
            if self._latest_frame is None:
                return None, self._frame_id
            return self._latest_frame.copy(), self._frame_id

    def get_status(self) -> dict:
        with self._lock:
            return {
                "status": self._status,
                "message": self._status_message,
                "source_type": self._source_type,
                "source_label": self._source_label,
                "fps": self._fps,
                "width": self._resolution[0],
                "height": self._resolution[1],
                "rotation": self._rotation,
                "has_frame": self._latest_frame is not None,
                "session_id": self._session_id,
            }
