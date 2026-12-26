"""
Dahua DH-IPC-HFW1230TC1-SA PoE 2MP & PC Kamerası — Akıllı Atık Kategori Algılama Sunucusu
"""

from __future__ import annotations

import csv
import io
import os
import threading
import time
import zipfile
from datetime import datetime

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from flask_cors import CORS

from camera import (
    CameraManager,
    build_dahua_rtsp_url,
    list_webcams,
    test_droidcam_connection,
    test_rtsp_connection,
)
from config import DAHUA_DEFAULTS, DROIDCAM_DEFAULTS, PHOTOS_DIR, SNAPSHOTS_DIR, WASTE_CATEGORIES
from detector import WasteDetector

app = Flask(__name__)
CORS(app)

camera = CameraManager()
detector = WasteDetector()

_worker_stop = threading.Event()
_last_processed_frame_id = -1
_tts_cache: dict[str, bytes] = {}


def _model_loader_worker() -> None:
    detector.load_model()


def _detection_worker() -> None:
    global _last_processed_frame_id
    while not _worker_stop.is_set():
        frame, frame_id = camera.get_frame()
        if frame is None:
            _worker_stop.wait(0.08)
            continue

        if frame_id == _last_processed_frame_id:
            _worker_stop.wait(0.03)
            continue

        _last_processed_frame_id = frame_id
        try:
            src_type = camera.get_status().get("source_type", "none")
            detector.detect(frame, has_osd=(src_type in ("dahua", "rtsp")))
        except Exception as exc:
            import traceback

            print(f"[Algılama Hatası] {exc}")
            traceback.print_exc()

        _worker_stop.wait(0.02)


def _start_background_threads() -> None:
    threading.Thread(target=_model_loader_worker, daemon=True, name="ModelLoader").start()
    threading.Thread(target=_detection_worker, daemon=True, name="DetectionWorker").start()


def _make_placeholder_jpeg(text: str = "Kameraya baglaniliyor...") -> bytes:
    img = np.full((360, 640, 3), (20, 14, 9), dtype=np.uint8)
    cv2.putText(
        img,
        text,
        (135, 188),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (248, 189, 56),
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


_CONNECTING_JPEG = _make_placeholder_jpeg("Kameraya baglaniliyor...")


def _mjpeg_generator():
    my_session = camera.get_session_id()
    while True:
        # Kamera durdurulduysa veya yeni bir kamera açıldıysa eski akışı kapat
        cur_status = camera.get_status()
        if cur_status["status"] == "idle":
            break
        if cur_status["session_id"] != my_session and cur_status["session_id"] != 0:
            my_session = cur_status["session_id"]

        frame, _ = camera.get_frame()
        if frame is None:
            if _CONNECTING_JPEG:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + _CONNECTING_JPEG + b"\r\n"
                )
            time.sleep(0.25)
            continue

        annotated = detector.draw_annotations(frame)
        ah, aw = annotated.shape[:2]
        if aw > 1920:
            scale = 1920.0 / aw
            annotated = cv2.resize(annotated, (1920, int(ah * scale)), interpolation=cv2.INTER_AREA)

        ok, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if not ok:
            time.sleep(0.04)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )
        time.sleep(0.04)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    resp = Response(_mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    return resp


@app.route("/snapshots/<path:filename>")
def serve_snapshot(filename: str):
    return send_from_directory(str(SNAPSHOTS_DIR), filename)


@app.route("/photos/<path:filename>")
def serve_photo(filename: str):
    return send_from_directory(str(PHOTOS_DIR), filename)


@app.route("/api/state", methods=["GET"])
def api_state():
    return jsonify(
        {
            "camera": camera.get_status(),
            "detector": detector.get_state(),
            "categories": WASTE_CATEGORIES,
            "dahua_defaults": DAHUA_DEFAULTS,
            "droidcam_defaults": DROIDCAM_DEFAULTS,
        }
    )


@app.route("/api/camera/test", methods=["POST"])
def api_camera_test():
    data = request.get_json(silent=True) or {}
    custom_url = (data.get("rtsp_url") or "").strip()
    if custom_url:
        rtsp_url = custom_url
    else:
        ip = (data.get("ip") or "").strip()
        if not ip:
            return jsonify({"ok": False, "message": "Lütfen kamera IP adresini girin."}), 400
        rtsp_url = build_dahua_rtsp_url(
            ip=ip,
            username=data.get("username", "admin"),
            password=data.get("password", ""),
            port=int(data.get("port", 554)),
            channel=int(data.get("channel", 1)),
            subtype=int(data.get("subtype", 0)),
        )
    return jsonify(test_rtsp_connection(rtsp_url))


@app.route("/api/camera/dahua", methods=["POST"])
def api_camera_dahua():
    data = request.get_json(silent=True) or {}
    ip = (data.get("ip") or "").strip()
    if not ip:
        return jsonify({"ok": False, "message": "Kamera IP adresi boş olamaz."}), 400

    detector.reset_ground_background()
    status = camera.start_dahua(
        ip=ip,
        username=data.get("username", "admin"),
        password=data.get("password", ""),
        port=int(data.get("port", 554)),
        channel=int(data.get("channel", 1)),
        subtype=int(data.get("subtype", 0)),
    )
    return jsonify({"ok": True, "camera": status})


@app.route("/api/camera/rtsp", methods=["POST"])
def api_camera_rtsp():
    data = request.get_json(silent=True) or {}
    rtsp_url = (data.get("rtsp_url") or "").strip()
    if not rtsp_url.lower().startswith(("rtsp://", "http://", "https://")):
        return jsonify({"ok": False, "message": "Geçerli bir rtsp:// veya http:// adresi girin."}), 400
    detector.reset_ground_background()
    status = camera.start_rtsp(rtsp_url)
    return jsonify({"ok": True, "camera": status})


@app.route("/api/camera/droidcam/test", methods=["POST"])
def api_camera_droidcam_test():
    data = request.get_json(silent=True) or {}
    ip = (data.get("ip") or "").strip()
    if not ip:
        return jsonify({"ok": False, "message": "Lütfen telefonun DroidCam IP adresini girin."}), 400
    port = int(data.get("port", 4747))
    quality = str(data.get("quality", "auto"))
    return jsonify(test_droidcam_connection(ip, port=port, quality=quality))


@app.route("/api/camera/droidcam", methods=["POST"])
def api_camera_droidcam():
    data = request.get_json(silent=True) or {}
    ip = (data.get("ip") or "").strip()
    if not ip:
        return jsonify({"ok": False, "message": "Telefon IP adresi boş olamaz."}), 400
    port = int(data.get("port", 4747))
    quality = str(data.get("quality", "auto"))
    detector.reset_ground_background()
    status = camera.start_droidcam(ip, port=port, quality=quality)
    return jsonify({"ok": True, "camera": status})


@app.route("/api/camera/webcams", methods=["GET"])
def api_camera_webcams():
    cams = list_webcams(max_index=4, skip_index=camera.get_active_webcam_index())
    return jsonify({"ok": True, "webcams": cams})


@app.route("/api/camera/rotate", methods=["POST"])
def api_camera_rotate():
    data = request.get_json(silent=True) or {}
    if "degrees" in data:
        rot = camera.set_rotation(int(data["degrees"]))
    else:
        rot = camera.rotate_next()
    detector.reset_ground_background(keep_detection_state=False)
    return jsonify({"ok": True, "rotation": rot, "camera": camera.get_status()})


@app.route("/api/camera/webcam", methods=["POST"])
def api_camera_webcam():
    data = request.get_json(silent=True) or {}
    index = int(data.get("index", 0))
    label = str(data.get("label") or "").strip()
    detector.reset_ground_background()
    status = camera.start_webcam(index=index, custom_label=label)
    return jsonify({"ok": True, "camera": status})


@app.route("/api/camera/stop", methods=["POST"])
def api_camera_stop():
    camera.stop()
    detector.reset_ground_background()
    return jsonify({"ok": True, "camera": camera.get_status()})


@app.route("/api/roi", methods=["POST"])
def api_roi():
    data = request.get_json(silent=True) or {}
    updated = detector.set_roi(
        enabled=bool(data.get("roi_enabled", False)),
        roi=data.get("roi"),
    )
    return jsonify({"ok": True, **updated})


@app.route("/api/detection/start", methods=["POST"])
def api_detection_start():
    result = detector.start_detection()
    code = 200 if result["ok"] else 400
    return jsonify(result), code


@app.route("/api/detection/stop", methods=["POST"])
def api_detection_stop():
    return jsonify(detector.stop_detection())


@app.route("/api/ground/reset", methods=["POST"])
def api_ground_reset():
    """Eski çizili zemini ve arka plan referansını tamamen siler."""
    detector.set_roi(enabled=False)
    detector.reset_ground_background(keep_detection_state=False)
    return jsonify({"ok": True})


@app.route("/api/ground/relearn", methods=["POST"])
def api_ground_relearn():
    """Algılamayı durdurmadan ortamı (zemin + sabit nesneler) yeniden öğrenir."""
    return jsonify(detector.relearn_environment())


@app.route("/api/reset", methods=["POST"])
def api_reset():
    data = request.get_json(silent=True) or {}
    clear_roi = bool(data.get("clear_roi", True))
    detector.reset_stats(clear_roi=clear_roi)
    return jsonify({"ok": True})


@app.route("/api/tts", methods=["GET"])
def api_tts():
    text = (request.args.get("text") or "").strip()[:80]
    if not text:
        return jsonify({"ok": False}), 400
    cached = _tts_cache.get(text)
    if cached is not None:
        return Response(cached, mimetype="audio/mpeg")
    try:
        from gtts import gTTS

        buf = io.BytesIO()
        gTTS(text=text, lang="tr", slow=False).write_to_fp(buf)
        audio_bytes = buf.getvalue()
        _tts_cache[text] = audio_bytes
        return Response(audio_bytes, mimetype="audio/mpeg")
    except Exception as exc:
        return jsonify({"ok": False, "message": str(exc)}), 503


@app.route("/api/export/csv", methods=["GET"])
def api_export_csv():
    history = detector.get_all_history()
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output, delimiter=";")
    writer.writerow(["No", "Tarih / Saat", "Kategori", "Geri Dönüşüm Kutusu", "Güven (%)", "Fotoğraf Dosyası"])
    for item in history:
        writer.writerow(
            [
                item["id"],
                item["timestamp"],
                item["category_name"],
                item["bin_name"],
                item["confidence_pct"],
                item.get("photo_file", ""),
            ]
        )
    filename = f"atik_tespit_raporu_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        output.getvalue().encode("utf-8"),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/api/export/photos", methods=["GET"])
def api_export_photos():
    """Tarih ve saat damgalı tüm tespit fotoğraflarını tek bir ZIP arşivi olarak indirir."""
    buf = io.BytesIO()
    files = sorted(PHOTOS_DIR.rglob("*.jpg"))
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in files:
            arcname = p.relative_to(PHOTOS_DIR).as_posix()
            zf.write(p, arcname=arcname)
    buf.seek(0)
    filename = f"atik_fotograflar_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
    return Response(
        buf.getvalue(),
        mimetype="application/zip",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


if __name__ == "__main__":
    _start_background_threads()
    port = int(os.environ.get("PORT", 5000))
    print("=" * 64)
    print("  Dahua DH-IPC-HFW1230TC1-SA PoE 2MP — Akıllı Atık Algılama")
    print(f"  Web Arayüzü: http://127.0.0.1:{port}")
    print("=" * 64)
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
