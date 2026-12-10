r"""本機影片上傳與辨識控制服務（供 Seat_Detection_Web 管理員介面呼叫）。

啟動方式：
    .\.venv\Scripts\python.exe web_runner.py

預設監聽 http://127.0.0.1:8001，提供：
    GET  /api/status  回傳目前是否正在辨識、檔名與目標 restaurant_id
    POST /api/upload  接收 .mp4 影片並啟動 main.py 背景辨識與 Firestore 同步
    POST /api/stop    優雅停止目前的辨識程序並清理本次 live_ 雲端座位
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "temp_uploads"
PREVIEW_FILE = UPLOAD_DIR / "preview.jpg"
MVP_SEATS_FILE = UPLOAD_DIR / "active_mvp_seats.json"
MAIN_SCRIPT = BASE_DIR / "main.py"
INIT_SCRIPT = BASE_DIR / "init_mvp_layout.py"
HOST = "127.0.0.1"
PORT = 8001
MAX_UPLOAD_BYTES = 300 * 1024 * 1024  # 300 MB


class DetectionManager:
    """管理單一 main.py 辨識子行程與優雅停止生命週期。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stop_file: Path | None = None
        self._filename: str | None = None
        self._restaurant_id: str | None = None
        self._started_at: int | None = None
        self._last_error: str | None = None

    def _refresh_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            rc = self._proc.returncode
            if rc != 0:
                self._last_error = f"辨識程序異常結束（exit code {rc}），請查看終端機訊息。"
            self._cleanup_stop_file_locked()
            self._proc = None

    def _cleanup_stop_file_locked(self) -> None:
        if self._stop_file is not None and self._stop_file.exists():
            try:
                self._stop_file.unlink()
            except OSError:
                pass
        self._stop_file = None

    def status(self) -> dict[str, object]:
        with self._lock:
            self._refresh_locked()
            running = self._proc is not None
            return {
                "running": running,
                "filename": self._filename if running else None,
                "restaurant_id": self._restaurant_id if running else None,
                "started_at": self._started_at if running else None,
                "last_error": self._last_error,
            }

    def stop(self) -> dict[str, object]:
        with self._lock:
            self._refresh_locked()
            proc = self._proc
            stop_file = self._stop_file
            if proc is None:
                return self._status_dict_locked()
            if stop_file is not None:
                stop_file.write_text("stop\n", encoding="utf-8")

        # 鎖外等待 main.py 優雅結束（清理 Firestore live_ 座位）
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()

        with self._lock:
            self._cleanup_stop_file_locked()
            if PREVIEW_FILE.exists():
                try:
                    PREVIEW_FILE.unlink()
                except OSError:
                    pass
            self._proc = None
            self._last_error = None
            return self._status_dict_locked()

    def _status_dict_locked(self) -> dict[str, object]:
        running = self._proc is not None
        return {
            "running": running,
            "filename": self._filename if running else None,
            "restaurant_id": self._restaurant_id if running else None,
            "started_at": self._started_at if running else None,
            "last_error": self._last_error,
        }

    def start_video(
        self,
        video_path: Path,
        display_name: str,
        restaurant_id: str,
        chair_conf: float = 0.25,
        loop: bool = True,
        headless: bool = False,
    ) -> dict[str, object]:
        # 若已有進行中的辨識，先優雅停止
        self.stop()

        with self._lock:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            stop_file = UPLOAD_DIR / f"stop_{int(time.time() * 1000)}.flag"
            if stop_file.exists():
                stop_file.unlink()

            # 階段 1：先從影片第 0 幀空場畫面一次鎖定 2D 桌椅佈局並上傳 Firestore
            chair_model = str(BASE_DIR / "yolov8m.pt") if (BASE_DIR / "yolov8m.pt").is_file() else "yolov8n.pt"
            init_cmd = [
                sys.executable,
                str(INIT_SCRIPT),
                "--source",
                str(video_path),
                "--model",
                chair_model,
                "--chair-conf",
                str(chair_conf),
                "--output",
                str(MVP_SEATS_FILE),
                "--upload",
                "--restaurant-id",
                restaurant_id,
            ]
            print(f"[web_runner] 空場單幀建圖：{' '.join(init_cmd)}")
            init_res = subprocess.run(init_cmd, cwd=str(BASE_DIR), capture_output=True, text=True)
            if init_res.returncode != 0:
                err_msg = (init_res.stderr or init_res.stdout or "空場建圖失敗").strip()
                self._last_error = f"空場單幀建圖失敗：{err_msg[:180]}"
                return self._status_dict_locked()
            print(init_res.stdout.strip())

            # 階段 2：以固定座位模式啟動 main.py，僅更新占用狀態（0 跳動、0 重疊）
            cmd = [
                sys.executable,
                str(MAIN_SCRIPT),
                "--seats",
                str(MVP_SEATS_FILE),
                "--video",
                str(video_path),
                "--restaurant-id",
                restaurant_id,
                "--stop-file",
                str(stop_file),
                "--preview-file",
                str(PREVIEW_FILE),
            ]
            if loop:
                cmd.append("--loop")
            if headless:
                cmd.append("--headless")

            print(f"[web_runner] 啟動辨識：{' '.join(cmd)}")
            self._proc = subprocess.Popen(cmd, cwd=str(BASE_DIR))
            self._stop_file = stop_file
            self._filename = display_name
            self._restaurant_id = restaurant_id
            self._started_at = int(time.time())
            self._last_error = None
            return self._status_dict_locked()


MANAGER = DetectionManager()


def sanitize_filename(raw_name: str) -> str:
    base = Path(raw_name).name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "_", base).strip("._")
    if not cleaned:
        cleaned = "uploaded_video.mp4"
    if "." not in cleaned:
        cleaned += ".mp4"
    return cleaned


class RunnerHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        print(f"[web_runner] {self.address_string()} - {format % args}")

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, code: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/status":
            self._send_json(200, MANAGER.status())
            return
        if parsed.path == "/api/preview.mjpg":
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last_mtime = 0.0
            try:
                while MANAGER.status()["running"]:
                    if PREVIEW_FILE.exists():
                        try:
                            stat = PREVIEW_FILE.stat()
                            if stat.st_mtime != last_mtime and stat.st_size > 0:
                                data = PREVIEW_FILE.read_bytes()
                                last_mtime = stat.st_mtime
                                header = (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    + f"Content-Length: {len(data)}\r\n\r\n".encode("ascii")
                                )
                                self.wfile.write(header + data + b"\r\n")
                                self.wfile.flush()
                        except OSError:
                            pass
                    time.sleep(0.08)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/stop":
            self._send_json(200, MANAGER.stop())
            return

        if parsed.path == "/api/upload":
            params = urllib.parse.parse_qs(parsed.query)
            raw_name = (params.get("filename") or ["uploaded_video.mp4"])[0]
            restaurant_id = (params.get("restaurant_id") or ["ui_dev"])[0].strip() or "ui_dev"
            loop = (params.get("loop") or ["1"])[0] != "0"
            headless = (params.get("headless") or ["0"])[0] == "1"
            try:
                chair_conf = float((params.get("chair_conf") or ["0.20"])[0])
                if not 0 < chair_conf <= 1:
                    raise ValueError
            except ValueError:
                self._send_json(400, {"error": "chair_conf 必須介於 0 與 1 之間。"})
                return

            content_length = int(self.headers.get("Content-Length") or "0")
            if content_length <= 0:
                self._send_json(400, {"error": "未收到影片內容。"})
                return
            if content_length > MAX_UPLOAD_BYTES:
                self._send_json(413, {"error": "影片大小超過 300 MB 上限。"})
                return

            safe_name = sanitize_filename(raw_name)
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            saved_path = UPLOAD_DIR / f"{int(time.time())}_{safe_name}"

            remaining = content_length
            with saved_path.open("wb") as fh:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    fh.write(chunk)
                    remaining -= len(chunk)

            status = MANAGER.start_video(
                video_path=saved_path,
                display_name=safe_name,
                restaurant_id=restaurant_id,
                chair_conf=chair_conf,
                loop=loop,
                headless=headless,
            )
            self._send_json(200, status)
            return

        self._send_json(404, {"error": "Not found"})


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), RunnerHandler)
    print(f"本機影片辨識服務已啟動：http://{HOST}:{PORT}")
    print("請在網頁切換至「管理員模式」即可上傳 .mp4 進行即時辨識。按 Ctrl + C 結束。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在關閉服務並清理執行中的辨識程序...")
    finally:
        MANAGER.stop()
        server.server_close()


if __name__ == "__main__":
    main()
