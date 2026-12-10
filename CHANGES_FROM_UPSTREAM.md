# 個人擴充變動紀錄（相對於 `upstream/Firebase_sync` commit `53b0a87`）

本文件列出從組員原倉庫 `consleq/Seat_Detection`（`Firebase_sync` 分支 `53b0a87`）拉取後，在個人 Fork（`johnjohn1207/Seat_Detection`）所做的**全部程式碼異動**，所有新增程式區塊皆於原始碼中以對應編號註解標示。

---

## 一、 變動檔案總覽

| 檔案 | 狀態 | 異動內容 |
| --- | --- | --- |
| `main.py` | 修改 | 加入 `--restaurant-id`、`--video`、`--loop`、`--headless`、`--stop-file`、`--preview-file`、心跳回報（`#5`）與坐姿反推座位（`#6`）。 |
| `firebase_sync.py` | 修改 | 新增 `update_heartbeat(rest, status)` 函式（`#5`），僅寫入主文件 `restaurants/{id}`，不動 `seats` 子集合。 |
| `pose_seat_detection.py` | 修改 | `evaluate_seat_occupancy` 新增 `allow_unmatched_sitters` 參數（`#6`），避免高俯角下被遮擋椅子的坐姿人員遭 `chest_outside` 誤判為站姿。 |
| `live_tracking.py` | 修改 | `LiveSeat` 新增 `inferred` 標記，`LiveSeats` 新增 `infer_seats_from_sitters` 雙來源座位池與離座保留記憶邏輯（`#6`）。 |
| `web_runner.py` | 新增 | 本機零相依 HTTP API 服務（`127.0.0.1:8001`），供獨立網頁上傳 `.mp4`、優雅停止辨識與即時串流 MJPEG 預覽畫面（`/api/preview.mjpg`）。 |
| `.gitignore` | 修改 | 新增忽略 `temp_uploads/`（網頁上傳影片暫存目錄）。 |

> 未改動的既有檔案：`seat_selector.py`、`camera_test.py`、`stable_seats.py`、`requirements.txt`、`README.md`。

---

## 二、 依功能編號對照說明

1. **隔離資料庫參數（`--restaurant-id`）**
   * `main.py`：新增 `--restaurant-id`（預設仍為 `"test"`，相容原團隊用法；個人隔離測試可指定 `ui_dev`）。
2. **影片檔案壓力測試（`--video`、`--loop`）**
   * `main.py`：支援以 `.mp4` 影片檔取代實體鏡頭，並將寬度 > 640 的高畫質影片等比例縮放至 640 以維持推論速度與座標一致性。
3. **網頁端影片上傳與即時預覽子母窗（`web_runner.py`、`--headless`、`--stop-file`、`--preview-file`）**
   * `web_runner.py` + `main.py`：讓獨立前端 `Seat_Detection_Web` 可直接上傳 `.mp4` 觸發辨識、即時觀看標註串流（`GET /api/preview.mjpg`），並於停止時優雅清理本次 `live_` 雲端文件。
4. **心跳與非正常斷線偵測（`[新增功能 #5]`）**
   * `firebase_sync.py` + `main.py`：啟動時寫入 `camera_status: "online"` 與 `last_heartbeat`，執行期間每 15 秒更新一次，正常結束時標記 `"offline"`，供網頁端逾時 35 秒即顯示離線警示。
5. **雙來源座位池與坐姿反推隱藏座位（`[個人擴充 #6]`）**
   * `pose_seat_detection.py` + `live_tracking.py` + `main.py`：
     * 即時模式下不再將「未配對椅框的坐姿人」直接判為站姿。
     * 靜止坐姿滿 3 秒且未重疊既有座位時，以下半身區域自動註冊為占用座位（解決人坐上椅子遮擋椅面、以及沙發卡座無法被 `chair` 辨識的問題）。
     * 離座滿 5 秒後將反推座位翻轉為 `available` 並保留記憶（預設 120 秒），使空位數能正確 +1。
6. **論文生物力學軀幹角與 ByteTrack 追蹤器（`[個人擴充 #7]`，參考 *SEATIFY*, IEEE ICARC 2026）**
   * `pose_seat_detection.py`：新增 `is_seated_by_biomechanics`（肩 - 髖 - 膝軀幹角 `< 110°` 或 髖 - 膝 - 踝 `< 110°` 邏輯 OR），解決餐桌遮擋腳踝時的坐姿誤殺。
   * `main.py` + `live_tracking.py`：將人體偵測切換為 Ultralytics 內建 `ByteTrack`（`model.track(..., tracker="bytetrack.yaml", persist=True)`），並讓 `PersonMotion` 直接依 ByteTrack 穩定 ID 追蹤位移。
7. **GPU 高解析度推論與座標正規化（`[個人擴充 #8]`）**
   * `main.py` + `web_runner.py`：偵測到 CUDA GPU 時，即時模式自動保留原畫質（最高 1280 寬度）並以 `imgsz=1280` 執行推論（且若本機存在 `yolov8m.pt` 自動優先選用）；上傳 Firestore 前自動等比例正規化至 640 基準座標。
8. **餐桌偵測與 Seatify 桌為錨點自動排版（`[個人擴充 #9]`）**
   * `main.py` + `firebase_sync.py`：同一幀推論同時偵測 `chair` 與 `dining table`（零額外模型成本），經跨幀平滑與去重後寫入 `restaurants/{id}.auto_tables`，供前端自動將椅子依歐氏距離歸屬至最近桌子並整齊排於桌上下兩側。

---

## 三、 搭配的獨立前端專案變動（`Seat_Detection_Web`）

獨立於另一個倉庫 `johnjohn1207/Seat_Detection_Web`，包含：
* 暖木質 2D 建築平面圖 + 右側固定 POS 控制欄（支援 `ui_dev` / `test` 切換與手動位子機覆寫）。
* `[新增功能 #4A]` 椅子 360° 自由旋轉 + 獨立不規則桌子圖層（圓桌 / 長桌 / 吧台）。
* `[新增功能 #4B]` 四點 Homography 透視校正（`homography.js`），消除斜下拍攝的梯形座標偏差。
* `[新增功能 #5]` 心跳逾時偵測與離線警示條。
* 管理員模式 MP4 上傳控制與即時辨識子母監控窗。
