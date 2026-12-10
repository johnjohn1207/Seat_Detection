r"""空場單幀建圖工具（Single-Camera Empty-Frame MVP）。

從單張空場照片或測試影片第 0 幀自動偵測桌子與椅子，
鎖定固定座位座標並轉換為零重疊、保留相對位置的 2D 平面圖佈局。

輸出格式 100% 相容組員既有 main.py --seats <json> 介面，
並可選擇一次同步至 Firestore（restaurants/{id} 與 seats 子集合）。

使用範例：
    .\.venv\Scripts\python.exe init_mvp_layout.py --source ..\cafeteria_full_cycle_test.mp4 --output mvp_seats.json --upload --restaurant-id ui_dev
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from pose_seat_detection import compute_iou

# 對應前端 Seat_Detection_Web 2D 畫布尺寸（880 x 560，扣除牆面與櫃檯邊界）
STAGE_W = 880
STAGE_H = 560
SAFE_X_MIN = 152
SAFE_X_MAX = 834
SAFE_Y_MIN = 112
SAFE_Y_MAX = 472
CHAIR_GAP = 6
TABLE_THICKNESS = 44


def _chair_dims_for_count(count: int) -> tuple[int, int]:
    """對齊前端 getChairSizeForCount 尺寸，確保 2D 排版零重疊。"""
    if count >= 29:
        return 32, 28
    if count >= 17:
        return 40, 36
    return 52, 46


def _load_reference_frame(source: Path, frame_index: int = 0):
    if not source.is_file():
        raise FileNotFoundError(f"找不到來源檔案：{source}")
    ext = source.suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(source))
        if frame is None:
            raise RuntimeError(f"無法讀取圖片：{source}")
        return frame
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{source}")
    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"無法讀取第 {frame_index} 幀影像：{source}")
        return frame
    finally:
        cap.release()


def _dedup_boxes(items: list[dict], iou_th: float) -> list[dict]:
    """依信心值由高到低去除高度重疊的重複偵測框。"""
    ordered = sorted(items, key=lambda x: x["conf"], reverse=True)
    kept: list[dict] = []
    for item in ordered:
        if any(compute_iou(item["box"], k["box"]) >= iou_th for k in kept):
            continue
        kept.append(item)
    return kept


def detect_empty_scene(frame, model_path: str, chair_conf: float, table_conf: float):
    """在單張空場畫面執行一次高解析度 YOLO 推論，回傳去重後的桌椅清單。"""
    img_h, img_w = frame.shape[:2]
    imgsz = 1280 if torch.cuda.is_available() else 640
    model = YOLO(model_path)

    chair_cls = next((k for k, v in model.names.items() if v == "chair"), None)
    table_cls = next((k for k, v in model.names.items() if v in ("dining table", "table")), None)
    if chair_cls is None:
        raise ValueError(f"模型 {model_path} 缺少 chair 類別。")

    classes = [chair_cls] if table_cls is None else [chair_cls, table_cls]
    min_conf = min(chair_conf, table_conf)
    res = model(frame, classes=classes, conf=min_conf, imgsz=imgsz, verbose=False)[0]

    raw_chairs: list[dict] = []
    raw_tables: list[dict] = []
    if res.boxes is not None:
        for b, cid, cf in zip(
            res.boxes.xyxy.cpu().tolist(),
            res.boxes.cls.int().cpu().tolist(),
            res.boxes.conf.cpu().tolist(),
        ):
            bw = b[2] - b[0]
            bh = b[3] - b[1]
            if cid == chair_cls and cf >= chair_conf:
                # 過濾極細長桌腳或極扁雜訊框
                if bw < 26 or bh < 26:
                    continue
                if max(bw / bh, bh / bw) > 3.2:
                    continue
                raw_chairs.append({"box": b, "conf": float(cf)})
            elif table_cls is not None and cid == table_cls and cf >= table_conf:
                if bw < 80 or bh < 22:
                    continue
                raw_tables.append({"box": b, "conf": float(cf)})

    chairs = _dedup_boxes(raw_chairs, iou_th=0.42)
    tables = _dedup_boxes(raw_tables, iou_th=0.30)

    # 若畫面未偵測到桌子，以全場單一虛擬桌群組作為保底
    if not tables and chairs:
        xs = [c["box"][0] for c in chairs] + [c["box"][2] for c in chairs]
        ys = [c["box"][1] for c in chairs] + [c["box"][3] for c in chairs]
        tables = [{"box": [min(xs), min(ys), max(xs), max(ys)], "conf": 1.0}]

    # 依由左到右、由遠到近穩定編號桌子 T1, T2, ...
    tables.sort(key=lambda t: ((t["box"][0] + t["box"][2]) / 2, (t["box"][1] + t["box"][3]) / 2))
    for idx, t in enumerate(tables, start=1):
        t["id"] = f"T{idx}"

    return tables, chairs, img_w, img_h


def build_2d_floorplan(tables: list[dict], chairs: list[dict], img_w: int, img_h: int):
    """將空場照片中的桌椅轉譯為零重疊、保留相對位置的 2D 平面圖資料。"""
    chair_w, chair_h = _chair_dims_for_count(len(chairs))

    # 1. 建立桌子物件並將每張椅子歸屬至最近桌子
    tbl_nodes = []
    for t in tables:
        x1, y1, x2, y2 = t["box"]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bw = x2 - x1
        bh = y2 - y1
        # 若桌子貼近畫面右邊界且形狀偏縱向，判為右側直向桌（椅子靠左側排列）
        is_vertical = (x2 >= img_w * 0.92) and (bh >= bw * 0.85)
        # 依照片相對位置等比例映射至 2D 畫布中心
        stage_cx = SAFE_X_MIN + 70 + (cx / img_w) * (SAFE_X_MAX - SAFE_X_MIN - 140)
        stage_cy = SAFE_Y_MIN + 50 + (cy / img_h) * (SAFE_Y_MAX - SAFE_Y_MIN - 100)
        tbl_nodes.append({
            "id": t["id"],
            "label": t["id"],
            "cam_box": t["box"],
            "cam_cx": cx,
            "cam_cy": cy,
            "vertical": is_vertical,
            "cx": stage_cx,
            "cy": stage_cy,
            "seats": [],
        })

    for ch in chairs:
        bx1, by1, bx2, by2 = ch["box"]
        scx = (bx1 + bx2) / 2.0
        scy = (by1 + by2) / 2.0
        best_tbl = min(tbl_nodes, key=lambda t: math.hypot(scx - t["cam_cx"], scy - t["cam_cy"]))
        best_tbl["seats"].append({"box": ch["box"], "scx": scx, "scy": scy})

    # 移除沒有任何椅子歸屬的零散遠景桌框
    tbl_nodes = [t for t in tbl_nodes if t["seats"]]
    for idx, t in enumerate(tbl_nodes, start=1):
        t["id"] = f"T{idx}"
        t["label"] = f"T{idx}"

    # 2. 依歸屬椅子數計算每張 2D 桌子的實際長寬與包圍盒（含椅子與走道留白）
    for t in tbl_nodes:
        if t["vertical"]:
            t["left_seats"] = sorted([s for s in t["seats"] if s["scx"] <= t["cam_cx"]], key=lambda s: s["scy"])
            t["right_seats"] = sorted([s for s in t["seats"] if s["scx"] > t["cam_cx"]], key=lambda s: s["scy"])
            rows = max(2, len(t["left_seats"]), len(t["right_seats"]))
            t["w"] = TABLE_THICKNESS
            t["h"] = max(100, rows * (chair_h + CHAIR_GAP) + 12)
            t["pad_l"] = (chair_w + 8) if t["left_seats"] else 0
            t["pad_r"] = (chair_w + 8) if t["right_seats"] else 0
            t["pad_t"] = 0
            t["pad_b"] = 0
        else:
            t["top_seats"] = sorted([s for s in t["seats"] if s["scy"] < t["cam_cy"]], key=lambda s: s["scx"])
            t["bot_seats"] = sorted([s for s in t["seats"] if s["scy"] >= t["cam_cy"]], key=lambda s: s["scx"])
            cols = max(2, len(t["top_seats"]), len(t["bot_seats"]))
            t["w"] = max(110, cols * (chair_w + CHAIR_GAP) + 12)
            t["h"] = TABLE_THICKNESS
            t["pad_l"] = 0
            t["pad_r"] = 0
            t["pad_t"] = (chair_h + 8) if t["top_seats"] else 0
            t["pad_b"] = (chair_h + 8) if t["bot_seats"] else 0

        t["x"] = max(SAFE_X_MIN + t["pad_l"], min(SAFE_X_MAX - t["w"] - t["pad_r"], t["cx"] - t["w"] / 2.0))
        t["y"] = max(SAFE_Y_MIN + t["pad_t"], min(SAFE_Y_MAX - t["h"] - t["pad_b"], t["cy"] - t["h"] / 2.0))

    # 3. 確定性桌群防碰撞分離：把每桌含椅子的完整外框推開至少 20 px 走道，保證 0 重疊
    aisle_gap = 20
    for _ in range(40):
        moved = False
        for i in range(len(tbl_nodes)):
            for j in range(i + 1, len(tbl_nodes)):
                a, b = tbl_nodes[i], tbl_nodes[j]
                ax1, ay1 = a["x"] - a["pad_l"], a["y"] - a["pad_t"]
                ax2, ay2 = a["x"] + a["w"] + a["pad_r"], a["y"] + a["h"] + a["pad_b"]
                bx1, by1 = b["x"] - b["pad_l"], b["y"] - b["pad_t"]
                bx2, by2 = b["x"] + b["w"] + b["pad_r"], b["y"] + b["h"] + b["pad_b"]

                acx, acy = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
                bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                ox = ((ax2 - ax1) + (bx2 - bx1)) / 2.0 + aisle_gap - abs(bcx - acx)
                oy = ((ay2 - ay1) + (by2 - by1)) / 2.0 + aisle_gap - abs(bcy - acy)
                if ox > 0 and oy > 0:
                    moved = True
                    if ox < oy:
                        push = (1 if bcx >= acx else -1) * (ox / 2.0 + 0.5)
                        a["x"] -= push
                        b["x"] += push
                    else:
                        push = (1 if bcy >= acy else -1) * (oy / 2.0 + 0.5)
                        a["y"] -= push
                        b["y"] += push
                    for node in (a, b):
                        node["x"] = max(
                            SAFE_X_MIN + node["pad_l"],
                            min(SAFE_X_MAX - node["w"] - node["pad_r"], node["x"]),
                        )
                        node["y"] = max(
                            SAFE_Y_MIN + node["pad_t"],
                            min(SAFE_Y_MAX - node["h"] - node["pad_b"], node["y"]),
                        )
        if not moved:
            break

    # 4. 依每桌最終位置等距排布椅子，輸出固定 seats 與 tables
    out_tables = []
    out_seats = []
    seat_seq = 1

    for t in tbl_nodes:
        tx = round(t["x"])
        ty = round(t["y"])
        tw = round(t["w"])
        th = round(t["h"])
        out_tables.append({
            "id": f"tbl_{t['id'].lower()}",
            "shape": "rect",
            "x": tx,
            "y": ty,
            "w": tw,
            "h": th,
            "angle": 0,
            "label": t["label"],
            "has_outlet": False,
        })

        slot_num = 1
        if t["vertical"]:
            for side_list, cx_pos, angle in (
                (t["left_seats"], tx - chair_w - 6, 270),
                (t["right_seats"], tx + tw + 6, 90),
            ):
                if not side_list:
                    continue
                total_h = len(side_list) * chair_h + (len(side_list) - 1) * CHAIR_GAP
                start_y = ty + (th - total_h) / 2.0
                for idx, item in enumerate(side_list):
                    bx1, by1, bx2, by2 = [round(v) for v in item["box"]]
                    sy = round(start_y + idx * (chair_h + CHAIR_GAP))
                    out_seats.append({
                        "id": f"S{seat_seq:02d}",
                        "label": f"{t['id']}-{slot_num}",
                        "points": [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]],
                        "layout": {
                            "x": round(cx_pos),
                            "y": sy,
                            "table_id": t["id"],
                            "angle": angle,
                        },
                    })
                    seat_seq += 1
                    slot_num += 1
        else:
            for side_list, cy_pos, angle in (
                (t["top_seats"], ty - chair_h - 6, 0),
                (t["bot_seats"], ty + th + 6, 180),
            ):
                if not side_list:
                    continue
                total_w = len(side_list) * chair_w + (len(side_list) - 1) * CHAIR_GAP
                start_x = tx + (tw - total_w) / 2.0
                for idx, item in enumerate(side_list):
                    bx1, by1, bx2, by2 = [round(v) for v in item["box"]]
                    sx = round(start_x + idx * (chair_w + CHAIR_GAP))
                    out_seats.append({
                        "id": f"S{seat_seq:02d}",
                        "label": f"{t['id']}-{slot_num}",
                        "points": [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]],
                        "layout": {
                            "x": sx,
                            "y": round(cy_pos),
                            "table_id": t["id"],
                            "angle": angle,
                        },
                    })
                    seat_seq += 1
                    slot_num += 1

    return out_tables, out_seats, chair_w, chair_h


def verify_zero_overlap(out_tables: list[dict], out_seats: list[dict], chair_w: int, chair_h: int) -> int:
    """驗證所有 2D 座位之間完全不重疊，回傳重疊對數（目標為 0）。"""
    overlaps = 0
    for i in range(len(out_seats)):
        a = out_seats[i]["layout"]
        for j in range(i + 1, len(out_seats)):
            b = out_seats[j]["layout"]
            if (
                a["x"] < b["x"] + chair_w
                and a["x"] + chair_w > b["x"]
                and a["y"] < b["y"] + chair_h
                and a["y"] + chair_h > b["y"]
            ):
                overlaps += 1
    return overlaps


def upload_mvp_layout(restaurant_id: str, config: dict) -> None:
    """將鎖定好的桌子與座位一次寫入 Firestore，並清除舊的殘留座位。"""
    import firebase_sync

    rest = firebase_sync.init_firebase(restaurant_id=restaurant_id)
    # 先清空舊座位（包含過去測試遺留的 live_ 座位）
    for doc in rest.collection("seats").stream():
        doc.reference.delete()

    rest.set({
        "tables": config["tables"],
        "auto_tables": [],
        "camera_status": None,
        "last_heartbeat": None,
    }, merge=True)

    for seat in config["seats"]:
        (x1, y1), _, (x2, y2), _ = seat["points"]
        rest.collection("seats").document(seat["id"]).set({
            "label": seat["label"],
            "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "layout": seat["layout"],
            "status": False,
        })
    print(f"已同步鎖定格局至 Firestore：restaurants/{restaurant_id}（{len(config['tables'])} 桌、{len(config['seats'])} 席）")


def parse_args():
    parser = argparse.ArgumentParser(description="從單張空場圖或影片第 0 幀建立鎖定版 2D 座位配置。")
    parser.add_argument("--source", type=Path, required=True, help="空場照片或測試影片路徑")
    parser.add_argument("--frame-index", type=int, default=0, help="若為影片，擷取第幾幀作為空場基準（預設 0）")
    parser.add_argument("--model", default="yolov8m.pt", help="YOLO 偵測模型（預設 yolov8m.pt）")
    parser.add_argument("--chair-conf", type=float, default=0.20, help="椅子偵測信心門檻")
    parser.add_argument("--table-conf", type=float, default=0.20, help="桌子偵測信心門檻")
    parser.add_argument("--output", type=Path, default=Path("mvp_seats.json"), help="輸出固定座位設定檔路徑")
    parser.add_argument("--upload", action="store_true", help="同步將鎖定格局寫入 Firestore")
    parser.add_argument("--restaurant-id", default="ui_dev", help="Firestore 餐廳文件 ID（預設 ui_dev）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = _load_reference_frame(args.source, args.frame_index)
    tables, chairs, img_w, img_h = detect_empty_scene(frame, args.model, args.chair_conf, args.table_conf)
    out_tables, out_seats, chair_w, chair_h = build_2d_floorplan(tables, chairs, img_w, img_h)
    overlaps = verify_zero_overlap(out_tables, out_seats, chair_w, chair_h)

    config = {
        "version": 1,
        "source": str(args.source.name),
        "image_size": {"width": img_w, "height": img_h},
        "tables": out_tables,
        "seats": out_seats,
    }
    args.output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"建圖完成：{args.output}（解析度 {img_w}x{img_h}，{len(out_tables)} 張桌、{len(out_seats)} 張椅，2D 重疊數={overlaps}）")

    if args.upload:
        upload_mvp_layout(args.restaurant_id, config)


if __name__ == "__main__":
    main()
