"""Associate detections across frames for the live camera view."""

from collections import deque
from dataclasses import dataclass, field
from math import hypot

from pose_seat_detection import SEAT_OVERLAP_THRESHOLD, SeatState, compute_iou, seat_overlap_ratio


CHAIR_GRACE_SECONDS = 3.0
MOTION_WINDOW_SECONDS = 0.5
# [個人擴充 #6] 雙來源座位池參數：坐姿靜止滿 3 秒反推隱藏座位，人離開後保留記憶以正確回報空位
INFER_SEAT_SECONDS = 3.0
INFER_SEAT_KEEP_SECONDS = 120.0
INFER_CANDIDATE_GRACE = 1.0


def match_boxes(previous, current, minimum_iou):
    """Match each detection to at most one previous box, highest overlap first."""
    pairs = []
    for previous_index, old_box in enumerate(previous):
        for current_index, new_box in enumerate(current):
            iou = compute_iou(old_box, new_box)
            if iou >= minimum_iou:
                pairs.append((iou, previous_index, current_index))

    matches = {}
    used = set()
    for _, previous_index, current_index in sorted(pairs, reverse=True):
        if previous_index not in used and current_index not in matches:
            matches[current_index] = previous_index
            used.add(previous_index)
    return matches


@dataclass
class LiveSeat:
    id: str
    box: tuple
    last_evidence: float
    visible: bool = True
    state: SeatState = field(default_factory=SeatState)
    # [個人擴充 #6] 標記此座位是否由坐姿人體反推建立（離座後保留為空位，不立即移除）
    inferred: bool = False

    def as_seat(self):
        x1, y1, x2, y2 = self.box
        return {
            "id": self.id,
            "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        }


class LiveSeats:
    def __init__(self):
        self.seats = []
        self.next_id = 1
        # [個人擴充 #6] 追蹤尚未匹配椅框的靜止坐姿候選人: list[dict(box, since, last_seen)]
        self._sitter_candidates = []

    def update_boxes(self, boxes, now, width, height):
        current = []
        for box in boxes:
            x1, y1, x2, y2 = map(round, box)
            clipped = (
                max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2)
            )
            if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                current.append(clipped)

        matches = match_boxes([seat.box for seat in self.seats], current, 0.35)
        for seat in self.seats:
            seat.visible = False
        for index, box in enumerate(current):
            if index in matches:
                seat = self.seats[matches[index]]
                seat.box = box
                seat.last_evidence = now
                seat.visible = True
            else:
                self.seats.append(LiveSeat(f"seat_{self.next_id}", box, now))
                self.next_id += 1

    # [個人擴充 #6] 由靜止坐姿人體反推被遮擋的椅子或沙發卡座（含空間去重與 3 秒靜止防呆）
    def infer_seats_from_sitters(self, person_boxes, standing, moving, now, width, height):
        """若坐姿人體靜止滿 INFER_SEAT_SECONDS 且未重疊既有座位，自動註冊為占用座位。

        回傳新增的 LiveSeat 清單。
        """
        unmatched_lower = []
        for idx, pbox in enumerate(person_boxes):
            if standing[idx] or (moving is not None and moving[idx]):
                continue
            px1, py1, px2, py2 = pbox
            if px2 <= px1 or py2 <= py1:
                continue
            # 若此人已覆蓋到既有座位，直接歸屬既有座位，不重複建立
            already_matched = any(
                seat_overlap_ratio(pbox, seat.box) >= SEAT_OVERLAP_THRESHOLD
                or compute_iou(pbox, seat.box) >= 0.2
                for seat in self.seats
            )
            if already_matched:
                continue
            # 取人體框下半部 58% 作為被遮擋椅子的推論區域
            sy1 = round(py1 + (py2 - py1) * 0.42)
            lower = (
                max(0, round(px1)),
                max(0, min(height - 2, sy1)),
                min(width - 1, round(px2)),
                min(height - 1, round(py2)),
            )
            if lower[0] < lower[2] and lower[1] < lower[3]:
                unmatched_lower.append(lower)

        # 與上一幀的靜止坐姿候選人配對
        prev_boxes = [c["box"] for c in self._sitter_candidates]
        matches = match_boxes(prev_boxes, unmatched_lower, 0.35)
        next_candidates = []
        used_prev = set()
        added = []

        for idx, lower in enumerate(unmatched_lower):
            if idx in matches:
                prev_idx = matches[idx]
                used_prev.add(prev_idx)
                cand = self._sitter_candidates[prev_idx]
                cand["box"] = lower
                cand["last_seen"] = now
                if now - cand["since"] >= INFER_SEAT_SECONDS:
                    new_seat = LiveSeat(
                        id=f"seat_{self.next_id}",
                        box=lower,
                        last_evidence=now,
                        visible=True,
                        state=SeatState(occupied=True, candidate=True, since=now),
                        inferred=True,
                    )
                    self.next_id += 1
                    self.seats.append(new_seat)
                    added.append(new_seat)
                else:
                    next_candidates.append(cand)
            else:
                next_candidates.append({"box": lower, "since": now, "last_seen": now})

        # 短暫漏檢 1 秒內的候選人先保留，避免單幀閃失重置
        for prev_idx, cand in enumerate(self._sitter_candidates):
            if prev_idx not in used_prev and now - cand["last_seen"] < INFER_CANDIDATE_GRACE:
                next_candidates.append(cand)

        self._sitter_candidates = next_candidates
        return added

    def update_occupancy(self, detections, now, occupy_seconds, empty_seconds):
        active = []
        for seat, detected in zip(self.seats, detections):
            if detected:
                seat.last_evidence = now
            # [個人擴充 #6] 由坐姿反推的座位在人離開後也允許進入無人倒數，翻轉為 available 並保留記憶
            if seat.visible or detected or seat.inferred:
                seat.state.update(detected, now, occupy_seconds, empty_seconds)
            else:
                # A hidden chair without a matched sitter gives no evidence of vacancy.
                seat.state.candidate = None
            keep_limit = INFER_SEAT_KEEP_SECONDS if seat.inferred else CHAIR_GRACE_SECONDS
            if now - seat.last_evidence < keep_limit:
                active.append((seat, detected))
        self.seats = [seat for seat, _ in active]
        return active


class PersonMotion:
    def __init__(self, threshold):
        self.threshold = threshold
        self.boxes = []
        self.histories = []
        # [個人擴充 #7] 支援 ByteTrack 穩定追蹤 ID 歷史表，避免遮擋時以 IoU 配對錯人
        self.id_histories = {}

    def update(self, boxes, now, track_ids=None):
        if track_ids is not None and len(track_ids) == len(boxes):
            moving = []
            active_ids = set()
            for track_id, (x1, y1, x2, y2) in zip(track_ids, boxes):
                active_ids.add(track_id)
                history = self.id_histories.setdefault(track_id, deque())
                x, y, height = (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1
                history.append((now, x, y, height))
                while len(history) > 1 and now - history[1][0] >= MOTION_WINDOW_SECONDS:
                    history.popleft()
                previous_time, previous_x, previous_y, previous_height = history[0]
                moving.append(
                    MOTION_WINDOW_SECONDS / 2 <= now - previous_time <= MOTION_WINDOW_SECONDS * 2
                    and hypot(x - previous_x, y - previous_y)
                    >= self.threshold * (height + previous_height) / 2
                )
            # 清除超過 5 秒未再出現的舊 ByteTrack ID
            for stale_id in [tid for tid, h in self.id_histories.items() if tid not in active_ids and now - h[-1][0] > 5.0]:
                del self.id_histories[stale_id]
            return moving

        matches = match_boxes(self.boxes, boxes, 0.2)
        histories = []
        moving = []
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            history = self.histories[matches[index]] if index in matches else deque()
            x, y, height = (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1
            history.append((now, x, y, height))
            while len(history) > 1 and now - history[1][0] >= MOTION_WINDOW_SECONDS:
                history.popleft()
            previous_time, previous_x, previous_y, previous_height = history[0]
            moving.append(
                MOTION_WINDOW_SECONDS / 2 <= now - previous_time <= MOTION_WINDOW_SECONDS * 2
                and hypot(x - previous_x, y - previous_y)
                >= self.threshold * (height + previous_height) / 2
            )
            histories.append(history)
        self.boxes = boxes
        self.histories = histories
        return moving
