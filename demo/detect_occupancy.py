#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
教室自习空间占用感知 · 边缘推理 Demo

功能：输入一段监控视频或一张图片，检测画面里的人，映射到座位网格，
      输出「座位号 → 有人/空/未知」的 JSON 状态表。

隐私原则：只输出座位状态，不保存、不上传任何带人脸的原始帧。

两条检测后端，二选一：
  1. yolo    —— 基于 ultralytics YOLO（person 检测），更准，需要安装 ultralytics
  2. motion  —— 基于 OpenCV 背景减除（运动检测），零深度学习依赖，仅需 opencv

用法示例：
  # YOLO 后端
  python detect_occupancy.py --config config.json --source video.mp4 --out result.json

  # 运动检测后端（无 GPU / 不想装 YOLO）
  python detect_occupancy.py --config config.json --source video.mp4 --backend motion

  # 单张图片
  python detect_occupancy.py --config config.json --source photo.jpg --out result.json

  # 标定辅助：打开画面，鼠标点击打印像素坐标（用于手填 config.json 的座位多边形）
  python detect_occupancy.py --source video.mp4 --mark
"""

import argparse
import json
import sys
import time
from collections import deque

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 座位网格
# ---------------------------------------------------------------------------

def load_config(path):
    """读取座位网格配置。config.json 结构见 demo/README.md。"""
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if "seats" not in cfg or not cfg["seats"]:
        raise ValueError("config.json 中缺少 seats 字段或为空")
    return cfg


def seat_polygons(cfg):
    """返回 [(seat_id, np.ndarray(polygon), has_socket), ...]"""
    out = []
    for s in cfg["seats"]:
        poly = np.array(s["polygon"], dtype=np.float32)
        out.append((s["id"], poly, s.get("has_socket", False)))
    return out


def locate_seat(polygons, point):
    """判断一个落脚点落在哪个座位多边形内，返回座位 id 或 None。"""
    for sid, poly, _ in polygons:
        if cv2.pointPolygonTest(poly, point, False) >= 0:
            return sid
    return None


# ---------------------------------------------------------------------------
# 检测后端
# ---------------------------------------------------------------------------

class YoloBackend:
    """YOLO person 检测：返回每个人的落脚点（检测框底边中点）。"""

    def __init__(self):
        from ultralytics import YOLO  # 延迟导入，未安装时给出友好提示
        self.model = YOLO("yolov8n.pt")  # 轻量模型，首次运行会自动下载

    def persons(self, frame):
        results = self.model(frame, verbose=False)
        points = []
        for r in results:
            for box in r.boxes:
                if int(box.cls) != 0:  # COCO 中 0 = person
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                # 落脚点取底边中点，更接近身体坐落在座位上的位置
                points.append(((x1 + x2) / 2.0, y2))
        return points


class MotionBackend:
    """OpenCV 背景减除运动检测：返回每个运动前景团块的底边中点。"""

    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=40)
        self.min_area = 1500  # 过滤掉过小的噪点团块

    def persons(self, frame):
        fg = self.bg.apply(frame)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        points = []
        for c in contours:
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            points.append((x + w / 2.0, y + h))
        return points


# ---------------------------------------------------------------------------
# 时间平滑
# ---------------------------------------------------------------------------

class Smoother:
    """连续 N 帧一致才翻转状态，防止检测闪烁。"""

    def __init__(self, seat_ids, window=5):
        self.window = max(1, window)
        self.history = {sid: deque(maxlen=self.window) for sid in seat_ids}
        self.state = {sid: None for sid in seat_ids}  # None = 未知

    def update(self, seat_ids, occupied_ids):
        occupied = set(occupied_ids)
        for sid in seat_ids:
            self.history[sid].append(sid in occupied)
            h = self.history[sid]
            # 只有窗口满且连续一致才翻转状态，防闪烁；窗口未满先标未知，不硬报
            if len(h) == self.window:
                if all(v is True for v in h):
                    self.state[sid] = True
                elif all(v is False for v in h):
                    self.state[sid] = False
                # 结果不一致 → 保持上一状态，不翻转
        return self.state


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def process_frame(frame, polygons, backend, smoother, seat_ids):
    points = backend.persons(frame)
    occupied_ids = []
    for pt in points:
        sid = locate_seat(polygons, pt)
        if sid is not None:
            occupied_ids.append(sid)
    state = smoother.update(seat_ids, occupied_ids)
    return state, points


def build_result(cfg, source, backend_name, smoother, seat_ids):
    result = {
        "room": cfg.get("room", "unknown"),
        "source": source,
        "backend": backend_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "smoothing_frames": smoother.window,
        "seats": [],
        "summary": {"total": 0, "occupied": 0, "empty": 0, "unknown": 0},
    }
    for sid, poly, has_socket in cfg["seats"]:
        st = smoother.state.get(sid, None)
        entry = {"id": sid, "occupied": st, "has_socket": has_socket}
        result["seats"].append(entry)
        if st is True:
            result["summary"]["occupied"] += 1
        elif st is False:
            result["summary"]["empty"] += 1
        else:
            result["summary"]["unknown"] += 1
        result["summary"]["total"] += 1
    return result


def run_video(cfg, polygons, backend, backend_name, source, out, frames_limit):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")
    seat_ids = [s["id"] for s in cfg["seats"]]
    smoother = Smoother(seat_ids, cfg.get("smoothing_frames", 5))

    frame_count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        process_frame(frame, polygons, backend, smoother, seat_ids)
        frame_count += 1
        if frames_limit and frame_count >= frames_limit:
            break
    cap.release()

    result = build_result(cfg, source, backend_name, smoother, seat_ids)
    result["frames_processed"] = frame_count
    _save(result, out)
    _print_summary(result)


def run_image(cfg, polygons, backend, backend_name, source, out):
    frame = cv2.imread(source)
    if frame is None:
        raise RuntimeError(f"无法读取图片: {source}")
    seat_ids = [s["id"] for s in cfg["seats"]]
    smoother = Smoother(seat_ids, 1)  # 单帧不触发平滑
    process_frame(frame, polygons, backend, smoother, seat_ids)
    result = build_result(cfg, source, backend_name, smoother, seat_ids)
    _save(result, out)
    _print_summary(result)


def _save(result, out):
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n结果已写入: {out}")


def _print_summary(result):
    s = result["summary"]
    print(f"\n=== {result['room']} 占用状态 ({result['backend']}) ===")
    print(f"总座位 {s['total']} | 有人 {s['occupied']} | 空 {s['empty']} | 未知 {s['unknown']}")
    for seat in result["seats"]:
        mark = {True: "有人", False: "空", None: "未知"}[seat["occupied"]]
        socket = "🔌" if seat["has_socket"] else "  "
        print(f"  {seat['id']:>4}  {mark}  {socket}")


def run_mark(source):
    """标定辅助：打开画面，鼠标点击打印像素坐标。"""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("无法读取第一帧")

    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
            print(f"座位角点 {len(pts)}: ({x}, {y})")

    win = "标定（点击座位四角，Esc 退出）"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    print("点击座位四角记录坐标，按 Esc 退出。退出后坐标已打印在上方。")
    while True:
        disp = frame.copy()
        for p in pts:
            cv2.circle(disp, p, 4, (0, 0, 255), -1)
        cv2.imshow(win, disp)
        if cv2.waitKey(20) & 0xFF == 27:  # Esc
            break
    cv2.destroyAllWindows()
    if pts:
        print(f"\n共 {len(pts)} 个角点，请按顺序填入 config.json 的 polygon 字段：")
        print(json.dumps(pts))


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="教室自习空间占用感知 Demo")
    parser.add_argument("--config", default="config.json", help="座位网格配置 (默认 config.json)")
    parser.add_argument("--source", required=True, help="视频路径 / 图片路径 / 摄像头索引(如 0)")
    parser.add_argument("--backend", choices=["yolo", "motion"], default="yolo",
                        help="检测后端：yolo(默认) 或 motion(仅需 opencv)")
    parser.add_argument("--out", default="result.json", help="输出 JSON 路径")
    parser.add_argument("--frames", type=int, default=None, help="最多处理的帧数（默认处理完整个视频）")
    parser.add_argument("--mark", action="store_true", help="标定模式：点击画面记录座位角点坐标")
    args = parser.parse_args()

    if args.mark:
        run_mark(args.source)
        return

    cfg = load_config(args.config)
    polygons = seat_polygons(cfg)

    if args.backend == "yolo":
        backend = YoloBackend()
    else:
        backend = MotionBackend()

    # 判断是图片还是视频
    src = str(args.source)
    is_image = src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    if is_image:
        run_image(cfg, polygons, backend, args.backend, src, args.out)
    else:
        run_video(cfg, polygons, backend, args.backend, src, args.out, args.frames)


if __name__ == "__main__":
    main()
