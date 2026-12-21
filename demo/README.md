# 边缘占用感知 Demo

这是一个最小可运行的原型，演示「教室监控 → 检测人 → 映射座位网格 → 输出 JSON 状态表」这条链路。核心是证明技术思路可落地，**不保存、不上传任何带人脸的原始帧**。

## 依赖安装

```bash
pip install -r requirements.txt
```

- **只想快速跑通、不想装 YOLO**：只需要 `opencv-python`（运动检测后端）。
- **想用更准的 YOLO 检测**：再装 `ultralytics`（首次运行会自动下载 `yolov8n.pt` 轻量模型）。

## 快速开始

```bash
# YOLO 后端（默认）
python detect_occupancy.py --config config.json --source your_video.mp4 --out result.json

# 运动检测后端（仅需 opencv）
python detect_occupancy.py --config config.json --source your_video.mp4 --backend motion --out result.json

# 单张图片
python detect_occupancy.py --config config.json --source photo.jpg --backend yolo --out result.json
```

`--source` 可以是视频文件路径、图片路径，或摄像头索引（如 `0`）。

## 座位网格配置（config.json）

每个座位用一个四边形 `polygon` 表示（4 个顶点像素坐标，顺时针/逆时针均可），并可选 `has_socket` 标记是否有插座：

```json
{
  "room": "东教101",
  "smoothing_frames": 5,
  "seats": [
    {"id": "A1", "polygon": [[100, 250], [280, 250], [280, 340], [100, 340]], "has_socket": true}
  ]
}
```

| 字段 | 说明 |
|---|---|
| `room` | 教室名（仅用于输出标识） |
| `smoothing_frames` | 时间平滑窗口：连续 N 帧一致才翻转状态，防闪烁 |
| `seats[].id` | 座位号，如 A1 |
| `seats[].polygon` | 座位四边形，4 个 `[x, y]` 顶点 |
| `seats[].has_socket` | 是否带插座（可选） |

### 如何得到座位四角坐标

用标定模式，在画面里点击每个座位的四角，脚本会打印像素坐标：

```bash
python detect_occupancy.py --source your_video.mp4 --mark
```

> 需要本地有图形界面（GUI）。点击座位四角记录坐标，按 `Esc` 退出，坐标会打印到终端，再按顺序填进 `config.json`。

## 输出结果

输出是一个 JSON 座位状态表，例如：

```json
{
  "room": "东教101",
  "backend": "motion",
  "timestamp": "2026-12-21 12:00:00",
  "summary": {"total": 12, "occupied": 3, "empty": 7, "unknown": 2},
  "seats": [
    {"id": "A1", "occupied": true, "has_socket": true},
    {"id": "A2", "occupied": false, "has_socket": false}
  ]
}
```

`occupied` 取值：`true` 有人、`false` 空、`null` 未知（拍不到/刚开始几帧不硬报）。

## 隐私说明

脚本只输出「座位号 → 有人/空/未知」的状态，不保存原始视频帧、不做人脸识别、不追踪个人身份。这正是方案里「边缘处理：可识别的图像从未离开摄像头」的落地体现。

## 已知限制（对应下一步）

- YOLO 默认用轻量 `yolov8n.pt`，检测精度受遮挡、逆光影响；
- 运动检测后端无法区分「人」和「移动的物体」，仅作快速演示；
- 座位多边形需针对每间教室的摄像头视角单独标定。
