# 示例数据说明

把你自己录制的一段教室监控画面（视频 `.mp4` 或图片 `.jpg`）放到这个目录，然后在上一级目录执行：

```bash
# 视频
python detect_occupancy.py --config config.json --source sample_data/classroom.mp4 --out result.json

# 或图片
python detect_occupancy.py --config config.json --source sample_data/classroom.jpg --out result.json
```

> 出于隐私考虑，仓库不内置真实监控画面。请使用你自己拍摄的、不含可识别人脸信息的测试素材。
