# RealSense D455 实时画面查看指南

## 设备

- **相机**: Intel RealSense D455 (序列号 `241122302552`)
- **彩色流节点**: `/dev/video16` (YUYV 4:2:2, 原生 `640×480 @30fps`)
- **深度流节点**: `/dev/video4` (Z16, `640×480 @30fps`)
- **显示**: `DISPLAY=:1` (X 会话在 :1,不是 :0)

## 相机占用冲突

D455 的 UVC 节点**不支持多进程同时打开同一流**。两类常驻进程会独占 `/dev/video*`:

| 进程 | 占用 | 说明 |
|------|------|------|
| `realsense_depth_zmq_pub.py` (PID 见 `ps`) | `/dev/video4/5/14/15/16/17` | ZMQ publisher,把深度+彩色发到 `tcp://localhost:5562` |
| `descfly_infer_mam.py` / `descfly_infer.py` | `/dev/video0/16/17` | 部署推理进程,直接开相机喂模型 |

任一进程在跑时,`ffplay /dev/video16` 会报:
```
xioctl(VIDIOC_S_FMT) failed, errno=16 Device or resource busy
```

**解决办法**:
- A. 先 `kill <pid>` 释放相机 → ffplay → 看完再重启对应进程。
- B. 若是 ZMQ publisher 在跑,可订阅 `tcp://localhost:5562` 拿 `msgpack` 帧,不碰设备节点。

查谁在占用:
```bash
fuser -v /dev/video*
```

## ffplay 实时查看命令

### 基础(原生 640×480)
```bash
DISPLAY=:1 ffplay -f v4l2 -input_format yuyv422 -video_size 640x480 -framerate 30 /dev/video16
```

### 匹配 deployment 保存帧(third_raw: 672×376)
部署 rollout 里 `third_raw/000xxx.jpg` 的尺寸是 `672×376`(W×H),由 `cv2.resize(640×480 → 672×376)` 得到(`scripts/tools/inspect_training_episode.py:372`)。想看和保存帧一模一样的画面:
```bash
DISPLAY=:1 ffplay -f v4l2 -input_format yuyv422 -video_size 640x480 -framerate 30 \
  -i /dev/video16 -vf "scale=672:376,format=yuv420p" -x 672 -y 376
```

### 匹配模型真实输入(224×224)
QwenFast 框架训练时 `obs_image_size: [224, 224]`,用 `PIL.Image.resize` **纯缩放不裁剪**(`starVLA/training/trainer_utils/trainer_tools.py:139`),把 `640×480` 非等比拉成 1:1。想看模型"眼中的画面":
```bash
DISPLAY=:1 ffplay -f v4l2 -input_format yuyv422 -video_size 640x480 -framerate 30 \
  -i /dev/video16 -vf scale=224:224
```

### 深度流(灰度可视化, 16-bit → 8-bit)
```bash
DISPLAY=:1 ffplay -f v4l2 -input_format z16 -video_size 640x480 -framerate 30 \
  -i /dev/video4 -vf "format=gray8,split[a][b];[b]histeq[v];[a][v]overlay"
```

## 各模型/框架的图像尺寸对照

| 模型 / 框架 | 训练 resize | 来源 |
|-------------|------------|------|
| QwenFast (`starVLA/.../QwenFast.py`) | `[224, 224]` PIL resize, 无 crop | `examples/Franka/train_files/starvla_cotrain_franka_pickup_qwenfast*.yaml:46` |
| QwenCATok | 同 QwenFast(`[224,224]`),deployment 保存帧为 `672×376` | `QwenCATok.py` + rollout `third_raw/` |
| liyanbang100k (diffusion_policy + DINOv2) | `image_size: 252` | `models/liyanbang100k/config.yaml:30` |

> deployment 阶段保存到 `rolloutXXX/third_raw/` 的 jpg 是 `672×376` 的 converted frame;**不是**模型输入。模型真正吃的是把这一帧(或原生 640×480)再 resize 到对应训练尺寸。

## 从 ZMQ 流取一帧(不抢相机)

publisher 运行时,可用订阅方式拿帧(`msgpack` + `msgpack_numpy`):
```python
import zmq, msgpack, msgpack_numpy as m, numpy as np, cv2
m.patch()
ctx = zmq.Context.instance(); s = ctx.socket(zmq.SUB)
s.setsockopt(zmq.SUBSCRIBE, b""); s.setsockopt(zmq.CONFLATE, 1)
s.connect("tcp://localhost:5562")
msg = msgpack.unpackb(s.recv(), object_hook=m.decode, raw=False)
color = np.asarray(msg["color"])      # (240,320,3) RGB
depth  = np.asarray(msg["depth"])     # (240,320) fp32 meters
cv2.imwrite("frame.png", cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
```

## 常见问题

- **ffplay 报 `Could not initialize SDL - No available video device`**: `DISPLAY` 设错了,本机 X 在 `:1` 而非 `:0`。
- **ffplay 报 `Device or resource busy`**: 相机被 publisher 或推理进程占着,见上文"相机占用冲突"。
- **画面发暗**: D455 默认自动曝光,可补光或在 publisher 里调 `rs.option.enable_auto_exposure` / `exposure`。
- **`-flags lowdelay` 报错**: 旧版 ffplay 不认该值,去掉即可。
