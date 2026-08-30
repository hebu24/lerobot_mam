# mam_infer_tmp：STPM + MAM 真机推理

本目录沿用 `dp_infer_tmp` 的 websocket、真机状态对齐、FR3 IK、轨迹调度和安全检查，
但策略链路改为与 `train_mam.py` 对齐的：

```text
15 Hz 双相机/25D raw state history
  -> STPM checkpoint 预测当前 progress
  -> progress 在 get_control_reference 参考轨迹中定位
  -> long/short MAS value+mask（含 progress 列）
  -> MAM checkpoint（双 DINO + MAS encoder + ConditionalUnet1D + DDPM）
  -> 7D 物理动作 -> FR3 IK/真机执行
```

## 三个核心输入

启动 server 的同一条命令依次传入：

1. STPM checkpoint；
2. MAM checkpoint；
3. MAS 信息，即 `get_control_reference.py` 录制的一条轨迹 CSV 或其 session 目录。

当前训练 checkpoint 还需要两个不属于“三个任务信息”的模型资源：本地 DINO/CLIP 权重。
STPM 的 `config.yaml`、CLIP 路径和 state norm 通常从训练目录自动发现。

另有一个必须明确说明的训练契约：现有 MAM checkpoint 只保存 state q99 范围，**没有保存
action q01/q99**。因此 server 必须从训练用的 q99 preprocessed H5、原始数据集的
`meta/stats.json` 或 `action_norm.json` 取得同一组 action q01/q99，否则代码会 fail closed，
绝不会用真实 min/max 或猜测范围推理。

## 1. 录制 master reference

```bash
cd mam_infer_tmp
PY=~/miniforge3/envs/starVLA/bin/python

# 交互录制：r 开始、s 停止；相机可按现场需要启用
$PY scripts/tools/get_control_reference.py --hz 15

# 或固定录 30 秒
$PY scripts/tools/get_control_reference.py --duration-s 30 --hz 15
```

必须保留 CSV 中七个 `training_action_*` 字段。server 使用 `elapsed_s` 重采样到 15 Hz；
位置/夹爪线性插值，intrinsic XYZ 姿态用 Rotation/Slerp 插值。只含 raw EEF 而没有
training-aligned 字段的 CSV 会被拒绝。这个 CSV 是 raw 物理量的 7D master reference；
当前由 server 负责 action q99 归一化、增加 progress 并构造模型需要的 MAS。

## 2. 准备 action normalization

前六维 action 使用训练数据的 q01/q99 映射到 `[-1,1]`；第七维夹爪不归一化。可直接把
训练用的 q99 preprocessed H5 赋给 `ACTION_NORM`：

```bash
export ACTION_NORM=/path/to/franka_train_preprocessed.h5
```

也可导出一个小 JSON 后随 checkpoint 搬运：

```bash
$PY scripts/tools/export_action_norm.py \
  /path/to/franka_train_preprocessed.h5 \
  /path/to/mam_run/action_norm.json
export ACTION_NORM=/path/to/mam_run/action_norm.json
```

如果 MAM run 目录（`checkpoints/..`）已经有 `action_norm.json`，server 会自动发现。

## 3. 启动 server

```bash
cd mam_infer_tmp
export PY=~/miniforge3/envs/starVLA/bin/python
export ACTION_NORM=/path/to/action_norm.json  # 或 preprocessed H5

bash run_server.sh 10099 \
  /path/to/stpm_run/checkpoints/best.pt \
  /path/to/mam_run/checkpoints/100000.pt \
  /path/to/eef_gripper_records/eef_gripper_20260821_120000 \
  /path/to/dinov2-small
```

可选环境变量：

- `STPM_CONFIG=/path/to/stpm_run/config.yaml`：默认从 checkpoint 上两级自动找；
- `CLIP_PATH=/path/to/clip-vit-base-patch32`：覆盖 STPM config 中的路径；
- `STPM_STATE_NORM=/path/to/state_norm.json`：覆盖 STPM config 中的路径；
- `LONG_BACKWARD=0 LONG_FORWARD=16`：必须与 MAM 训练参数一致；
- `VISION_ENCODER=dino2`、`CHECKPOINT_KEY=ema_agent`；
- `OBS_HORIZON=2 PRED_HORIZON=16 ACT_HORIZON=15 POLICY_HZ=15`。

部署代码会从 checkpoint 自动推断 action/state 维度、UNet down dims、diffusion embedding、
MAS 1D/2D encoder、MAS feature dim 和 short horizon，并严格检查所有 checkpoint key；本版本只
接受当前对齐的 DINO + ConditionalUnet1D MAM checkpoint，误传 DP/DiT checkpoint 会在启动时拒绝。

## 4. 启动 client

```bash
# server 握手/假输入循环，不连 NUC 和相机
bash run_infer.sh DRY

# 真机
NUC_HOST=101.6.90.111 POLICY_PORT=10099 bash run_infer.sh
```

client 每个有效 15 Hz 帧都缓存双相机和 raw 25D state。发起一次推理时：MAM 获得最后
`obs_horizon=2` 帧；STPM 获得完整的 `n_obs_steps * frame_gap + 1` 帧，再按训练规则隔帧采样。
启动握手会校验 server 的 horizon、动作/状态维数、raw-state 契约和 STPM 历史长度。
state clip/normalize 由 server 使用 MAM checkpoint buffer 中的 q01/q99 范围完成；client 只用同一范围处理
四元数符号和记录 normalized state。

## 目录

```text
mam_infer_tmp/
├── run_server.sh
├── run_infer.sh
├── deployment/model_server/
│   ├── server_mam_policy.py
│   ├── mam_models/{mam_policy,stpm,trajectory,progress,vision_encoder,mas_encoder}.py
│   ├── dp_models/{conditional_unet1d,fr3_ik_solver}.py
│   └── tools/...
├── scripts/tools/
│   ├── descfly_infer_mam.py
│   ├── get_control_reference.py
│   └── export_action_norm.py
└── tests/
```

## 重要约束

- camera 顺序固定为 `[base/third-person, hand/wrist]`；STPM config camera name 会显式映射；
- real state 顺序固定为 qpos(9) + qvel(9) + tcp_pose(7)；包含 `goal_pos/is_grasped`
  的仿真 STPM checkpoint 与真机 25D state 不兼容，会拒绝启动/推理；
- action 前六维为绝对 EE pose（米 + intrinsic XYZ 弧度），第七维 `-1=闭合，+1=张开`；
- long window 的 backward/forward 长度不能从 adaptive-pooling checkpoint 权重反推，必须与训练命令一致；
- client 仍保留原 DP 部署里的相机同步、200 Hz 状态插值、过期 action 丢弃、IK 与连续 joint
  waypoint 限幅；policy-space 越界只记录诊断，结构/硬件错误 fail closed。

## Reference signal、Teach/Replay 和 state-progress 改造计划

> 状态：以下是已经复核过的实施计划，相关交互、Replay 和可变 signal 导出尚未实现。
> 当前可用命令仍以前面的“录制 master reference”章节为准。本文把需求中的 `reply`
> 统一解释为 **Replay（回放）**。

### 1. 已确认的当前契约

1.get_control_reference.py先得到完整状态 给stpm预测轨迹的progress
2.选择control_reference 类型
3.在8D trajectory上切片得到 control_reference
4.传给model

`get_control_reference.py` 写出的 CSV 不只有 7 列，但它包含完整的、逐时刻对齐的
`[T, 7]` 训练 action 格式：

```text
[x, y, z, rx, ry, rz, gripper]
```

- `xyz` 单位为米；`rx,ry,rz` 为 intrinsic XYZ 弧度；
- `gripper=-1` 表示闭合，`+1` 表示张开；
- CSV 保留 raw 物理量，不在 recorder 内归一化；
- server 使用训练数据的 action q01/q99 归一化前六维，夹爪不归一化；
- 当前相机视频随 `r/s` 开始和停止，与 Teach 状态独立；
- 当前 STPM 接收 25D raw state，并只向 server 返回当前最后一帧的 progress。

当前 MAM 的 MAS encoder 固定接收 8 维，而不是任意长度的紧凑 signal。当前仿真训练数据和
现有真机 loader 使用的格式为：

```text
normalized_action: [T, 7]
action_mask:       [T, 7]
p:                 linspace(0, 1, T)，T 至少为 2
mas_value:         concat(masked_normalized_action, p) -> [T, 8]
mas_mask:          concat(action_mask, p)              -> [T, 8]
```

注意：`mas_mask[:, 7]` 必须与 `mas_value[:, 7]` 使用同一个 progress，不能写成布尔常数 1；
补齐到轨迹末尾之后的 progress 为 1。long/short window 的截取和边界 padding 继续完全复用训练实现。

目标真机设计与仿真保持一致：control reference 的 action value/mask 直接赋给 MAS 的前七维，
第八维 reference progress 使用 `linspace(0,1,T)`。STPM 不生成 reference progress，而是根据
在线推理时实时缓存的视频/state 历史预测当前 `p_live`：

```text
p_ref = linspace(0, 1, T)
mas_value[t] = [control_reference_value[t,0:7], p_ref[t]]
mas_mask[t]  = [control_reference_mask[t,0:7],  p_ref[t]]

p_live = STPM(live_video_history, live_state_history, task)
anchor = argmin(abs(p_ref - p_live))
```

因此 reference MAS 的 shape、value/mask 以及 progress 生成方式都与仿真一致。Teach 后 Replay
得到的视频用于记录、同步检查或后续 STPM 数据评估，不参与 `p_ref` 的生成。

### 2. Signal 类型和输出定义

始终保留 `[T,7]` master reference，另外导出紧凑 signal 和模型可直接验证的 8D MAS；
不能破坏性删除 master reference 中的列。

| 选择 | Signal | 紧凑输出 | 7D action mask 语义 |
|---|---|---:|---|
| A | 3D point | `[K,3]`，K 个 `xyz` | 仅 K 个选中时刻的 `xyz=1` |
| B | Pose | `[K,7]`，K 个完整 pose | 仅 K 个选中时刻的七维均为 1 |
| C | 3D flow | `[T,3]`，完整 `xyz` 序列 | 所有时刻的 `xyz=1` |
| D | 7D flow | `[T,7]`，完整 7D 序列 | 所有时刻的七维均为 1 |
| E | 2D point | `[K,2]`，K 个 `xy` | 仅 K 个选中时刻的 `xy=1` |
| F | 2D flow | `[T,2]`，完整 `xy` 序列 | 所有时刻的 `xy=1` |

复核后，A、B、E 都必须询问点数 K。否则 E 和 F 都会退化为完整 `[T,2]`，无法区分
2D point 和 2D flow。这里的 `xy` 默认指机器人基坐标系中 action 的前两维；如果需求实际是
图像像素坐标 `uv`，需要另加相机标定、投影或跟踪链路，不能直接裁剪 action 得到。

点选择规则：

1. Teach 控制和原始状态记录保持脚本的安全默认 100 Hz，不能为了模型频率把 Teach 降到 15 Hz；
2. Teach 完成后再按模型 `policy_hz=15` 重采样 master trajectory；
3. 位置和夹爪线性插值，旋转继续使用 Slerp；
4. 按 `elapsed_s` 均匀选点，而不是按原始 CSV 行号；
5. `K>1` 时包含起点和终点，`K=1` 时选择终点；
6. 要求 `1 <= K <= T`，选点索引必须唯一。

当前训练中的 `points`、`3D_points` 和 `pose_motion_planning` 使用 retain ratio 随机选择行；
这里的均匀 K 点是推理阶段有意采用的新选点分布。最终 tensor shape、value/mask 和 progress
定义与仿真训练一致，差异仅在选点分布；必要时应使用同样的均匀选点规则重新训练或做消融验证。

“flow”在本计划中表示密集的绝对轨迹，不计算相邻帧差分。如果期望 velocity/delta flow，
必须先改变训练数据定义和归一化统计，不能只改推理端。

### 3. 交互和安全状态机

启动后先进行 signal 选择：

```text
请选择 signal 类型：
A. 3D point
B. Pose
C. 3D flow
D. 7D flow
E. 2D point
F. 2D flow
选择：A
请选择点数 K：4
```

同时提供 `--signal-type` 和 `--num-points`，方便 tmux 和可重复测试；非 TTY 缺少必需参数时
直接报错，不能静默选择默认 signal。

Teach 和视频采集改为两个明确阶段：

```text
选择 signal
  -> Teach 录制 7D master reference
  -> 停止并校验轨迹
  -> 再次询问用户是否 Replay
  -> 用户明确确认后低速 Replay，同时录制视频
  -> 对齐视频、state 和 reference 时间戳
  -> 生成 compact reference 与 model-ready MAS
```

Teach 完成后的提示必须明确，例如：

```text
Teach 已完成并通过轨迹检查。
是否 Replay 刚刚录制的轨迹并采集视频？
请确认工作区已清空、急停有人值守；输入 REPLAY 才继续：
```

- 只有用户在交互终端完整输入 `REPLAY` 才允许运动；回车、`y` 或无输入都视为拒绝；
- 拒绝 Replay 时仍保存 master/compact reference，并可用 `linspace` 生成最终 MAS，但不生成
  Replay 视频；
- 不能提供绕过二次确认的无人值守 `--yes-replay`；
- Replay 复用 client 已有的 FR3 IK、起点漂移、关节跳变、速度和 waypoint 限制；
- 相机在 Replay 即将开始前启动，在运动结束或异常中止时停止；
- metadata 分开记录 `reference_status=complete|incomplete` 和
  `replay_status=declined|complete|incomplete`；
- Replay 被拒绝或视频采集失败不影响已经完整生成的 reference；server 根据
  `reference_status` 和 MAS 校验结果决定是否加载，视频消费者单独检查 `replay_status`；
- Teach 完成绝不自动进入 Replay。

### 4. 输出和 MAS 对齐

目标 session 结构：

```text
session/
├── master_7d.csv
├── compact_signal.npz
├── control_reference.npz
├── mas_reference.npz
├── metadata.json
├── replay_state.npz             # Replay 成功或部分执行时的 observed state/timestamps
├── third_rs.avi                 # 仅 Replay 成功后存在
├── third_rs_frame_ts.npz        # 仅 Replay 成功后存在
├── wrist_zed.avi                # 仅 Replay 成功后存在
└── wrist_zed_frame_ts.npz       # 仅 Replay 成功后存在
```

`compact_signal.npz` 保存便于用户查看的 raw K×d/T×d signal、时间戳、选点索引、维度名和
signal 类型。`control_reference.npz` 固定保存可直接赋给 MAS action 部分的：

```text
value: float32 [T,7]   # q99 normalized、按 signal mask 后的 action value
mask:  float32 [T,7]   # 二值 action mask
```

`mas_reference.npz` 保存：

```text
value:          float32 [T,8]
mask:           float32 [T,8]
progress:       float32 [T]
selected_index: int64   [K]，flow 类型可为空
```

紧凑 `[K,d]` 文件只是便于用户查看和外部消费的辅助输出。它必须保存 master trajectory 中的
原始 index、timestamp 和对应 progress；不能对 K 个稀疏点重新执行 `linspace(0,1,K)`。
模型使用的 `mas_reference.npz` 始终保持完整时间轴 T。

从 master/signal 配置到 control reference 和 MAS 的 adapter 必须按以下顺序执行：

1. 要求用户提供训练时同一份 `action_norm.json`、`meta/stats.json` 或 q99 H5；metadata 保存来源、
   q01/q99、normalized dims，以及对规范化统计内容计算的 fingerprint；
2. 将 master 7D action 用其中的训练 q01/q99 归一化；
3. 根据 signal 类型生成 `[T,7]` action mask；
4. 未保留位置的 action value 写成训练时相同的 masked value `0`；
5. 使用与仿真相同的 `p_ref=linspace(0,1,T)`；reference progress 保持 raw `[0,1]`，不做 action q99；
6. 直接赋值
   `mas_value[:,:7]=control_reference.value`、
   `mas_mask[:,:7]=control_reference.mask`，再把 `p_ref` 同时追加为第八维；
7. 逐项校验 shape、NaN/Inf、progress 端点/单调性，以及 action 部分满足
   `value[:,:7][mask[:,:7]==0] == 0`；
8. server 用 STPM checkpoint 从在线实时视频/state 历史得到 `p_live`，在 `p_ref` 中定位，并构造
    long/short windows。

旧版 7D CSV 继续作为 `7D flow + action_mask 全 1` 的 raw reference，并使用相同的
`linspace(0,1,T)`。server 加载 session 时按明确文件名优先选择 `mas_reference.npz`，其次选择
`master_7d.csv`；不能继续用“目录内必须恰好一个 CSV”的 glob 规则。server 必须比较运行时
`ACTION_NORM` 与 reference metadata 中的统计 fingerprint，不一致时 fail closed。

### 5. 为每个 state 增加 progress

这里采用非泄漏设计：STPM 自身仍以原始 25D state、图像和语言预测 progress；不能把真实
progress 作为 STPM 输入，否则模型提前获得了自己的监督目标。

目标数据流为：

```text
raw_state[t,25] -> STPM -> predicted_progress[t,1]
state_with_progress[t,26] = concat(raw_state[t,25], predicted_progress[t,1])
```

这里的 `predicted_progress` 是在线 `p_live`；reference MAS 使用的是确定性的
`p_ref=linspace(0,1,T)`。server 用 `p_live` 在 `p_ref` 中找最近的 reference 位置。

实施内容：

1. 对每个 MAM observation 时刻 `t`，使用“截至 t 为止”的图像/state 历史前缀做一次因果
   STPM 预测；实现时可把多个 prefix padding 后 batch 推理，但较早 state 绝不能看到未来帧，
   也不能简单复制最新一帧 progress；
2. 按采集时间戳把每个因果预测的 progress 对齐到对应 MAM observation state；
3. STPM 输出和 raw state 文件中的 progress 保持 raw `[0,1]`；如果它作为 MAM state 第 26 维，
   则与其他 state 一样使用训练 state q01/q99（正常应接近 `[0,1]`）映射到 `[-1,1]`；
4. client 继续发送原始 25D state；server 在 STPM 预测之后拼接第 26 维，并在 metadata/握手中
   分开声明 `client_state_dim=25`、`stpm_state_dim=25` 和 `mam_state_dim=26`；
5. 训练 MAM 时使用冻结 STPM 在训练数据上产生的 predicted progress，或使用与其误差匹配的
   扰动，避免只用完美 ground-truth progress 造成训练/推理分布差异；
6. 如果 26D state 输入 MAM，现有 25D MAM checkpoint 必须重新训练，不能通过补零继续使用；
   STPM 仍然接收 25D，因此 STPM checkpoint 本身不因这个拼接而改变；
7. 如果 progress 只用于日志和 reference 定位，MAM state 仍保持 25D，则不需要重训 MAM。

### 6. 实施顺序和验收

1. 先建立 7D master、六种 compact signal、`[T,8]` MAS value/mask 的纯函数和单元测试；
2. 再加入交互选择、参数校验、metadata 和输出文件；
3. 抽取 client 的安全轨迹执行能力，实现必须二次确认的 Teach -> Replay；
4. 使用与仿真相同的 `linspace` progress 构造最终 `mas_reference.npz`；
5. 让 server 加载并严格验证 `mas_reference.npz`，同时保留旧 CSV 路径；
6. 实现在线 STPM `p_live` 到 reference `p_ref` 的定位和 long/short window 回归测试；
7. 最后实现 26D state 数据链和相应重训练；
8. 依次完成离线历史数据、mock robot、DRY server/client、低速短轨迹真机测试。

验收标准：

- 六种 signal 的输出维度、均匀选点和 action mask 与表格一致；
- 任意 signal 进入 server 前都严格变成与模型接口结构一致的 `[T,8]` value/mask；
- `mas_value[:,7] == mas_mask[:,7] == linspace(0,1,T)`，与仿真训练数据逐元素一致；
- STPM 只从在线实时视频/state 历史预测 `p_live`，再正确定位到 `p_ref`；
- 未明确输入 `REPLAY` 时机器人绝不运动，视频也不启动；
- Replay 视频帧时间戳、state 和 reference 可以在统一 wall clock 上对齐；
- reference progress 的生成、padding、value/mask 列和仿真实现逐项回归一致；
- 旧 CSV 回归测试、当前 25D checkpoint 测试和新的 26D 契约测试分别通过；
- checkpoint、state_dim、MAS shape 或 normalization 不匹配时 fail closed。

### 7. 改造完成后的简明使用方法

交互式使用：

```bash
cd /cephfs/shared/Yanbang/maniskill/mam_infer_tmp
PY=~/miniforge3/envs/starVLA/bin/python
export ACTION_NORM=/path/to/training/action_norm.json

$PY scripts/tools/get_control_reference.py \
  --teach --confirm-teach \
  --action-norm-path "$ACTION_NORM"
```

程序会依次询问 signal、点数（A/B/E）、Teach 录制控制，以及是否输入 `REPLAY` 进行视频采集。

预先指定 signal，但仍保留 Replay 的人工二次确认：

```bash
$PY scripts/tools/get_control_reference.py \
  --teach --confirm-teach \
  --action-norm-path "$ACTION_NORM" \
  --signal-type 3d_point --num-points 4
```

用户拒绝 Replay 时仍可生成 reference MAS，但不生成视频；用户输入 `REPLAY` 后才回放并生成
视频。Reference progress 始终由 `linspace` 生成，STPM 在 server 在线推理时预测 `p_live`。
完成后将 session 目录作为 `run_server.sh` 的第四个参数，server 优先加载并验证
`mas_reference.npz`：

```bash
export ACTION_NORM=/path/to/training/action_norm.json

bash run_server.sh 10099 \
  /path/to/stpm_run/checkpoints/best.pt \
  /path/to/mam_run/checkpoints/100000.pt \
  /path/to/reference_session \
  /path/to/dinov2-small
```

启动真机前先执行 `bash run_infer.sh DRY`；只有 DRY 握手显示 action/state/MAS/progress 契约全部
一致后，才启动真实 client。

## 测试

```bash
$PY -m pytest tests -q
$PY -m compileall deployment scripts/tools
```
