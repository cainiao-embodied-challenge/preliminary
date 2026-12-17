# 独立拆码托 Demo V3

当前阶段供场景检查；采集与 LeRobot 转换脚本已就绪（见下文），由使用者自行离线测试，未启动全量采集。旧 `palletizing`、`palletizing_v2` 环境、入口及数据保持独立。

## 启动

在 RoboTwin 根目录，使用已有 `RoboTwin_py310` 环境：

```bash
python scripts/pallet_demo_v3.py --panel --port 8785 --background
```

最新预览访问本机端口 8785；远程环境先转发该端口。启动输出包含新进程 PID 和 `result/palletizing_v3/` 中的日志路径。旧服务 8774 不会被停止。

## 检查方式

- 默认 T3、12 个 L 箱，2×2×3 规则垛，暂停状态。
- 当前预览验证范围为 seed=0、12 箱：T1/T3 使用 L 箱，T4 使用混合箱。T2 已通过延长预算的物理成功验证并更新到 Demo；其他箱型、箱数和种子不宣称已全部通过。
- 切换 T1 规则码托、T2 双缓冲混合码托、T3 规则拆托、T4 混合拆托。
- 设置种子、5–12 箱及规则任务箱型，重建场景。
- 3D 支持旋转、缩放、平移、俯/前/侧视、透明箱和箱件/托盘选择；查看操作不推进物理仿真。
- 相机分别为全景、第一版相同挂载变换的 Wrist、与基座固定连接且高于塔顶的 Head。Wrist 使用原 URDF 的 `hand_to_camera_mount × camera_joint` 相对于 `wrist_3_link` 的位置和朝向，视场角同第一版为 1.05 rad。
- 开始、暂停和单步控制专家示范；单步推进一个 60Hz 控制 tick。专家使用箱件真值，不代表学习模型推理成绩。
- JSON 下载仅保存当前检查状态，不生成训练数据。
- 在“开始示范”同排勾选“视频录制（总览）”，再开始演示。首次开始后录制选项锁定；暂停不重复写帧，继续示范会续录。
- 录制真实总览 cam，640×480、10fps、H.264 MP4；视频按仿真时间播放，不受页面0.25×–4×速度影响。
- 演示结束后点击“下载总览 MP4”。提前重建场景或正常关闭时保留部分录像，并标记为部分视频；重建后可下载上一段视频。
- 录像保存在 `result/palletizing_v3/recordings/<run_id>/overview.mp4`，同目录含帧tick元数据。编码错误单独提示，不改变仿真成功判定。

## 尺寸及已确认取舍

UR5 原六轴和网格保留，WSG 换为 12 杯小吸盘阵列。箱体与 1000×800mm 托盘统一缩放 0.30；S 白色（white）200×170×170mm，M 青绿色（turquoise）244×219×165mm，L 原木色（goldenrod）416×365×324mm。箱型及托盘相对比例不改变。

按已确认要求允许必要的边缘留白和不完整末层；箱间隙原尺度上限为10mm（不含），默认8mm，混合子箱排布仍保证支撑与间隙上限；混合计数近似 2:3:5，T4 可同层混规格。未进入输送带的箱件不作为虚假实体显示。机器人下方是固定安装台，不增加机器人运动自由度。

第一版的浏览器样式、3D renderer 和本地 Three.js 依赖复制到新的静态目录；新后台只加载 V3 任务，不运行依赖旧码垛模块。原机器人资产仅只读使用。

## 浏览器验收

```bash
python tests/test_pallet_v3_browser.py
python tests/test_pallet_v3_browser.py --recording
```

需要已安装的 Playwright Chromium；脚本会启动独立临时 Demo 并进行真实浏览器操作，不打断正在预览的服务。截图写入新的 `result/palletizing_v3/browser-*/` 目录。

## 数据采集与 LeRobot v3.0 转换（离线）

采集用 `RoboTwin_py310`，转换用 `lerobot-py312`（官方 LeRobot SDK）。目录按 mission 约定：采集 `data/<task_name>/<task_type>/`，转换 `lerobot_data/<task_name>/<task_type>/`，task_type 为 T1–T4。

```bash
# 采集（RoboTwin_py310）：先试 1 条 T3
python scripts/collect_pallet_v3.py --task T3 --episodes 1
# 全量：四变种各 50 条
python scripts/collect_pallet_v3.py --task all --episodes 50
# 中断续采加 --resume；--task-name 可改任务名（默认 palletizing_v3）

# 外参（可选，未指定则按种子确定性随机）：
#   --seed 0,3,7   精确复现这些种子，不搜索（覆盖 --episodes/--start-seed）
#   --count 8      每回合箱数 5–12（默认按种子在 5–12 间确定性随机）
#   --sku S        规则任务 T1/T3 箱型 S/M/L（默认随 seed%3 轮换）；T2/T4 恒混合，传入会被忽略
# 例：T1 小箱单层小样本（8 个 S，单层铺满验证）
python scripts/collect_pallet_v3.py --task T1 --sku S --count 8 --seed 0

# 转换（lerobot-py312）：默认视频特征；--images 为官方无损图像特征
python scripts/convert_pallet_v3_lerobot.py --task T3
python scripts/convert_pallet_v3_lerobot.py --task all --images
```

外参默认值与 Demo 的 `setup_demo` 一致：未给 `--count` 时按种子在 5–12 间确定性随机；未给 `--sku` 时 T1/T3 随 `seed%3` 轮换 S/M/L；未给 `--seed` 时从 `--start-seed` 顺序搜索直到凑满 `--episodes`。`--sku` 仅对 T1/T3 有效，`--count` 范围 5–12，`--seed` 需为唯一的 31-bit 非负整数，违反即报错。

采集产出：`data/palletizing_v3/_raw/` 为 60Hz 审计原始层（manifest.json、逐回合 episode.h5）；`data/palletizing_v3/T*/` 为 10Hz 原生交付层，结构与 `scripts/collect_data.py` 一致（`seed.txt`、`scene_info.json`、`instruction/`、`data/episode_XXXXXXX.hdf5`、`video/episode_XXXXXXX.mp4`）。转换读取原生层并对照 `_raw` 做 SHA256/监督对齐审计，输出官方 v3.0 数据集到 `lerobot_data/palletizing_v3/T*/`，含 `conversion.json` 审计报告。两层均拒绝覆盖已有不一致文件。
