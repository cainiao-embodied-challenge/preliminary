# 相机与观测说明（数据保留 4 路 · 按 checkpoint 自动选择输入）

四个供包场景都会配置并采集 4 路相机：头部、左右腕和固定第三视角。采集数据与 LeRobot v3
数据集均保留 4 路；策略实际消费哪些相机，完全由 checkpoint `config.json` 的 VISUAL
`input_features` 决定。

## 1. 4 路相机与键名

| # | RoboTwin 相机键 | XPolicyLab 观测键 | 数据集特征 | 说明 |
|---|---|---|---|---|
| 1 | `head_camera` | `cam_head` | `observation.images.cam_high` | 头部 D435，俯视桌面/传送带 |
| 2 | `left_camera` | `cam_left_wrist` | `observation.images.cam_left_wrist` | 左腕 D435_Wide90 |
| 3 | `right_camera` | `cam_right_wrist` | `observation.images.cam_right_wrist` | 右腕 D435_Wide90 |
| 4 | `front_camera` | `cam_third_view` | `observation.images.cam_third_view` | 固定第三视角 D435_Wide75 |

相机配置在 `env_cfg/task_config/*_cam.yml` 的 `camera:` 段和 `_camera_config.yml`。
`camera.py` 用 `third_camera_type / third_camera_position / third_camera_forward` 覆盖
机器人配置里的 `front_camera`；采集落盘时 `front_camera` 映射为 `cam_third_view`。

## 2. 训练与评测如何保持同一相机分布

- 转换脚本按 `head_camera→cam_head`、`left_camera→cam_left_wrist`、
  `right_camera→cam_right_wrist`、`front_camera→cam_third_view` 落盘。
- 官方一键评测客户端使用相同的映射：`front_camera` 的 RGB 帧作为 `cam_third_view`；
  `third_view_rgb`（observer camera）只在 `front_camera` 不可用时作为兜底，不会覆盖正常帧。
- `XPolicyLab/policy/Lerobot_Pi05` 根据 checkpoint 的 VISUAL `input_features` 自动决定送图：
  - 3 路 checkpoint：只送 `cam_head / cam_left_wrist / cam_right_wrist`；
  - 4 路 checkpoint（含 `observation.images.cam_third_view`）：额外送入 `front_camera` 对应的
    `cam_third_view`，且键名与训练时完全一致。
- `eval_submission.py` 的默认 `cameras` 为前三路；如果 checkpoint 有第四路视觉特征，适配器会
  按特征顺序自动补入 `cam_third_view`，无需额外修改参数。

## 3. 注意事项

1. 不要手工改动 `_camera_config.yml`、embodiment 的 `static_camera_list` 或 `*.yml` 中的相机参数；
   训练与评测必须使用同一份配置。
2. 自行采集/转换数据时，如希望使用 4 路视觉输入，必须保留 `observation.images.cam_third_view`
   特征并在训练配置中声明；如为 3 路模型，不需要该特征，适配器也不会要求它。
3. 数据集中的 `cam_third_view` 是固定 `front_camera`，不是 `observer_camera`；排查画面对不齐时
   应检查 `front_camera` 的位姿配置。
