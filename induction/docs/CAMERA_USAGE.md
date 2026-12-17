# 相机与观测说明（采集 4 路 · 训练与测试模型只用 3 路）

一句话结论：四个场景每个都配置并采集了 **4 路相机画面**（头部 + 左腕 + 右腕 + 第三视角），
但**进入训练与测试（推理）模型输入的只有 3 路**——`cam_head`、`cam_left_wrist`、`cam_right_wrist`；
第 4 路 `cam_third_view`（第三视角）**只用于人工观测/回放**，不参与训练，也不会送进策略。

## 1. 4 路相机一览

| # | 数据键（hdf5 `vision/`） | 相机位置 | 型号 | 分辨率 | LeRobot 特征 | 进训练 | 进推理/测试 | 用途 |
|---|---|---|---|---|---|---|---|---|
| 1 | `cam_head` | 头部固定（俯视桌面/传送带） | D435 | 320×240 | `observation.images.cam_high` → 模型 `base_0_rgb` | ✅ | ✅ | 模型输入（主视角） |
| 2 | `cam_left_wrist` | 左腕随动 | D435_Wide90 | 320×240 | `observation.images.cam_left_wrist` → 模型 `left_wrist_0_rgb` | ✅ | ✅ | 模型输入（左腕） |
| 3 | `cam_right_wrist` | 右腕随动 | D435_Wide90 | 320×240 | `observation.images.cam_right_wrist` → 模型 `right_wrist_0_rgb` | ✅ | ✅ | 模型输入（右腕） |
| 4 | `cam_third_view` | 桌前固定第三视角，位置 `[0, -0.30, 0.90]`，朝向 `[0, 1, -0.15]` | D435_Wide75 | 320×240 | `observation.images.cam_third_view` | ❌ | ❌ | **仅观测**（看采集视频、`scene_smoke.py` 渲染、回放/排查） |

- 相机配置见 `env_cfg/task_config/*_cam.yml` 的 `camera:` 段与 `_camera_config.yml`；
  第三视角相机由 `camera.py` 的 `third_camera_type / third_camera_position / third_camera_forward`
  覆盖机器人配置里的 `front_camera` 得到（型号 D435_Wide75）。
- 注意：`*_cam.yml` 里 `data_type.third_view: false` **不会关闭第三视角相机**，它只表示不额外保存
  `third_view_rgb` 这一路 observer 字段；第三视角作为静态相机通过 `rgb` 正常采集，写入
  `vision/cam_third_view`（hdf5）与 `observation.images.cam_third_view`（LeRobot）。

## 2. 数据里有 4 路，模型只用 3 路

- **采集数据（hdf5）**：`vision/{cam_head, cam_left_wrist, cam_right_wrist, cam_third_view}` 四组都有，
  帧数与分辨率一致，详见 `README.md`「数据采集」。
- **转换后的 LeRobot 数据集**：`observation.images.*` 有 4 个特征（含 `cam_third_view` 的视频与统计），
  这是采集/落盘时保留的完整 4 路。
- **训练（主办方基线 Pi_05）**：训练配置只映射 3 路——
  `cam_high ← observation.images.cam_high`、`cam_left_wrist ← observation.images.cam_left_wrist`、
  `cam_right_wrist ← observation.images.cam_right_wrist`；模型 visual 输入只有
  `base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb` 3 个，不使用 `observation.images.cam_third_view`。
- **测试/推理（官方一键评测 `scripts/eval_submission.sh`）**：内置
  `XPolicyLab/policy/Lerobot_Pi05` 适配器按 `templates/infer_params.yaml` 默认
  `cameras: ["cam_head", "cam_left_wrist", "cam_right_wrist"]` 取图像，按 checkpoint 的 visual
  `input_features` 顺序只喂这 3 路；`cam_third_view` 不会被读取。

## 3. 给参赛者的注意事项

1. **不要依赖第三视角做决策**：`cam_third_view` 在数据里存在，但训练和官方测试都不把它作为模型输入，
   用它训练/推断会造成训练与评测输入不一致。
2. **自行采集/自行训练**：无论数据集里保留了几路图像，送进模型的都必须与官方评测一致——只取
   `cam_head / cam_left_wrist / cam_right_wrist` 三路（或只转换这三路）。
3. **观测协议**：`vision` 中可能透传 `cam_third_view`（见 `docs/EVAL_CONTRACT.md` §1.2），它只用于人工
   观测/回放，不属于默认推理输入。
4. **相机固定**：三路输入相机的型号/分辨率/内参是固定的（头 D435，腕部 D435_Wide90，320×240），
   换机器必须使用同一份 `_camera_config.yml` 与 `*_cam.yml`，不要改动相机配置。
