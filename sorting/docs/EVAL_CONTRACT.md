# 评测契约与提交包规范（sorting / RoboTwin）

目标：保证**提交方在自己机器上跑出的结果，主办方能在自有机器上复评并对齐**。
基线：本仓库 `sorting/` 目录（envs / seeds / scripts / env_cfg / description / assets /
XPolicyLab 精简框架 / templates）。

> 复评以主办方使用本仓库评测脚本复跑的结果为准；提交方 `results.json` 仅作参考与逐 seed 对齐用途。
> 固定部分（仿真环境、seeds、评测脚本、XPolicyLab 框架）由本仓库 git 提供，提交方不得修改、不要重复提交。

---

## 1. 官方评测入口与观测/动作协议（现状）

### 1.1 入口脚本（本仓库 `sorting/scripts/`）
| 脚本 | 用途 |
|---|---|
| `eval_policy.sh` | 统一入口：`serve` 启 policy server 池；`multitask`/`--config` 走调度评测；其余参数走单任务评测 |
| `eval_policy_multitask.py` | 配置驱动的多任务/多种子调度评测（`--policy-name/--policy-conda-env/--eval-env-conda-env/--action-type/--frequency` 等） |
| `eval_policy_xpolicylab.py` | 单任务/批量评测执行（连接 policy server、obs→action 循环、判分） |
| `eval_policy_server.py` | 按 `XPolicyLab/policy/<policy_name>/eval.sh` 拉起 policy server 池 |

策略运行框架（精简）随本仓库提供：`sorting/XPolicyLab/`，只保留框架代码与 `policy/demo_policy`
模板，不含其他策略实现与权重。策略入口约定：`sorting/XPolicyLab/policy/<policy_name>/eval.sh`；
或远端 server（`--policy-server-ip/--policy-server-port`）。
连接协议：框架同时支持 legacy TCP (`client_server.tcp.model_client.ModelClient`) 和 websocket
(`client_server.ws.WsModelClient`)；内置 `Lerobot_Pi05` 一键评测统一走 `legacy_tcp`，因为
`lerobot312` conda 环境不安装 websockets/msgpack，server/client 由启动脚本自动对齐。
策略生命周期接口：`reset` / `prepare_policy_case(task_name, seed, instruction, action_type)` / `get_action` / `notify_trial_end(task_name, seed, success)`。

### 1.2 观测（policy 收到的，`data_format_version: v1.0`）
```jsonc
{
  "data_format_version": "v1.0",
  "instruction": "<语言指令>",
  "instructions": ["<语言指令>"],
  "env_idx": 0,
  "vision": {
    "cam_head":        {"color": "<H x W x 3 ndarray>", "shape": [H, W], "depth"?: ..., "intrinsic_matrix"?: ..., "extrinsics_matrix"?: ...},
    "cam_left_wrist":  {...},
    "cam_right_wrist": {...},
    "cam_third_view":  {...}   // 固定 front_camera；checkpoint VISUAL 特征需要时送入模型
  },
  "state": {
    "left_arm_joint_state": [6],
    "left_ee_joint_state": [1],
    "right_arm_joint_state": [6],
    "right_ee_joint_state": [1],
    "left_ee_pose": [7],       // xyz + quat(w,x,y,z)
    "right_ee_pose": [7],
    "left_tcp_pose"?: ..., "right_tcp_pose"?: ...
  },
  "additional_info": {"frequency": 30}
}
```
图像为 RGB，采集分辨率 320×240（cam_head: D435，wrist: D435，
见 `env_cfg/task_config/_camera_config.yml`，换机器必须用同一份配置）。
说明：场景采集 4 路画面，LeRobot 数据集可保留全部 4 路。评测客户端把固定 `front_camera`
映射为 `cam_third_view`（与训练数据转换一致）；内置 `Lerobot_Pi05` 按 checkpoint 的 VISUAL
`input_features` 决定是否送入该路：3 路 checkpoint 只送前三路，含 `cam_third_view` 的 4 路
checkpoint 自动送入第四路。默认 `cameras` 列前三路，第四路按特征顺序自动补齐。详见
`docs/CAMERA_USAGE.md`。

### 1.3 动作（policy 返回 action chunk）
- `action_type = "joint"`（别名 `qpos`）：每步 14 维
  `[left_arm_joint_state(6), left_ee_joint_state/left_gripper(1), right_arm_joint_state(6), right_ee_joint_state(1)]`
  或同名字段的 Mapping。
- `action_type = "ee"`（别名 `endpose`）：每步 16 维
  `[left_ee_pose(7: xyz+quat), left_gripper(1), right_ee_pose(7), right_gripper(1)]`
  或同名字段的 Mapping。
- policy 返回单步或 chunk（list/ndarray，N×D）；空 chunk 直接判错。
- `frequency` 为仿真控制频率（`--frequency` / `additional_info.frequency`），**双方必须一致**。
- 官方一键入口内置的 `Lerobot_Pi05` 适配器只输出 `action_type=joint`（14 维）；协议层仍保留
  `ee`/`endpose` 定义以兼容底层自定义策略入口。

### 1.4 场景与判分
| 场景 (task_name) | 评测 task_config | XPolicyLab env_cfg_type |
|---|---|---|
| shelf_seed_by_color | shelf_seed_by_color_cam | aloha_agilex |
| sort_goods_from_shelf_into_crate | sort_goods_from_shelf_into_crate_cam | aloha_agilex |
| shelf_pick_by_instruction | shelf_pick_by_instruction_cam | aloha_agilex |
| crate_transfer_by_instruction | crate_transfer_by_instruction_cam | aloha_agilex |

- `env_cfg_type` 是 XPolicyLab robot profile 名 `aloha_agilex`（下划线，见 `XPolicyLab/utils/robot/_robot_info.json`
  与 `env_cfg/aloha_agilex.yml`），不要填 RoboTwin 的 embodiment 名 `aloha-agilex`。
- 四个场景的目标颜色与件数均为**固定配置**（不是任意颜色/件数，与官方 `4×80` 训练数据集一致）：
  `crate_transfer_by_instruction` 固定 1 个红色罐（其余 3 个异色货物留原处）；
  `shelf_pick_by_instruction` 固定 2 个黄色圆柱（左右臂各 1 个，其余 4 个异色货物留架）；
  `sort_goods_from_shelf_into_crate` 固定红罐/黄柱/蓝盒/绿盒各 1 个；
  `shelf_seed_by_color` 固定红/黄/蓝/绿盒各 1 个。评测时由 `eval_submission.py` 注入
  `COLLECT_FIXED_KIND` + `COLLECT_SINGLE_TARGET` / `COLLECT_PAIR_SPLIT` 锁定，固定 20 与随机 20
  的每个案例只变化货物摆放姿态与位置，颜色与件数不变。
- 判分：`task_env.check_success()`，四个场景均为**目标区位置判定**（需搬运的货物落在目标
  箱体/货架槽位/垫片的目标区域内、高度贴近支撑面，未参与搬运的货物保持在初始位置，且双臂夹爪
  张开不夹带货物）；货物一旦满足位置条件即视为就位，之后被后续动作碰移不撤销（与采集判分一致，
  见各场景 `envs/<task>.py` 的 `check_success`）。
- 步数上限（`env_cfg/task_config/_eval_step_limit.yml`，已合并进场景逻辑）：shelf_seed_by_color 1000、
  sort_goods_from_shelf_into_crate 1500、shelf_pick_by_instruction 1800、crate_transfer_by_instruction 2000。
- 场景布局由 seed + `np.random` 调用顺序唯一决定 → 双方必须使用**同一份 `sorting/envs/` 代码**。

### 1.5 评测种子与一键评测入口（20 固定 + 20 现场随机）
- **官方评测总览**：四个场景各 10 条（5 条固定 seed + 5 条随机 seed），共 40 条：
  - **固定 20 条（每场景 5 条，每次评测永远一致）**：从每个场景 `seeds/<task>_seed.txt`
    的 80 个数据采集 seed 中取索引 `0, 10, 20, 30, 40` 的值（`crate_transfer_by_instruction`
    例外：取索引 `0, 10, 20, 30, 39`，因 ep40 的红色罐位于源箱左后角、重放预检不稳定，
    改取 ep39）：
    | 场景 (task) | task_config | 固定评测 seeds |
    |---|---|---|
    | shelf_seed_by_color | shelf_seed_by_color_cam | [0, 84, 21, 32, 42] |
    | sort_goods_from_shelf_into_crate | sort_goods_from_shelf_into_crate_cam | [0, 10, 20, 30, 40] |
    | shelf_pick_by_instruction | shelf_pick_by_instruction_cam | [14, 81, 91, 101, 111] |
    | crate_transfer_by_instruction | crate_transfer_by_instruction_cam | [13, 113, 140, 153, 164] |
    （`seeds/<task>_seed.txt` 已与最终分发 `4×80` 数据集 80 集逐集对齐）
  - **随机 20 条（每场景 5 条，每次评测现场随机生成）**：由 RoboTwin 在每次评测时现场生成新的
    候选 seed（不固化、不复用旧结果；排除四个场景 80 个采集 seed 的并集、场景间不重复），
    沿用 `--expert_check true` 先由脚本化专家 `play_once()` + `check_success()` 预检布局可解性，
    不可解/不稳定 seed 自动跳过并由后续候选补足，直到每场景完成 5 条有效 episode。
    `summary.json` 记录实际评测到的 seed、每 seed 结果与日志路径，并落盘本次随机批次的
    `random_run_seed`（自动生成时也会记录）；用 `--random-seed <random_run_seed>` 重跑即可复现
    完全相同的随机候选批（确定性 RNG + 相同的采集 seed 排除集）。默认每次自动生成新的随机种子。
- **推理框架**：统一使用 stock LeRobot 0.7.x（`PI05Policy.from_pretrained` +
  `make_pre_post_processors`，transformers 5.x，无补丁）加载 PI05 微调 checkpoint，基座为
  `https://huggingface.co/lerobot/pi05_base`；不依赖 openpi/JAX/XLA，兼容 NVIDIA CUDA 与 AMD
  ROCm（bf16/fp32）。入口自动探测仿真 conda 环境（`robotwin`）和带 torch + LeRobot 0.7.x 的策略
  conda 环境（`lerobot312`）；必要时可用 `LEROBOT_PI05_PYTHON`、`--policy-env`、
  `--eval-env-conda-env` 指定。内置适配器与仿真客户端统一使用 `legacy_tcp`。
- **一键入口**（只需提供模型路径，推理参数可选）：
  ```bash
  cd sorting
  bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir>
  # 或显式指定推理参数文件 / 覆盖少量参数
  bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir> \
      --infer-params templates/infer_params.yaml \
      --dtype bf16 --action-chunk-steps 25 --gpus 0
  ```
  模型路径需为 LeRobot 0.7.x 微调 checkpoint 目录（`config.json` + `model.safetensors` +
  `policy_preprocessor.json` / `policy_preprocessor_step_*.safetensors` +
  `policy_postprocessor.json` / `policy_postprocessor_step_*.safetensors` + 自带 `tokenizer/`）；
  也可指向包含 `pretrained_model/` 或 `checkpoints/...` 的父目录自动查找。`norm_stats` /
  `tokenizer_path` 应保持 `null`（checkpoint 自带 processor/tokenizer 为权威）。
  `--infer-params` 支持 YAML/JSON（字段见 `templates/infer_params.yaml`，默认 `action_type=joint`
  (14 维)、`frequency=30`、默认三路相机 `cam_head/cam_left_wrist/cam_right_wrist`，checkpoint 含
  `cam_third_view` 时自动补入来自固定 `front_camera` 的第四路、四场景固定指令）。输出目录默认
  `eval_result/eval_submission/<时间戳>/`，包含 `summary.json` / `summary.txt`、
  `scenes/<task>/{fixed,random}/eval.log`、`eval.args`；退出码非 0 表示有场景失败或未跑满。
- 评测 `task_config` 必须显式指定（如 `shelf_seed_by_color_cam`），不要依赖默认值 `demo_clean`
  （本包不含 `demo_clean.yml`；XPolicyLab 模板 `eval.sh` 默认链路不传 `--task_config`）。
  一键入口已为每个场景显式传入对应 `task_config`。
- 底层单任务/调试入口（评测框架内部仍复用）：
  ```bash
  bash scripts/eval_policy.sh --bench_name RoboTwin --task_name <task> --task_config <cfg> \
      --policy_name Lerobot_Pi05 --host <ip> --port <port> --protocol legacy_tcp \
      --seed <seed> --test_num 1 --action_type joint --frequency 30
  ```
  评测前在对应 conda 环境中安装 `python -m pip install -e sorting/XPolicyLab`。

---

## 2. 提交包目录树（提交方固定按此提交）

```
团队名称_初赛提交材料/
├── README.md                       # 四个场景的任务编号、模型及配置路径、运行命令（必填字段见 §3-S1）
├── <dir>/                          # 供包（S1–S4；目录名自定并于 README 写明）
│   ├── models/
│   │   └── pretrained_model/       # LeRobot PI05 微调 checkpoint 目录（S1–S4 共用一份权重）
│   │       ├── config.json
│   │       ├── model.safetensors
│   │       ├── policy_preprocessor.json / .safetensors
│   │       └── policy_postprocessor.json / .safetensors
│   ├── code/
│   │   ├── train.py                # 训练代码
│   │   ├── infer.py                # 模型加载与推理代码
│   │   ├── evaluate.py             # 本地评测代码
│   │   ├── scripts/
│   │   │   ├── train.sh            # 启动训练
│   │   │   ├── infer.sh            # 启动推理
│   │   │   └── evaluate.sh         # 启动本地评测
│   │   ├── requirements.txt        # 依赖及精确版本
│   │   └── INSTALL.md              # 环境安装说明
│   ├── configs/
│   │   ├── model.json              # 模型配置（与 checkpoint config.json 对齐）
│   │   ├── train.yaml              # 训练参数
│   │   ├── inference.yaml          # 推理配置（按 templates/inference.yaml 填全）
│   │   ├── infer_params.yaml       # 一键评测入口参数（按 templates/infer_params.yaml 填全）
│   │   └── norm_stats.json         # 数据归一化参数
│   └── docs/
│       ├── reproduction_report.md  # 复现与调优说明
│       ├── data_report.md          # 数据使用与补采说明
│       ├── logs/
│       │   └── validation.log      # 本地验证日志（含逐 seed 记录）
│       ├── results.json            # 各任务自评分数
│       └── videos/
│           └── demo.mp4            # 供包任务演示视频
└── …                               # 如需多目录，结构同上
```

### 2.1 由本仓库 git 提供（提交方无需另交、不得修改）
| 内容 | 位置 |
|---|---|
| 仿真环境与场景 | `envs/`、`env_cfg/`、`description/`、`assets/` |
| 固定 seeds | `seeds/*_seed.txt`（每场景 80 个数据采集成功 seed 快照） |
| 评测脚本 | `scripts/eval_submission.py`、`eval_submission.sh`、`eval_policy.sh`、`eval_policy_multitask.py`、`eval_policy_xpolicylab.py`、`eval_policy_server.py` |
| 策略运行框架（精简） | `XPolicyLab/`（含 `policy/demo_policy` 模板、`policy/Lerobot_Pi05/` 内置 LeRobot PI05 适配器与协议说明；`eval_policy.sh` 依赖） |
| 模板与契约 | `templates/infer_params.yaml`、`templates/inference.yaml`、`templates/submission_README.md`、`docs/EVAL_CONTRACT.md` |

对接方式（一键入口使用内置 `Lerobot_Pi05` 适配器；提交方只需提供 LeRobot 微调 checkpoint）：
- **一键评测（默认）**：`bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir>
  [--infer-params <yaml/json>]`；入口自动拉起内置 `XPolicyLab/policy/Lerobot_Pi05/` 插件服务端与
  仿真评测客户端，执行固定 20 + 随机 20，输出 `summary.json` / `summary.txt`。
- 如需自定义远端策略服务（非默认），仍可实现 §1 的协议与生命周期，写明 `host`/`port`/`transport`，
  使用底层 `eval_policy.sh` 连接。

---

## 3. 提交方必须提供（清单 + 验收标准）

| # | 项目 | 要点 | 验收标准 |
|---|---|---|---|
| S1 | **README.md** | 任务编号↔场景映射（task_name/task_config/seeds）、`model_path`（LeRobot PI05 checkpoint 目录）、推理参数文件路径、`action_type`、`frequency`、一键评测/推理启动命令、运行/评测命令、复现步骤、已知限制；**必须写明"最终成绩以主办方复评结果为准"** | 主办方按 README 可完成复评，无需口头补充 |
| S2 | **权重** | `models/pretrained_model/` 下 LeRobot checkpoint（`config.json` + `model.safetensors` + pre/post processor；共用一份权重需在 README/results.json 写明）；写明 `model.safetensors` sha256 与对应 `config.json`/`norm_stats.json` | sha256 一致、可正常加载 |
| S3 | **推理对接** | `code/infer.py` + `scripts/infer.sh` 可独立运行；模型加载与推理使用纯 LeRobot PI05（兼容 CUDA/ROCm），并满足一键入口 `scripts/eval_submission.sh --model-path ...` 直接跑通 | 主办方用本仓库 `eval_submission.sh` 能直接拉起并返回合法 action chunk |
| S4 | **configs/** | `infer_params.yaml` 按 `templates/infer_params.yaml` 填全；`inference.yaml` 按 `templates/inference.yaml` 填全（action_type/frequency/图像预处理/state 归一化/chunk/device/dtype/seed/deterministic 等，无空缺）；`norm_stats.json` 说明推理时按维度用法；`model.json`/`train.yaml` 完整 | 与 `policy/infer` 实际行为一致 |
| S5 | **docs/** | `validation.log` 含逐 seed 运行记录；`results.json` 含各任务成功数/总数/成功率/action_type/frequency/环境摘要；`data_report.md` 写明训练数据来源（主办方提供的批次/方式 或 自采）、所用 sorting commit、seeds、是否补采及方式；`reproduction_report.md` 复现与调优说明；`demo.mp4` 可播放 | 结果可与主办方复评逐 seed 对齐 |
| S6 | **环境锁定** | `requirements.txt` 精确版本；`INSTALL.md` 写明 Python/CUDA/驱动/PyTorch/SAPIEN 版本、安装与运行命令、依赖的仿真仓 commit（建议附 environment.yml/Dockerfile） | 干净环境按 INSTALL.md 可复现安装 |
| S7 | **四个场景完整** | 场景配置/脚本可复用，但各自对应场景任务；共享部分须在 README 注明 | 四场景均可按 README 复评 |

---

## 4. 复评流程（建议）

1. 收包 → 检查 §2 目录树与 §3 各项。
2. 按提交方 `README.md` 的 `model_path` 与 `infer_params.yaml`，用一键入口
   `bash scripts/eval_submission.sh --model-path <ckpt_dir> --infer-params <yaml>` 执行官方评测
   （固定 20 + 现场随机 20，共 40 条）。
3. 收集 `summary.json` / `summary.txt` 与逐 seed 日志（`scenes/<task>/{fixed,random}/eval.log`）。
4. 与提交方 `docs/results.json` / `validation.log` 逐 seed 对齐（固定 20 可逐 seed 核对；
   随机 20 因每次现场生成，按同分布成功率对比），列出差异 episode。
5. 差异超出预期 → 对照 `infer_params.yaml`、环境（GPU 驱动/CUDA/ROCm/PyTorch/SAPIEN/渲染）、预处理设置排查原因。
6. 出具复评报告：汇总成功率 + 逐 seed 差异 + 环境/配置核查结论。

---

## 5. 验收 checklist（提交方打包前 & 主办方收包时）

- [ ] 目录树符合 §2（四个场景；供包 `<dir>/`，模型为 LeRobot PI05 checkpoint 目录）
- [ ] README.md 含 S1 全部字段，并写明"最终成绩以主办方复评结果为准"
- [ ] 一键入口明确可跑：`scripts/eval_submission.sh --model-path <ckpt_dir> --infer-params <yaml>`
- [ ] `configs/infer_params.yaml` / `configs/inference.yaml` 按模板填全，`norm_stats.json` 用法说明明确
- [ ] `docs/validation.log`/`results.json`/`data_report.md` 齐全（固定 20 逐 seed 对齐，随机 20 记录实际 seed）
- [ ] `requirements.txt`/`INSTALL.md` 环境锁定齐全
- [ ] 主办方复跑：固定 20 逐 seed 对齐，随机 20 按同分布成功率对比