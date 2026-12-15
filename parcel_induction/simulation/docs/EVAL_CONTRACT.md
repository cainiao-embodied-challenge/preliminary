# 评测契约与提交包规范（induction / RoboTwin）

目标：保证**提交方在自己机器上跑出的结果，主办方能在自有机器上复评并对齐**。
基线：本仓库 `induction/` 目录（envs / seeds / scripts / env_cfg / description / assets /
XPolicyLab 精简框架 / templates）。

> 复评以主办方使用本仓库评测脚本复跑的结果为准；提交方 `results.json` 仅作参考与逐 seed 对齐用途。
> 固定部分（仿真环境、seeds、评测脚本、XPolicyLab 框架）由本仓库 git 提供，提交方不得修改、不要重复提交。

---

## 1. 官方评测入口与观测/动作协议（现状）

### 1.1 入口脚本（本仓库 `induction/scripts/`）
| 脚本 | 用途 |
|---|---|
| `eval_policy.sh` | 统一入口：`serve` 启 policy server 池；`multitask`/`--config` 走调度评测；其余参数走单任务评测 |
| `eval_policy_multitask.py` | 配置驱动的多任务/多种子调度评测（`--policy-name/--policy-conda-env/--eval-env-conda-env/--action-type/--frequency` 等） |
| `eval_policy_xpolicylab.py` | 单任务/批量评测执行（连接 policy server、obs→action 循环、判分） |
| `eval_policy_server.py` | 按 `XPolicyLab/policy/<policy_name>/eval.sh` 拉起 policy server 池 |

策略运行框架（精简）随本仓库提供：`induction/XPolicyLab/`，只保留框架代码与 `policy/demo_policy`
模板，不含其他策略实现与权重。策略入口约定：`induction/XPolicyLab/policy/<policy_name>/eval.sh`；
或远端 server（`--policy-server-ip/--policy-server-port`）。
连接协议：legacy TCP `client_server.model_client.ModelClient(host, port)` 或 websocket `client_server.ws.WsModelClient`。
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
    "cam_third_view":  {...}   // 若任务渲染第三视角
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
图像为 RGB，采集分辨率 320×240（cam_head: D435，wrist: D435_Wide90，third_view: D435_Wide75，
见 `env_cfg/task_config/_camera_config.yml`，换机器必须用同一份配置）。

### 1.3 动作（policy 返回 action chunk）
- `action_type = "joint"`（别名 `qpos`）：每步 14 维
  `[left_arm_joint_state(6), left_ee_joint_state/left_gripper(1), right_arm_joint_state(6), right_ee_joint_state(1)]`
  或同名字段的 Mapping。
- `action_type = "ee"`（别名 `endpose`）：每步 16 维
  `[left_ee_pose(7: xyz+quat), left_gripper(1), right_ee_pose(7), right_gripper(1)]`
  或同名字段的 Mapping。
- policy 返回单步或 chunk（list/ndarray，N×D）；空 chunk 直接判错。
- `frequency` 为仿真控制频率（`--frequency` / `additional_info.frequency`），**双方必须一致**。

### 1.4 场景与判分
| 场景 (task_name) | 评测 task_config | XPolicyLab env_cfg_type |
|---|---|---|
| place_parcels_conveyor | parcels_nat50_cam | aloha_agilex |
| place_parcel_single | place_parcel_single_cam | aloha_agilex |
| place_parcels_nolabel | place_parcels_nolabel_cam | aloha_agilex |
| place_parcels_same | place_parcels_same_cam | aloha_agilex |

- `env_cfg_type` 是 XPolicyLab robot profile 名 `aloha_agilex`（下划线，见 `XPolicyLab/utils/robot/_robot_info.json`
  与 `env_cfg/aloha_agilex.yml`），不要填 RoboTwin 的 embodiment 名 `aloha-agilex`。
- 判分：`task_env.check_success()`；步数上限 1200（place_parcels_conveyor，已合并进场景逻辑）。
- 场景布局由 seed + `np.random` 调用顺序唯一决定 → 双方必须使用**同一份 `induction/envs/` 代码**。

### 1.5 评测种子与命令
- `seeds/*.txt` 是数据采集所用的 seed 快照，**仅用于采集与单条复现（`scene_smoke.py <task> <seed>`）**，
  不是评测种子清单。
- **评测种子由主办方内部选定，不对外公布**：评测脚本按 `--seed <idx>`（起始索引）与 `--test-num N`
  生成连续种子区间 `100000 * (1 + idx) .. + N`（见 `scripts/eval_policy_xpolicylab.py`）。
  提交方本地自评请自行记录所用 seeds，结果仅供参照；最终以主办方复评结果为准。
- 评测 `task_config` 必须显式指定（如 `parcels_nat50_cam`），不要依赖默认值 `demo_clean`
  （本包不含 `demo_clean.yml`；XPolicyLab 模板 `eval.sh` 默认链路不传 `--task_config`）。
- 复评命令（多任务调度，参考 `templates/eval_scheduler.yaml`，每个场景一份 config + 对应 task_config）：
  ```bash
  cd induction
  bash scripts/eval_policy.sh multitask --config eval_scheduler_<task>.yaml \
      --policy-name <policy_name> --ckpt-name <ckpt_label> \
      --env-cfg-type aloha_agilex --task-config parcels_nat50_cam \
      --action-type joint --frequency 30 \
      --seed <idx> --test-num <N> \
      --policy-conda-env <policy_env> --eval-env-conda-env <eval_env>
  ```
  或单任务直连已启动的 policy server：
  `bash scripts/eval_policy.sh --bench_name RoboTwin --task_name <task> --task_config <cfg>
  --policy_name <name> --host <ip> --port <port> --protocol ws --seed <idx> --test_num <N>`。
  评测前需在评测环境安装 `pip install -e induction/XPolicyLab`。

---

## 2. 提交包目录树（提交方固定按此提交）

```
团队名称_初赛提交材料/
├── README.md                       # 三个场景的任务编号、模型及配置路径、运行命令（必填字段见 §3-S1）
├── parcel_induction/               # 供包（S1–S4）
│   ├── models/
│   │   └── model.safetensors       # S1–S4 共用的一份模型权重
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
│   │   ├── model.json              # 模型配置
│   │   ├── train.yaml              # 训练参数
│   │   ├── inference.yaml          # 推理配置（按 templates/inference.yaml 填全）
│   │   └── norm_stats.json         # 数据归一化参数
│   └── docs/
│       ├── reproduction_report.md  # 复现与调优说明
│       ├── data_report.md          # 数据使用与补采说明
│       ├── logs/
│       │   └── validation.log      # 本地验证日志（含逐 seed 记录）
│       ├── results.json            # 各任务自评分数
│       └── videos/
│           └── demo.mp4            # 供包任务演示视频
├── …                               # 其余两个场景的目录结构同上
```

### 2.1 由本仓库 git 提供（提交方无需另交、不得修改）
| 内容 | 位置 |
|---|---|
| 仿真环境与场景 | `envs/`、`env_cfg/`、`description/`、`assets/` |
| 固定 seeds | `seeds/*_seed.txt` |
| 评测脚本 | `scripts/eval_policy.sh`、`eval_policy_multitask.py`、`eval_policy_xpolicylab.py`、`eval_policy_server.py` |
| 策略运行框架（精简） | `XPolicyLab/`（含 `policy/demo_policy` 模板与协议说明；`eval_policy.sh` 依赖） |
| 模板与契约 | `templates/inference.yaml`、`templates/submission_README.md`、`docs/EVAL_CONTRACT.md` |

对接方式（提交方在 `README.md` 写明其一）：
- **policy 插件**：按 `XPolicyLab/policy/demo_policy/` 格式封装为
  `XPolicyLab/policy/<policy_name>/`（`deploy.yml` / `eval.sh` / `setup_eval_policy_server.sh` /
  `setup_eval_env_client.sh` / `deploy.py` / `model.py`），说明 `policy_name` 与 `policy_conda_env`；
  主办方合并到 `induction/XPolicyLab/policy/<policy_name>/` 后用 `scripts/eval_policy.sh` 评测。
- **远端策略服务**：提交方自行拉起 server，实现 §1 的协议与生命周期，写明 `host`/`port`/`transport`；
  主办方用 `--policy-server-ip/--policy-server-port` 评测。

---

## 3. 提交方必须提供（清单 + 验收标准）

| # | 项目 | 要点 | 验收标准 |
|---|---|---|---|
| S1 | **README.md** | 任务编号↔场景映射（task_name/task_config/seeds）、模型与配置路径、`policy_name`/conda 环境或 server `host:port`、`action_type`、`frequency`、推理启动命令、运行/评测命令、复现步骤、已知限制；**必须写明"最终成绩以主办方复评结果为准"** | 主办方按 README 可完成复评，无需口头补充 |
| S2 | **权重** | `models/model.safetensors`（共用一份权重需在 README/results.json 写明）；写明 sha256 与对应 `model.json`/`norm_stats.json` | sha256 一致、可正常加载 |
| S3 | **推理对接** | `code/infer.py` + `scripts/infer.sh` 可独立运行；并满足 §2.1 两种对接方式之一（policy 插件或远端 server） | 主办方用本仓库 `eval_policy.sh`/评测参数能直接拉起并返回合法 action chunk |
| S4 | **configs/** | `inference.yaml` 按 `templates/inference.yaml` 填全（action_type/frequency/图像预处理/state 归一化/chunk/device/dtype/seed/deterministic 等，无空缺）；`norm_stats.json` 说明推理时按维度用法；`model.json`/`train.yaml` 完整 | 与 `policy/infer` 实际行为一致 |
| S5 | **docs/** | `validation.log` 含逐 seed 运行记录；`results.json` 含各任务成功数/总数/成功率/action_type/frequency/环境摘要；`data_report.md` 写明训练数据来源（主办方提供的批次/方式 或 自采）、所用 induction commit、seeds、是否补采及方式；`reproduction_report.md` 复现与调优说明；`demo.mp4` 可播放 | 结果可与主办方复评逐 seed 对齐 |
| S6 | **环境锁定** | `requirements.txt` 精确版本；`INSTALL.md` 写明 Python/CUDA/驱动/PyTorch/SAPIEN 版本、安装与运行命令、依赖的仿真仓 commit（建议附 environment.yml/Dockerfile） | 干净环境按 INSTALL.md 可复现安装 |
| S7 | **三个场景完整** | 每个场景目录同构（权重/配置/脚本可复用，但各自对应场景；共享部分须在 README 注明） | 三场景均可按 README 复评 |

---

## 4. 主办方（本仓库）需补齐

| # | 项目 | 状态 |
|---|---|---|
| O1 | **XPolicyLab 精简框架**：保留 `client_server`、`XPolicyLab.py`、`setup_policy_server.py`、`model_template.py`、`utils`、`scripts`、`assets`、`policy/demo_policy`（约 2.1MB）；剔除其余 262G 内容 | ✅ 已随包提供 |
| O2 | **`scripts/eval_policy_xpolicylab.py`**（`eval_policy.sh` 引用但原包缺失） | ✅ 已补入 |
| O3 | **冻结评测协议文档**（本文件） | ✅ 已有（后续冻结版本号） |
| O4 | **模板**：`templates/inference.yaml`、`templates/submission_README.md` | ✅ 已有 |
| O5 | **提交校验脚本** `scripts/verify_submission.py`：目录树/README 必填字段/权重 sha256/三场景完整性检查 | 待补 |
| O6 | **基线 policy 带宽验收**：固定基线（`demo_policy` + 轻量规则策略）双方同 seeds 各跑 N 条，记录逐 seed 一致率与成功率差，作为复评验收标准与争议仲裁 | 待补 |
| O7 | README 增补评测契约章节与对接约定 | ✅ 本 commit |
| O8 | （可选）固定环境的 Docker 镜像/conda-lock，减小跨机渲染/依赖差异 | 待定 |

---

## 5. 复评流程（建议）

1. 收包 → 检查 §2 目录树与 §3 各项（后续由 `verify_submission.py` 自动检查）。
2. 按提交方 `README.md` 说明对接（policy 插件放入 `induction/XPolicyLab/policy/<policy_name>/`，
   或连接其远端 server）。
3. 主办方用 `induction/scripts/eval_policy.sh` / `eval_policy_multitask.py` 按 `seeds/*_seed.txt`
   全量复跑，产出逐 seed 结果。
4. 与提交方 `docs/results.json` / `validation.log` 逐 seed 对齐，列出差异 episode。
5. 差异超出预期 → 对照 `inference.yaml`、环境（GPU 驱动/CUDA/PyTorch/SAPIEN/渲染）、预处理设置；
   再用基线带宽判定是环境噪声还是提交物问题。
6. 出具复评报告：汇总成功率 + 逐 seed 差异 + 基线带宽对照。

---

## 6. 验收 checklist（提交方打包前 & 主办方收包时）

- [ ] 目录树符合 §2（含三个场景；供包 `parcel_induction/`）
- [ ] README.md 含 S1 全部字段，并写明"最终成绩以主办方复评结果为准"
- [ ] 对接方式明确（policy 插件或远端 server），主办方环境下能拉起并跑通
- [ ] `configs/inference.yaml` 按模板填全，`norm_stats.json` 用法说明明确
- [ ] `docs/validation.log`/`results.json`/`data_report.md` 齐全，逐 seed 可对齐
- [ ] `requirements.txt`/`INSTALL.md` 环境锁定齐全
- [ ] 主办方复跑：与提交方成功率差落在基线带宽内（逐 episode 不要求逐位一致）
