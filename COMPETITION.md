# 菜鸟集团全球具身实景挑战赛 · 初赛试题说明

> 本文档结合代码仓 `robot` 的实际实现（`induction/` 供包、`sorting/` 分拣、`palletizing/` 码托）整理，用于说明初赛的场景定义、数据获取与采集方式、模型与训练限制、评测口径以及最终提交材料规范。文中的任务名、配置名、路径与命令均以仓库代码为准。

---

## 1. 赛事概览

初赛基于开源模型 **π0.5（`lerobot/pi05_base`）** 展开，围绕菜鸟物流的三大真实作业场景设置赛题：

| 大场景 | 仓库目录 | 提交目录 | 小场景（任务）数量 | 机器人 / 本体 | 训练数据格式 |
|---|---|---|---|---|---|
| 供包 Parcel Induction | `induction/` | `parcel_induction/` | 4 | 双臂 `aloha-agilex` | LeRobot v3.0 |
| 分拣 Parcel Sorting | `sorting/` | `parcel_sorting/` | 4 | 双臂 `aloha-agilex` | LeRobot v3.0 |
| 码托 Parcel Palletizing | `palletizing/` | `parcel_palletizing/` | 4 | 单臂 `UR5` + 吸盘 | LeRobot v3.0 |

- 每个大场景包含 **4 个小场景**，合计 **12 项任务**。
- 每个大场景训练并提交 **1 个模型**（由 `lerobot/pi05_base` 微调得到，覆盖该大场景全部 4 个小场景）；三个大场景共提交 **3 个模型**。
- 模型限制：必须基于 **`https://huggingface.co/lerobot/pi05_base`**。
- 数据来源：选手可以使用官方提供的数据集，也可以基于仓库提供的仿真场景自行采集数据（或两者结合）。
- 自测与成绩：每个大场景使用官方提供的 **20 + 20 个测试案例**（固定 20 + 随机 20）；最终通过率 = **3 个大场景通过率的平均值**。

---

## 2. 三大场景与 12 个小场景

### 2.1 供包（`induction/` → `parcel_induction/`）

#### 2.1.1 场景概述

- 机械臂：双臂 `aloha-agilex`（左右臂各 6 自由度 + 夹爪）。
- 作业流程：右侧料框取包裹 → 桌面中继点 `(0.03, -0.11)` 接力交接 → 左侧传送带上件。
- 包裹：全部**标签朝上**，尺寸随机；无翻面分支。
- 桌子高度：0.74 m。

#### 2.1.2 四个小场景

| task（环境任务名） | task_config（采集配置名） | 任务说明 | 步数上限 | 固定评测 seeds（5 个） |
|---|---|---|---|---|
| `place_parcel_single` | `place_parcel_single_cam` | 单包裹，随机尺寸 | 500 | `[0, 10, 20, 32, 42]` |
| `place_parcels_nolabel` | `place_parcels_nolabel_cam` | 两包裹串行，随机尺寸 | 700 | `[0, 14, 26, 42, 57]` |
| `place_parcels_same` | `place_parcels_same_cam` | 同形状两包裹串行 | 700 | `[0, 13, 26, 37, 51]` |
| `place_parcels_nolabel3` | `place_parcels_nolabel3_cam` | 三包裹串行，随机尺寸 | 1000 | `[0, 17, 37, 53, 74]` |

- 每个场景的采集 seed 快照共 50 个，位于 `induction/seeds/<task>_seed.txt`。
- 场景摆放随机性由 `seed` 唯一决定（`np.random.seed(seed)`），相同 seed 可完全复现。

#### 2.1.3 相机与观测

- 采集共记录 4 路相机：
  - `cam_head`：头部 D435
  - `cam_left_wrist` / `cam_right_wrist`：左右腕 D435_Wide90
  - `cam_third_view`：第三视角 D435_Wide75
- 采集数据与 LeRobot v3 数据集保留全部 4 路；模型实际输入由 checkpoint `config.json` 的 VISUAL `input_features` 决定：3 路 checkpoint 只用 `cam_head/cam_left_wrist/cam_right_wrist`，4 路 checkpoint 额外使用由固定 `front_camera` 提供的 `cam_third_view`。
- 评测客户端的 `front_camera → cam_third_view` 映射与数据转换一致；详见 `induction/docs/CAMERA_USAGE.md`。

#### 2.1.4 成功判定

- 仅策略评测（`is_test=True`）：包裹在**标签朝上**状态下与传送带面接触，即记该包裹成功；之后在传送带上翻滚/滑走不撤销。
- 多包裹场景需**全部包裹满足**才判定成功。
- 数据采集路径的成功判定逻辑不变。

---

### 2.2 分拣（`sorting/` → `parcel_sorting/`）

#### 2.2.1 场景概述

- 机械臂：双臂 `aloha-agilex`；桌面高度 0.74 m，配有双层开放货架（层高 0.42 m / 0.58 m）、箱体与垫片等资产。
- 任务均带有语言指令选择性，支持按颜色/指令进行搬运、下架、入箱和上架。
- **四个场景的目标颜色与件数都是固定配置（并非任意颜色、任意件数）**，每个场景具体固定的目标见 2.2.2；评测与官方 `4×80` 训练数据集使用同一套固定配置。

#### 2.2.2 四个小场景

| task（环境任务名） | 任务说明 | 步数上限 | 固定评测 seeds（5 个） |
|---|---|---|---|
| `crate_transfer_by_instruction` | 双箱转运：桌面两侧各一个无隔板长箱（x=±0.35，长轴沿 Y），左箱有货、右箱空；**目标固定为 1 个红色罐**（颜色与件数固定，不是任意颜色），指令点名红色罐，双臂经桌面中线接力把它从左箱搬到右箱，其余 3 个异色货物留原处 | 2000 | `[13, 113, 140, 153, 164]` |
| `shelf_pick_by_instruction` | 语言选择性下架：双层货架 6 个货物按颜色分组，桌面一个无隔板灰箱；**目标固定为 2 个黄色圆柱**（左右臂各取 1 个；颜色与件数固定，不是任意颜色），指令点名黄色圆柱，把 2 个黄柱从货架取下放入灰箱，其余 4 个异色货物必须留架 | 1800 | `[14, 81, 91, 101, 111]` |
| `sort_goods_from_shelf_into_crate` | 货架取货入箱：货架两层 4 个货物**固定为红罐、黄柱、蓝盒、绿盒各 1 个**（颜色与件数固定，不是任意组合），指令按固定顺序点名四件，侧面抓取 + 腕部俯仰 90° 平挂，放入桌面四色分区箱对应色区 | 1500 | `[0, 10, 20, 30, 40]` |
| `shelf_seed_by_color` | 按色分拣上架：4 个彩色盒**固定为红、黄、蓝、绿各 1 个**（颜色与件数固定，不是任意组合），初始位于墙边箱顶，夹取后腕部翻转平放，放到货架对应颜色垫片（左臂下层/右臂上层） | 1000 | `[0, 84, 21, 32, 42]` |

- 固定评测 seeds 按 `sorting/seeds/<task>_seed.txt` 的快照取值：除 `crate_transfer_by_instruction` 取索引（0, 10, 20, 30, 39）外，其余场景取每 10th 索引（0, 10, 20, 30, 40）。快照已与最终分发 `4×80` 数据集的 80 集逐集对齐（crate/shelf_pick 为单指令定向版数据集的真实种子），固定 20 的每条都对应数据集内一条存在成功专家轨迹的采集集。crate 场景跳过索引 40 的原因：该集（ep40）红色罐位于源箱左后角，采集时专家轨迹成功，但该布局在重放预检中不稳定，故固定集改取索引 39（ep39）以确保评测布局稳定复现。

#### 2.2.3 相机与指令

- 相机：头部 D435 + 手腕 D435，分辨率 320×240。
- 数据集中相机字段名为 `observation.images.cam_high`、`cam_left_wrist`、`cam_right_wrist`，若保留第四路则为 `cam_third_view`（来自固定 `front_camera`）；评测协议中相机名为 `cam_head`、`cam_left_wrist`、`cam_right_wrist`、`cam_third_view`（`cam_high` 即头部相机）。
- 指令模板位于 `sorting/description/task_instruction/<task>.json`，`seen` 模板与训练数据集 task 文本**逐字一致**，另提供 `unseen` 同义改写用于泛化测试。
- 评测默认指令（与训练数据集 task 文本逐字一致；四个场景的目标**颜色与件数均已固定，不是任意颜色/件数**，模型按指令执行即可）：
  - `crate_transfer_by_instruction`：`Move the red cans from the left crate to the right crate.` —— 场景固定为 **1 个红色罐**，其余共 3 个异色货物留原处（指令文本统一复用数据集任务文本的复数措辞，与训练时模型所见语言输入一致）
  - `shelf_pick_by_instruction`：`Pick the yellow cylinders from the shelf into the grey crate.` —— 场景固定为 **2 个黄色圆柱**（左右臂各一），其余 4 个异色货物必须留架
  - `sort_goods_from_shelf_into_crate`：`Take the red can, the yellow cylinder, the blue box and the green box from the shelf into matching zones.` —— 场景固定为**红罐、黄柱、蓝盒、绿盒各 1 件**，按指令顺序分别放入对应色区
  - `shelf_seed_by_color`：`Sort the goods onto the shelf by matching pad colour.` —— 场景固定为**四色盒各 1 件**，逐个放到同色垫片
- 上述颜色与件数由评测脚本通过 `COLLECT_FIXED_KIND` + `COLLECT_SINGLE_TARGET` / `COLLECT_PAIR_SPLIT` 锁定（与官方 `4×80` 数据集采集时的定向开关一致），固定 20 与随机 20 的每个案例只变化货物摆放姿态与位置，颜色与件数不变。

#### 2.2.4 成功判定

- 评测成功判定（`check_success()`）为**目标区位置判定**：
  - 被搬运货物落在目标箱体/货架槽位/垫片的目标区域内，且高度贴近支撑面；
  - 未参与搬运的货物保持在初始位置；
  - 双臂夹爪张开不夹带货物；
  - 货物就位后不再撤销。
- 四个任务统一执行穿模判定（货-货互穿严格一票否决、货-硬静态物穿透一票否决）；`shelf_seed_by_color` 额外允许货-垫片软接触按压，阈值为 8mm（垫片厚度 4mm + 通用基线 4mm）。
- 具体判定细节见各任务 `sorting/envs/<task>.py`。

---

### 2.3 码托（`palletizing/` → `parcel_palletizing/`）

#### 2.3.1 场景概述

- 环境名：`palletizing_v3`；机器人：**UR5 单臂 + 吸盘抓手**（6 关节 + 1 个吸盘二元吸附状态）。
- 作业内容：纸箱码垛 / 拆垛。
- 纸箱规格：
  | 规格 | 尺寸（mm） | 质量（kg） | 颜色 |
  |---|---|---|---|
  | S | 200 × 170 × 170 | 0.12 | white |
  | M | 244 × 219 × 165 | 0.18 | turquoise |
  | L | 416 × 365 × 324 | 0.6 | goldenrod |

#### 2.3.2 四个小场景

四个变体共用同一环境任务名 `palletizing_v3`（`env_cfg_type=single_ur5_suction`，配置 `env_cfg/palletizing_v3/tasks.yml`），以 `--variant T1..T4` 区分；不像供包/分拣那样每个小场景一个独立 task 名。

| 变体 | 任务指令 / 流程说明 | 步数上限（max_ticks） | 固定评测 seeds（5 个） |
|---|---|---|---|
| `T1` | 从传送带格口逐箱取同规格纸箱，并稳定码放到目标托盘。 | 48000（800 仿真秒） | `[9, 393, 782, 6459, 9988]` |
| `T2` | S 箱暂存缓冲 A，M 箱暂存缓冲 B，L 箱码到目标托盘；来料结束后先回收 M 再 S，禁止大压小。 | 60000（1000 仿真秒） | `[14, 7042, 8666, 9252, 9954]` |
| `T3` | 从上往下逐箱拆除规则垛，并将纸箱交给传送带送出。 | 48000（800 仿真秒） | `[17, 4837, 29228, 59992, 99078]` |
| `T4` | 从上往下逐箱拆除混合规格垛，保护剩余垛体并由传送带送出。 | 48000（800 仿真秒） | `[8, 366, 965, 8981, 9988]` |

- 固定评测 seeds 取自 `palletizing/seeds/<变体>_seed.txt` 的 clean-eligible（stress=1.0、suction_scale=1.0）训练 seed 升序并集，**等距抽 5**（索引 `round(i*(n-1)/4)`，见 `seeds/provenance.json`）；候选池规模 T1=51 / T2=52 / T3=59 / T4=46。逐 seed 完整布局 spec 见 `seeds/<变体>_specs.json`（含 `expected_source_sha256` / jitter / counts）。
- 场景摆放随机性由 `seed` 唯一决定，且必须走 **count=None 流**：`make_task(count=None)` 先从 seed 随机流抽 count（5–12）再抽 jitter；显式传 `count=N` 会跳过该抽取，使同 seed 的 jitter 整体错位（"同 seed 不同场景"）。训练采集、官方 fixed specs、提交评测均用 count=None 流。
- 客户端步数闸 = `max_ticks + 2`（T1/T3/T4 = 48002，T2 = 60002）。

#### 2.3.3 环境与数据规格

- 主要配置（`palletizing/env_cfg/palletizing_v3/tasks.yml`）：
  - 场景缩放 `scale: 0.30`；托盘尺寸 `1000 × 800 × 80 mm`；箱间隙 `gap_mm: 8`；堆叠上限 `stack_limit_mm: 1000`。
  - 物理频率 `physics_hz: 240`，控制/动作频率 `control_hz: 60`，相机频率 `camera_hz: 10`。
  - 相机分辨率 `640 × 480`；**本包标准模态 = 无深度（no-depth）+ 3 路 RGB：`head`（基座上方）/ `wrist`（左腕）/ `overview`（总览/第三视角，native `cam_third_view`）**，采集与转换须带 `--no-depth --overview`。脚本历史默认（head/wrist 两路 + depth、无 overview）仅为向后兼容，非本包标准（详见 `palletizing/README.md` §5.1）。
  - 判据阈值：`max_drift_m: 0.003`（3 mm）、`max_tilt_rad: 0.06`、`hold_seconds: 1.0`；步数/控制 tick 上限 `max_ticks: 48000`（T2 为 60000）。
  - 箱数 5–20（T2/T4 混合布局上限 12），T1/T3 规则任务箱型 S/M/L 轮转。
- 观测与动作（LeRobot v3.0 转换输出 schema）：
  - `embodiment=single_ur5_suction`，`ee_semantics=binary_vacuum`；
  - `observation.state` 7 维、`action` 7 维（6 关节 + 吸盘二元；`action` 为 absolute_qtarget），另有 `observation.tcp_pose` / `action.tcp_pose` 7 维（xyz + quat）；
  - 相机 `head` / `wrist` / `overview` 三路 RGB（640×480，**本包标准必备**，`overview` 即 `observation.images.overview`），**无深度**；
  - 转换脚本默认输出 `fps=10`（实际以各数据集 `meta/info.json` 为准）。

> **说明**：当前仓库 `palletizing/` 交付范围包括核心仿真（A）、专家演示/采集与 native 交付（B）、native → LeRobot v3.0 转换，以及**评测/模型推理链（C，已同步源仓修复后最终版）**：一键评测入口 `scripts/eval_submission.{sh,py}`、专用客户端 `scripts/eval_policy_pallet.py`、计分引擎 `eval_pallet_v3.py` / `pallet_v3_scoring.py` + `eval_cfg/pallet_v3_scoring.yaml`、模型 worker/bridge `policies/`、`XPolicyLab`（内置 `Lerobot_Pi05` 适配器 + `client_server`）、固定场景 `seeds/`、模板 `templates/` 与契约 `docs/EVAL_CONTRACT.md`。固定 20 条的 seed 列表见 §2.3.2 / §5.1。**模型权重、训练数据集（`lerobot_data/`）与评测结果（`eval_result/`）不随包发布**，需选手自备 checkpoint + GPU + `lerobot-py312` 环境跑评测（用法见 §5.3 码托）。其余流程（模型基座、每大场景一个模型、提交目录树、三大场景平均通过率）与其他两个大场景一致。

#### 2.3.4 相机与观测

- **3 路 RGB 相机（无深度）**：`cam_head`（基座上方）/ `cam_wrist`（左腕）/ `cam_overview`（总览/第三视角），原生 640×480（H×W = 480×640）@ 10Hz，`use_depth=false`。
- **与供包的区别**：供包的 `cam_third_view` 仅观测、不入模型；码托的 `overview` **参与训练与推理**（released π0.5 为 3 相机 checkpoint），评测/模型 demo 的 `get_obs` 必须 `include_overview=True`，否则缺 overview 帧报错。
- 相机由 checkpoint 的 VISUAL `input_features` 自动推导（过滤 pi05 占位 `empty_camera_*`）：3 路模型推导 head/wrist/overview，2 路模型推导 head/wrist；显式 `cameras` 列表须匹配 checkpoint。
- **观测/动作协议**（`data_format_version: v1.0`，单臂 7 维）：`state.joint_state[6]`（qpos rad）+ `state.ee_joint_state[1]`（真空）；`action_type=joint`，每行 7 维 `[arm_joint_state(6 绝对 qtarget rad), ee_joint_state(1 二值真空)]`（obs 输入键与 action 输出键刻意不同，demo_policy 标准）；真空 `binary_vacuum`，1=ON/0=OFF，`>=0.5` 二值化。
- **节奏**：`frequency=10` 为策略行率（chunk 行率），仿真控制 60Hz，STRIDE=6 插值闸在客户端；每次推理执行 `n_exec=action_chunk_steps`（默认 10）行，每行在 6 tick 内线性展开，一次推理覆盖 `6*n_exec` tick。
- **连接/运行**：传输 `legacy_tcp`（`client_server.tcp.model_client.ModelClient`；lerobot-py312 缺 websockets/msgpack，ws 不可用）；`env_cfg_type=single_ur5_suction`；`num_workers` 强制 1（适配器有状态单环境）；动作反归一化以 checkpoint QUANTILES postprocessor 为权威，外部 `norm_stats` 覆盖被拒绝（须 null）。详见 `palletizing/docs/EVAL_CONTRACT.md` §1。

#### 2.3.5 成功判定与计分

- **二值成功判定**（`check_success()` 合取，与供包/分拣同口径）：`task.done and task.success and report.success and report.done and report.audit.passed and not report.failure`。T1/T2 需全部 count 箱 grounded 在目标托盘、平稳不倒塌且审计通过；T3/T4 需全部箱被传送带送出（`len(delivered)==count`）。任一不满足即 success=False。
- **固定 episode 复现闸 `repro_check`**：L1 源指纹（`source_sha256`）、L2 jitter、L3 counts/count/stress/suction_scale 逐位复现，任一不符即 raise（固定布局必须可复现）。
- **停止规则（无系统干预早停）**：每个场景只以"最长时间（max_ticks）"或"任务完成"停止；碰撞/失封/掉落等过程闸不再提前终止，只记录 `fault_stats`；碰撞否决被放行（`natural_collision: true`），由 PhysX 自然接触力裁决，不覆盖策略指令；关节指令在物理限位处饱和截断（不 raise 崩溃）；结算前有 `settle_wait_seconds=1.0` 静止等待窗，再按终态几何计分。
- **新计分契约（过程分 + 任务分，环境完全冻结）**：
  - 过程分（逐纸箱终态均值，∈[0,1]）：T1/T2 单箱 = 投影面积比（箱 footprint 与托盘 footprint 交集 ÷ 箱 footprint，grounded + 倾倒闸 ≤0.07rad）；T3/T4 单箱被送出 = 1 否则 0。
  - 任务分（3 子分默认各 1/3）：完成 completion（全部就位/送出）、合规 compliance（无倾倒 + 无越界 ≤0.002m + 零大压小）、空间利用率 space（T1/T2 以 plan 最优布局为参照的高度/footprint 紧凑度，T3/T4 默认 1）。
  - 场景综合分 = `0.5·过程分 + 0.5·任务分`；**4 任务等权、任务内各场景等权**聚合。超 max_ticks 仍未完成 → 任务分 = 0，过程分按终态已放置箱计（不抹掉过程进展）。
  - 每场景输出 `per_box` / `compliance_flags` / `fault_stats` / `sim_seconds` / `completion_seconds`（完成耗时，未完成为 null）/ `repro_check` 等明细。常量集中在 `eval_cfg/pallet_v3_scoring.yaml`（仅评测侧可调，不改环境）。详见 `palletizing/README.md` §9。


---

## 3. 数据获取

### 3.1 官方数据集

官方数据集下载地址（`oss_export_20261217.tar.gz`，约 15.86 GB）：

```text
https://4px-eai.oss-cn-shenzhen.aliyuncs.com/downloads/oss_export_20261217.tar.gz?OSSAccessKeyId=LTAI5tA4JVJGLhuBPGthQ3Fx&Expires=1800547199&Signature=zvXiyNjhUEoBCJvcV3XsCjFo5Nc%3D
```

解压后按三大场景组织，共包含 **12 个 LeRobot v3.0 数据集**（每个大场景 4 个任务）：

```text
oss_export_20261217/
├── induction/
│   ├── place_parcel_single_cam-place_parcel_single-aloha_agilex-joint/
│   ├── place_parcels_nolabel_cam-place_parcels_nolabel-aloha_agilex-joint/
│   ├── place_parcels_same_cam-place_parcels_same-aloha_agilex-joint/
│   └── place_parcels_nolabel3_cam-place_parcels_nolabel3-aloha_agilex-joint/
├── sorting/
│   ├── crate_transfer_by_instruction_red_80ep_uni/
│   ├── shelf_pick_by_instruction_yellow_80ep_uni/
│   ├── shelf_seed_by_color_80ep_uni/
│   └── sort_goods_from_shelf_into_crate_80ep_uni/
└── palletizing/
    ├── T1/
    ├── T2/
    ├── T3/
    └── T4/
```

每个数据集均为标准 LeRobot v3.0 目录结构：

```text
<dataset>/
├── meta/
│   ├── info.json
│   ├── stats.json
│   ├── tasks.parquet
│   └── episodes/...
├── data/
│   └── chunk-000/file-000.parquet
└── videos/
    └── observation.images.<camera_name>/chunk-000/file-000.mp4
```

数据规格概览（具体 episode 数、帧数、归一化统计等以各数据集 `meta/info.json`、`meta/stats.json` 为准）：

| 场景 | 官方数据集 | 数据量 | 观测/动作 | 相机字段 |
|---|---|---|---|---|
| 供包 | 4 个（见上） | 每任务 50 条 episode（采集成功快照） | `observation.state` / `action` 均 `[14]`（float32，关节 + 夹爪） | `cam_high`、`cam_left_wrist`、`cam_right_wrist`、`cam_third_view`（按 checkpoint VISUAL 特征选择送入） |
| 分拣 | 4 个（见上） | 每任务 80 条 episode | `observation.state` / `action` 均 `[14]`（float32，关节 + 夹爪） | `cam_high`、`cam_left_wrist`、`cam_right_wrist`（如数据集/ckpt 含 `cam_third_view` 也支持） |
| 码托 | 4 个（`T1`~`T4`） | 以 `meta/info.json` 为准 | `observation.state` / `action` 均 7 维（6 关节 + 吸盘二元），含 `tcp_pose` | `head`、`wrist`、`overview`（`cam_third_view`）三路 RGB，**无深度**（本包标准） |

说明：
- 官方分拣数据集中 `crate_transfer_by_instruction` 目标为**红色罐**、`shelf_pick_by_instruction` 目标为**黄色圆柱**，与评测默认指令/目标颜色锁定保持一致。
- 供包与分拣训练/推理输入协议为 `action_type=joint`（14 维）、`frequency=30`，默认三路相机，支持 checkpoint 自动使用第四路 `cam_third_view`（来自固定 `front_camera`）；具体以 `induction/docs/EVAL_CONTRACT.md`、`sorting/docs/EVAL_CONTRACT.md` 与 `templates/infer_params.yaml` 为准。
- 码托训练/推理输入协议为 `action_type=joint`（7 维：6 关节 + 吸盘二元）、`frequency=10`（仿真控制 60Hz，STRIDE=6）、三路 RGB 相机 head/wrist/overview（**无深度**）；具体以 `palletizing/docs/EVAL_CONTRACT.md` 与 `palletizing/templates/infer_params.yaml` 为准。

### 3.2 自行采集数据

选手可根据仓库提供的仿真场景自行采集数据（也可与官方数据集混合使用）。自采数据须整理/转换为 **LeRobot v3.0** 格式后用于训练，并在提交包 `docs/data_report.md` 中说明来源、命令、commit、seeds 与条数。

#### 3.2.1 供包 / 分拣通用环境安装

**重要**：仓库中的双臂机器人模型（`box2_Link.dae`，每份约 215MB）以 gzip 压缩格式存放（`*.dae.gz`），以避免超过 GitHub 单文件大小限制。克隆仓库后必须先解压，否则场景将无法加载机器人外观模型。

以下命令分别在 `induction/` 或 `sorting/` 根目录执行：

```bash
# 0) 解压模型文件（在仓库根目录执行；必须做一次，重复执行安全）
bash ../setup_meshes.sh

# 1) 建议 Python 3.10 + NVIDIA GPU + 支持 Vulkan 的驱动
# 2) 安装 Python 依赖
pip install -r requirements.txt

# 3) 安装仓库内置 curobo（运动规划，版本 0.7.8）
cd envs/curobo && pip install -e . && cd ../..

# 4) 生成 curobo 资产绝对路径配置（克隆后必跑一次）
python scripts/update_embodiment_config_path.py

# 5) 场景冒烟验证（以 <task> 和 seed 为例）
python scene_smoke.py <task> <seed>
```

#### 3.2.2 供包数据采集

在 `induction/` 根目录执行：

```bash
cd induction

python scripts/collect_data.py place_parcel_single    place_parcel_single_cam
python scripts/collect_data.py place_parcels_nolabel place_parcels_nolabel_cam
python scripts/collect_data.py place_parcels_same    place_parcels_same_cam
python scripts/collect_data.py place_parcels_nolabel3 place_parcels_nolabel3_cam
```

- 采集流程：先仿真积累成功 seed（写入 `seed.txt` 与 `_traj_data/`），攒够 `episode_num` 后统一回放存盘 hdf5 + mp4 + 语言指令；中断后重跑会读取 `seed.txt` 自动续采。
- `episode_num` 可在对应 `env_cfg/task_config/*.yml` 修改（当前为 50）。
- 输出目录：`induction/data_cam/<cfg>/<task>/aloha_agilex/{data,video,instruction}/`。
- 采集 seed 快照：`induction/seeds/<task>_seed.txt`（各 50 个）；单个 seed 可用 `python scene_smoke.py <task> <seed>` 复现。
- 相机：采集会保存 4 路视频，但进入策略模型的只有 `cam_head`、`cam_left_wrist`、`cam_right_wrist`；`cam_third_view` 仅作观测/回放。

#### 3.2.3 分拣数据采集

在 `sorting/` 根目录执行：

```bash
cd sorting

python scripts/collect_data.py crate_transfer_by_instruction crate_transfer_by_instruction_cam
python scripts/collect_data.py shelf_pick_by_instruction shelf_pick_by_instruction_cam
python scripts/collect_data.py sort_goods_from_shelf_into_crate sort_goods_from_shelf_into_crate_cam
python scripts/collect_data.py shelf_seed_by_color shelf_seed_by_color_cam
```

- 流程同上：先仿真攒成功 seed，再回放保存 hdf5 + mp4 + `instruction/episode_<idx>.json`（含 seen / unseen 指令）；`episode_num` 当前为 80。
- 输出目录：`sorting/data/<cfg>/<task>/aloha_agilex/{data,video,instruction}/`。
- 采集 seed 快照：`sorting/seeds/<task>_seed.txt`（各 80 个）；如需按快照重放，将其复制为 `sorting/data/<cfg>/<task>/aloha_agilex/seed.txt`，并将 yml 的 `use_seed` 改为 `true`。
- 若需单独生成指令：`python description/utils/generate_episode_instructions.py <task> <cfg> --seed 7`（需先完成采集生成 `scene_info.json`）。

#### 3.2.4 码托数据采集与转换

码托仿真/采集/演示/分片合并使用 `RoboTwin_py310`（Python 3.10，关键包：`sapien`、`mplib`、`transforms3d`、`numpy`、`h5py`、`pyyaml`、`Pillow`、`flask`、`opencv-python`、`open3d`）；native → LeRobot v3.0 转换使用 `lerobot-py312`（Python 3.12 + 官方 `lerobot` SDK，硬性要求 SDK 写出 `CODEBASE_VERSION == 'v3.0'`）。两套环境 ABI 互斥，按用途分开使用。

> GPU 后端统一切换：`ROBOTWIN_GPU_PROFILE=amd|nvidia|auto`。AMD 使用 MPLib + SAPIEN 默认光栅化，NVIDIA 使用 CuRobo + RT；AMD 无需安装 CuRobo。

```bash
cd palletizing/
PY=/path/to/RoboTwin_py310/bin/python

# ★ 本包标准模态（无深度 + 3 路 RGB head/wrist/overview）：四个变种各采 10 条（默认 --episodes 50）
$PY scripts/collect_pallet_v3.py --task all --episodes 10 --no-depth --overview

# 自定义箱数/箱型（仅 T1/T3 规则任务；标准模态）
$PY scripts/collect_pallet_v3.py --task T1 --episodes 5 --count 8 --sku L --no-depth --overview

# 精确复现指定 seed（标准模态）
$PY scripts/collect_pallet_v3.py --task T3 --seed 0,3,7 --no-depth --overview
```

采集输出布局：

```text
palletizing/data/<task_name>/          # 默认 task_name=palletizing_v3
├── _raw/<variant>/seed_XXXXXXXXXX/    # 60Hz 审计 raw：episode.h5、head.mp4、wrist.mp4、report.json
└── <variant>/                         # native 交付
    ├── seed.txt
    ├── scene_info.json
    ├── instruction/episode_XXXXXXX.json
    ├── data/episode_XXXXXXX.hdf5
    └── video/episode_XXXXXXX.mp4
```

转换为 LeRobot v3.0：

```bash
cd palletizing/
PY312=/path/to/lerobot-py312/bin/python

# 探针：确认官方 SDK 写出 v3.0
$PY312 scripts/convert_pallet_v3_lerobot.py --probe-sdk

# ★ 本包标准模态：将 native 交付全部变种转换为 LeRobot v3.0（无深度 + 3 路 RGB，默认输出到 lerobot_data/）
$PY312 scripts/convert_pallet_v3_lerobot.py --task all --no-depth --overview

# 只转 T1 / 早期检查前 5 条（标准模态）
$PY312 scripts/convert_pallet_v3_lerobot.py --task T1 --no-depth --overview --input data/palletizing_v3 --output-root lerobot_data
$PY312 scripts/convert_pallet_v3_lerobot.py --task T1 --preview 5 --no-depth --overview
```

- **本包标准模态 = 无深度 + 3 路 RGB（head/wrist/overview），采集与转换均须 `--no-depth --overview`**；`--no-depth` 关闭深度（仅 RGB + 校准），`--overview` 采集总览相机（native `cam_third_view`，转换后为 `observation.images.overview`）。脚本不加开关的历史默认（depth + head/wrist 两路）仅向后兼容，非本包标准。
- `convert_pallet_v3_lerobot.py` 支持 `--images`（用无损 image 特征替代 video 特征）、`--failures`（转出保留的失败 episode）等参数，详见 `palletizing/README.md` §7。
- 本地专家演示/网页面板（专家驱动，不代表学习模型成绩）：
  ```bash
  $PY scripts/pallet_demo_v3.py --task T1 --seed 0
  $PY scripts/pallet_demo_v3.py --panel --port 8785
  ```
  详细说明见 `palletizing/demo/palletizing_v3/DEMO.md`。

#### 3.2.5 自采数据的 LeRobot v3.0 整理

- 供包/分拣采集产出为 native hdf5 + mp4 + instruction；训练前需按 LeRobot v3.0 规范整理为 `meta/ + data/ + videos/` 目录结构。仓库 `XPolicyLab/scripts/` 提供数据格式转换脚本（如 `transform_lerobot_v30_format.py`、`transform_lerobot_v21_format.py`、`transform_aloha_hdf5_format.py`），具体使用可按脚本 `--help` 与 `XPolicyLab` 文档执行；也可使用官方 LeRobot SDK 按 v3.0 规范写出。
- 码托已提供一键转换脚本 `palletizing/scripts/convert_pallet_v3_lerobot.py`。
- 无论使用官方数据、自采数据或混合，均需在提交包 `docs/data_report.md` 中清晰记录来源与处理流程。

---

## 4. 模型与训练限制

1. **模型基座固定**：必须采用 **`https://huggingface.co/lerobot/pi05_base`**（开源 π0.5），在其基础上微调/训练；不得使用其他基座模型。
2. **按大场景提交模型**：每个大场景提交 1 个模型，覆盖该大场景的 4 个小场景；共 3 个模型（`parcel_induction`、`parcel_sorting`、`parcel_palletizing` 各一）。
3. **模型格式**：使用 LeRobot policy checkpoint 格式。每个大场景 `models/` 目录至少应包含：
   - `config.json`：LeRobot 策略配置；
   - `model.safetensors`：模型权重；
   - `policy_preprocessor.json`、`policy_postprocessor.json`：观测/动作预处理器与后处理器配置；
   - `inference.yaml`：推理参数说明/配置（参考 `induction/templates/inference.yaml` 与 `templates/infer_params.yaml`，填写协议、观测相机、动作类型、频率、chunk 大小、归一化、dtype、设备等）。
   > 若训练所用 LeRobot 版本同时产出 `policy_preprocessor.safetensors` / `policy_postprocessor.safetensors`，建议一并放入 `models/`，确保评测入口 `--model-path` 可直接加载。
4. **推理框架**：官方评测框架 `XPolicyLab` 内置 `Lerobot_Pi05` 适配器，统一使用 stock LeRobot 0.7.x（`PI05Policy.from_pretrained` + `make_pre_post_processors`，transformers 5.x，无补丁；checkpoint 自带 processor/tokenizer）加载 π0.5 checkpoint，兼容 NVIDIA CUDA 与 AMD ROCm；内置评测链路使用 `legacy_tcp`。入口自动探测 conda 仿真环境与策略环境，也可通过 `LEROBOT_PI05_PYTHON`、`--policy-env`、`--eval-env-conda-env` 指定。
5. **固定部分不得修改**：仿真环境（`envs/`、`env_cfg/`、`description/`、`assets/`、`seeds/`）、官方采集/评测脚本（`scripts/`）及 `XPolicyLab/` 由官方仓库提供；选手提交的 `code/` 为自研训练/推理/复现代码，评测以官方未修改的代码与测试案例为准。

---

## 5. 评测规则与自测口径

### 5.1 官方 20 + 20 测试案例

每个大场景的评测由 **40 条测试案例**组成，按 4 个小场景等量分配：

- **固定 20 条**：每个小场景 5 条固定 seed，每次评测一致。
  - 供包固定 seeds：
    - `place_parcel_single`：`[0, 10, 20, 32, 42]`
    - `place_parcels_nolabel`：`[0, 14, 26, 42, 57]`
    - `place_parcels_same`：`[0, 13, 26, 37, 51]`
    - `place_parcels_nolabel3`：`[0, 17, 37, 53, 74]`
  - 分拣固定 seeds：
    - `crate_transfer_by_instruction`：`[13, 113, 140, 153, 164]`
    - `shelf_pick_by_instruction`：`[14, 81, 91, 101, 111]`
    - `sort_goods_from_shelf_into_crate`：`[0, 10, 20, 30, 40]`
    - `shelf_seed_by_color`：`[0, 84, 21, 32, 42]`
  - 码托固定 seeds（每变体 5 条，取自 `palletizing/seeds/<变体>_seed.txt` 的 clean-eligible 训练 seed 升序并集等距抽 5，见 `seeds/provenance.json`；布局 spec 见 `seeds/<变体>_specs.json`）：
    - `T1`：`[9, 393, 782, 6459, 9988]`
    - `T2`：`[14, 7042, 8666, 9252, 9954]`
    - `T3`：`[17, 4837, 29228, 59992, 99078]`
    - `T4`：`[8, 366, 965, 8981, 9988]`
- **随机 20 条**：每个小场景 5 条，每次评测现场随机生成候选 seed。
  - 候选 seed 排除该大场景全部采集 seed，且场景间不重复；
  - 先用脚本化专家 `play_once()` + `check_success()` 预检布局可解性，不可解/不稳定 seed 自动跳过并补足到 5 条；
  - `summary` 只记录实际评测 seed 与成功率，`--random-seed` 可复现本次随机批次，默认每次自动生成。

### 5.2 通过率计算

- 每条测试案例按环境 `check_success()` 判定：成功记 1，失败记 0；多包裹场景需全部包裹满足（供包）或全部目标满足（分拣/码托）。
- 码托除二值成功外，评测还按**新计分契约**输出每场景过程分/任务分/综合分（`0.5·过程 + 0.5·任务`，4 任务等权、任务内场景等权）与逐箱明细、完成耗时（见 §2.3.5 与 `palletizing/README.md` §9）；`summary` 以等权综合分为头条、二值 success 为次要。
- 每个大场景的通过率：
  ```text
  大场景通过率 = 该大场景 40 条测试案例中成功条数 / 40
              = 该大场景 4 个小场景通过率（各 10 条）的平均值
  ```
- 初赛最终通过率：
  ```text
  最终通过率 = (供包通过率 + 分拣通过率 + 码托通过率) / 3
  ```
- 固定 20 条可逐 seed 对齐；随机 20 条按同分布成功率对比；本地自测结果仅用于提交材料与复现参考，**最终成绩以主办方复评结果为准**。

### 5.3 本地一键评测（供包 / 分拣）

> 前提：已按对应场景安装仿真依赖；评测前执行 `pip install -e <induction|sorting>/XPolicyLab`。

#### 供包

```bash
cd induction

# 固定 20 + 现场随机 20，共 40 条
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir>

# 可选：传入推理参数 / 覆盖少量参数
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir> \
  --infer-params templates/infer_params.yaml \
  --dtype bf16 --action-chunk-steps 25 --gpus 0

# 可选：切换 unseen 指令或固定提示词覆盖（默认按采集同分布 seen 指令现场生成）
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir> \
  --instruction-type unseen \
  --prompt place_parcel_single='Pick up the parcel and place it on the conveyor belt with the label facing up.'
```

- `--model-path`：LeRobot checkpoint 目录（`config.json` + `model.safetensors` + processor 配置），或包含 `pretrained_model/` / `checkpoints/...` 的父目录（自动查找）。提交包中可直接指向 `parcel_induction/models`（需确保其内容可直接被 LeRobot 加载）。
- 默认协议：`action_type=joint`（14 维）、`frequency=30`、默认三路相机 `cam_head/cam_left_wrist/cam_right_wrist`（checkpoint 含第四路时自动补入来自固定 `front_camera` 的 `cam_third_view`）。
- 默认提示词：`instruction_type=seen`，每个 episode 按 seed 用与 `scripts/collect_data.py` 同源的 `generate_episode_instructions` 现场生成；可选 `unseen`；可用 `prompts` / `--prompt` 固定覆盖部分或全部场景。
- 可覆盖参数：`dtype`（`auto|bf16|fp32`）、`action_chunk_steps`（0=checkpoint 默认）、`inference_seed`、`random_seed`、`cameras`、`gpus` 等；`norm_stats` / `tokenizer_path` 保持 `null`（checkpoint 自带 processor/tokenizer 为权威），详见 `induction/templates/infer_params.yaml`。
- 输出：`induction/eval_result/eval_submission/<时间戳>/summary.json`、`summary.txt`（分场景 fixed/random/total 成功数、完成数、成功率、实际评测 seeds）与逐场景日志 `scenes/<task>/{fixed,random}/eval.log`；退出码非 0 表示有场景失败或未跑满。

#### 分拣

```bash
cd sorting

# 固定 20 + 现场随机 20，共 40 条
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir>

# 可选：传入推理参数 / 覆盖少量参数
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir> \
  --infer-params templates/infer_params.yaml \
  --dtype bf16 --action-chunk-steps 25 --gpus 0
```

- 默认协议：`action_type=joint`（14 维）、`frequency=30`、默认三路相机 `cam_head/cam_left_wrist/cam_right_wrist`（checkpoint 含第四路时自动补入来自固定 `front_camera` 的 `cam_third_view`）。
- 默认四场景指令与训练数据集措辞逐字一致，且 `crate_transfer_by_instruction` / `shelf_pick_by_instruction` 自动注入固定目标颜色（红色罐 / 黄色圆柱）；可用 `prompts` 等参数覆盖，详见 `sorting/templates/infer_params.yaml`。
- 输出：`sorting/eval_result/eval_submission/<时间戳>/summary.json`、`summary.txt` 与 `scenes/<task>/{fixed,random}/eval.log`。

#### 码托

> 前提：仿真侧 `RoboTwin_py310`（sapien 3.0.1），策略侧 `lerobot-py312`（torch + lerobot>=0.7.1 PI05，stock transformers 5.x）+ GPU；评测前执行 `pip install -e palletizing/XPolicyLab`。模型权重不随包发布，需自备 LeRobot PI05 微调 checkpoint。

```bash
cd palletizing

# 干跑：校验编排/契约块/相机推导/排除并集，不占 GPU
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir> --dry-run

# 固定 20 + 现场随机 20，共 40 条（每变体 5 固定 + 5 随机）；GPU 严格空闲闸
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir> \
  --infer-params templates/infer_params.yaml \
  --dtype bf16 --action-chunk-steps 10 --gpus 0
```

- `--model-path`：LeRobot PI05 微调 checkpoint 目录（`config.json`(type==pi05) + `model.safetensors` + pre/post processor 的 `.json`/`.safetensors`），或含 `pretrained_model/` / `checkpoints/<step>/` 的父目录（自动钻取）。提交包中可指向 `parcel_palletizing/models`（需确保其内容可直接被 LeRobot 加载）。
- 默认协议：`action_type=joint`（7 维：6 关节 + 吸盘二元）、`frequency=10`（仿真控制 60Hz，STRIDE=6）、`action_chunk_steps=10`、三路 RGB 相机 head/wrist/overview（**无深度**，由 checkpoint VISUAL 特征自动推导）、`norm_stats=null`（checkpoint QUANTILES postprocessor 权威）、传输 legacy_tcp、`num_workers=1`。
- 调用链：`eval_submission.sh → eval_submission.py`（编排 T1–T4 × {fixed,random} 8 jobs，GPU/conda 探测、契约块、严格空闲闸）`→ eval_policy.sh`（palletizing_v3 分支）`→ XPolicyLab/policy/Lerobot_Pi05`（policy server，lerobot-py312）`+ scripts/eval_policy_pallet.py`（仿真客户端，RoboTwin_py310）。
- 固定 20 过 `repro_check`（L1 源指纹 / L2 jitter / L3 counts）逐位复现；随机 20 现场生成候选（默认 100/变体），排除训练 seed 并集 + 已发布 `data/palletizing_v3*/T*/seed.txt` + `mission/recollect_seeds/T*.txt`，经脚本化专家 `play_once()` 预检可解性，不可解/不稳定自动跳过补足；`--random-seed` 可复现本次随机批次。
- 可覆盖参数：`--dtype`（auto/bf16/fp32）、`--action-chunk-steps`、`--cameras`、`--tasks`、`--fixed-episodes`、`--random-episodes`、`--max-ticks`、`--gpus`、`--allow-busy-gpus`（仅调试）等，详见 `palletizing/templates/infer_params.yaml` 与 `palletizing/docs/EVAL_CONTRACT.md`。
- 输出：`palletizing/eval_result/eval_submission/<时间戳>/summary.json`、`summary.txt`（含契约块：等权综合分头条、二值 success 次要）与逐场景 `scenes/<变体>/{fixed,random}/eval.log`、`report.json`（§2.3.5 全明细）；退出码非 0 表示有场景失败或未跑满 40 条。
- 自测完成后按提交规范写入 `parcel_palletizing/docs/results.json` 与 `logs/validation.log`（固定 20 逐 seed 对齐，随机 20 记录实际 seed）。

---

## 6. 最终提交材料规范

最终提交目录命名为 **`团队名称_初赛提交材料/`**，目录结构如下（严格按此组织）：

```text
团队名称_初赛提交材料/
├── README.md                       # 提交说明
├── parcel_induction/               # 供包
│   ├── models/                     # 模型
│   │   ├── config.json
│   │   ├── inference.yaml          # 推理参数
│   │   ├── model.safetensors
│   │   ├── policy_postprocessor.json
│   │   └── policy_preprocessor.json
│   ├── datasets/                   # 训练使用的LeRobot v3数据集
│   │   ├── meta/
│   │   ├── data/
│   │   └── videos/
│   ├── code/                       # 可复现的代码包
│   │   ├── README.md               # 复现说明
│   │   └── ...
│   └── docs/
│       ├── project_report.md       # 问题解决思路报告
│       ├── data_report.md          # 数据集说明
│       ├── logs/
│       │   └── validation.log      # 本地验证日志
│       ├── results.json            # 自测结果
│       └── videos/
│           └── demo.mp4
├── parcel_sorting/                 # 结构同上
└── parcel_palletizing/             # 结构同上
```

### 6.1 顶层 `README.md`

提交说明需至少写清：

- 团队名称、联系方式（如有）、提交日期；
- 三个大场景与 4 个小场景的映射（task_name / task_config / seeds）；
- 每个大场景模型路径、基座模型（`lerobot/pi05_base`）、权重文件校验信息（如 sha256）；
- 推理参数说明（`action_type`、`frequency`、观测相机、dtype、action chunk 等）与本地复现/自测命令；
- 数据来源概述（官方数据集 / 自采，详见各场景 `docs/data_report.md`）；
- 自测结果汇总表（固定 20 + 随机 20，各大场景及总分）；
- 已知限制与说明；
- 声明：**最终成绩以主办方复评结果为准**。

参考模板：`induction/templates/submission_README.md`、`sorting/templates/submission_README.md`。

### 6.2 每个大场景目录通用说明

`parcel_induction/`、`parcel_sorting/`、`parcel_palletizing/` 各自独立包含完整材料：

#### `models/`（模型）

- `config.json`、`model.safetensors`、`policy_preprocessor.json`、`policy_postprocessor.json`：LeRobot checkpoint 必需文件；
- `inference.yaml`：推理参数（可按 `templates/inference.yaml` 与 `templates/infer_params.yaml` 填写；码托注明单臂 UR5 吸盘、7 维 state/action（6 关节 + 吸盘二元）、`action_type=joint`、`frequency=10`（仿真控制 60Hz，STRIDE=6）、三路 RGB 相机 head/wrist/overview（**无深度**）、`norm_stats=null` 等）；
- 每个大场景只能提交一个覆盖 4 个小场景的模型，模型基座必须为 `lerobot/pi05_base`；
- 若 checkpoint 加载还需要 processor 的 `.safetensors` 文件，建议一并放入 `models/`，确保本地 `eval_submission.sh --model-path` / 官方复评入口可直接加载。

#### `datasets/`（训练数据）

- 放置该大场景训练实际使用的 **LeRobot v3.0 数据集**，包含完整的 `meta/`、`data/`、`videos/`；
- 可使用官方数据集、自行采集并转换的数据，或二者混合/合并；若包含多个小场景数据，需保证 LeRobot v3.0 结构可被官方 SDK 读取；
- 具体来源、数据集名称/批次、episode 数、采集 seeds、commit、是否补采等内容写入 `docs/data_report.md`。

#### `code/`（可复现代码包）

- 包含训练、数据转换、推理/服务封装（如有）、本地评测等可复现代码；
- 必须包含 `code/README.md`，写明：
  - 环境依赖与版本（Python、PyTorch、LeRobot、transformers 等）；
  - 数据准备流程（官方数据使用方式或自采/转换命令）；
  - 训练命令、关键超参与随机种子；
  - 推理与自测命令；
  - 与提交的 `models/`、`datasets/`、`docs/` 的对应关系。
- 无需重复提交官方仓库已有的固定仿真/评测代码；不得在代码中包含对官方固定部分的修改或绕过评测的实现。

#### `docs/`（报告、日志与演示）

- `project_report.md`（问题解决思路报告）：任务理解、各小场景难点、模型/训练/推理方案、数据处理策略、实验对比、失败案例分析与改进思路等；
- `data_report.md`（数据集说明）：
  - 使用官方数据集：写明数据集名称、来源批次、episode 数、字段/相机、是否进行合并或二次处理；
  - 使用自采数据：写明对应场景代码 commit（induction / sorting / palletizing）、采集命令、`seeds/<task>_seed.txt`、采集参数（条数、箱数/箱型、深度/总览等）、是否补采、native → LeRobot v3.0 转换方式；
  - 说明训练/验证划分与自测固定 seeds、随机 seeds 的关系（随机评测会排除采集 seeds）；
- `logs/validation.log`（本地验证日志）：保留本地自测运行日志，建议包含：
  - 运行命令、环境/依赖、dtype、chunk steps、GPU 等配置；
  - 固定 20 条逐 seed 的通过/失败记录与失败原因；
  - 随机 20 条的实际评测 seeds（`--random-seed` 及 summary 中记录的 seeds）与结果；
  - 按小场景/大场景汇总的成功数、完成数、通过率；
- `results.json`（自测结果）：建议结构示例如下（仅字段示意，请填入真实自测数据）：
  ```json
  {
    "team": "<团队名称>",
    "base_model": "lerobot/pi05_base",
    "overall_pass_rate": 0.0,
    "scenes": {
      "parcel_induction": {
        "model": "parcel_induction/models",
        "action_type": "joint",
        "frequency": 30,
        "fixed": { "success": 0, "total": 20, "seeds": { "place_parcel_single": [0, 10, 20, 32, 42], "place_parcels_nolabel": [0, 14, 26, 42, 57], "place_parcels_same": [0, 13, 26, 37, 51], "place_parcels_nolabel3": [0, 17, 37, 53, 74] } },
        "random": { "success": 0, "total": 20, "random_seed": null, "seeds": {} },
        "total": { "success": 0, "total": 40, "pass_rate": 0.0 }
      },
      "parcel_sorting": { "...": "结构同上（4 个小场景固定 seeds 见第 5.1 节）" },
      "parcel_palletizing": { "...": "结构同上（action_type=joint、frequency=10；4 变体固定 seeds 见 §5.1：T1[9,393,782,6459,9988] / T2[14,7042,8666,9252,9954] / T3[17,4837,29228,59992,99078] / T4[8,366,965,8981,9988]；用 palletizing/scripts/eval_submission.sh 记录实际固定/随机 seeds、二值 success 与等权综合分）" }
    }
  }
  ```
- `videos/demo.mp4`（演示视频）：可正常播放的演示视频，展示该大场景 4 个小场景中的代表性任务或完整自测片段，建议附带任务名称/seed 标注。

### 6.3 提交前检查清单

- [ ] 提交根目录名称为 `团队名称_初赛提交材料/`，三个大场景目录齐全、目录树符合规范；
- [ ] 每个大场景恰好一个模型，且基座为 `lerobot/pi05_base`，`models/` 内文件可被 LeRobot / 评测入口加载；
- [ ] `datasets/` 为 LeRobot v3.0 结构（`meta/`、`data/`、`videos/`），且与 `data_report.md` 一致；
- [ ] 自测按每个大场景固定 20 + 随机 20（共 40 条）完成，`results.json`、`logs/validation.log` 数据一致；
- [ ] `code/README.md` 可复现，未修改或绕过官方固定仿真/评测部分；
- [ ] `docs/project_report.md`、`data_report.md`、`videos/demo.mp4` 完整；
- [ ] 顶层 `README.md` 含自测汇总与“最终成绩以主办方复评结果为准”声明；
- [ ] 不提交无关的缓存、临时产物或官方已有大资产副本（除非提交规范明确要求）。

---

## 7. 仓库参考文档

- 供包：
  - `induction/README.md`：场景、安装、采集、20+20 一键评测、固定 seeds
  - `induction/docs/EVAL_CONTRACT.md`：评测契约与复评流程
  - `induction/docs/CAMERA_USAGE.md`：4 路相机采集与 3 路输入说明
  - `induction/templates/infer_params.yaml`、`templates/inference.yaml`、`templates/submission_README.md`
- 分拣：
  - `sorting/README.md`：场景、安装、采集、语言指令体系、20+20 一键评测、固定 seeds
  - `sorting/docs/EVAL_CONTRACT.md`：评测契约与复评流程
  - `sorting/templates/`：推理参数与提交说明模板
- 码托：
  - `palletizing/README.md`：环境、T1–T4 任务、专家采集（无深度 + 3 路 RGB）、native → LeRobot v3.0 转换、评测计分标准（§9）、评测脚本用法（§10）、依赖与同步状态（§11）
  - `palletizing/docs/EVAL_CONTRACT.md`：评测契约与提交包规范（观测/动作协议、节奏、成功合取、固定/随机 seeds、一键入口、复评流程）
  - `palletizing/scripts/README_eval_submission.md`：一键评测入口（eval_submission）调用链与输出说明
  - `palletizing/seeds/`：固定场景（`provenance.json`、`T*_specs.json`、`T*_seed.txt`，每变体 5 固定 seed）
  - `palletizing/templates/`：推理参数（`infer_params.yaml` / `inference.yaml`）、`eval_scheduler.yaml`、提交说明模板 `submission_README.md`
  - `palletizing/demo/palletizing_v3/DEMO.md`：网页面板/专家与模型演示说明
- 通用策略框架与数据转换：
  - `induction/XPolicyLab/`、`sorting/XPolicyLab/`、`palletizing/XPolicyLab/`（内置 `policy/Lerobot_Pi05` 纯 LeRobot π0.5 适配器；码托复用 `policies/pallet_v3_pi05_core.Pi05Core`）
  - `XPolicyLab/scripts/transform_*.py`（LeRobot v3.0 / hdf5 等数据格式转换参考）

---

**声明**：本文档由代码仓实际配置与说明整理，若赛方后续更新评测脚本、固定 seeds 或码托评测入口，以主办方正式发布内容为准；本地验证成绩仅供参赛团队自测与提交材料参考，最终成绩以主办方复评结果为准。
