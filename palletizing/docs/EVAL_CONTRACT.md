# 评测契约与提交包规范（palletizing_v3 / RoboTwin）

目标：保证**提交方在自己机器上跑出的结果，主办方能在自有机器上复评并对齐**。
基线：本仓库 palletizing_v3 评测链（envs / env_cfg / seeds / scripts / XPolicyLab 框架 / templates）。

> 复评以主办方使用本仓库评测脚本复跑的结果为准；提交方 `summary.json` 仅作参考与逐 seed 对齐用途。
> 固定部分（仿真环境、seeds、评测脚本、XPolicyLab 框架）由本仓库 git 提供，提交方不得修改、不要重复提交。
>
> **新契约警告**：本评测为「每变体 5 固定 + 5 随机」共 40 条的新计分契约。
> 分数**绝不**与旧二值 0/102 契约（eval_process_v1 全量 102）并列或对比。
>
> **交接包指纹偏差（本包专属）**：本包 attest 指纹 `978c5336aed70bbbcfa9ef4be1a2d0a96e14cace4c2e5f0052c6dcf8fbc7150a`。
> 与源仓权威指纹 `e91b2a3a305c8c73b6d0e8855e819a10f2988b6429669f9ab08a8668ddf0961c` 的**唯一差异** =
> `assets/embodiments/ur5-wsg/curobo.yml` 的 `urdf_path`/`collision_spheres` 由绝对路径改为相对路径（可移植性修正）。
> curobo **不被评测运行时加载**（仅被 `source_fingerprint` 整目录哈希），故场景 jitter/counts **逐字复现不变**，节奏/判分/相机契约不变。
> 种子再生成须在源仓（e91b2a3a）进行；本包 baked seeds 为权威。

---

## 1. 官方评测入口与观测/动作协议

### 1.1 入口脚本（本仓库 `scripts/`）
| 脚本 | 用途 |
|---|---|
| `eval_submission.sh` / `eval_submission.py` | **一键入口**：编排 T1–T4 × {fixed,random} 共 8 jobs / 40 条；自动探测 GPU/conda 环境、推导相机、校验契约、严格空闲闸 |
| `eval_policy.sh` | 统一入口；`--task_name palletizing_v3` 分支 exec 专用客户端 `eval_policy_pallet.py` |
| `eval_policy_pallet.py` | palletizing_v3 专用仿真客户端（PalletTaskV3 独立类，非 Base_Task）：obs→action 60Hz 循环、STRIDE-6 节奏闸、判分、canonical 批量日志 |
| `eval_policy_server.py` | 按 `XPolicyLab/policy/Lerobot_Pi05/eval.sh` 拉起 policy server |

策略运行框架随本仓库提供：`XPolicyLab/`。内置适配器 `XPolicyLab/policy/Lerobot_Pi05/`
（`model.py` 复用已验证 `policies.pallet_v3_pi05_core.Pi05Core`：stock lerobot 0.7.1 `PI05Policy.from_pretrained`
+ `make_pre_post_processors`，无 transformers 补丁、无 aloha robot_type）。
连接协议：**legacy_tcp**（`client_server.tcp.model_client.ModelClient(host, port)`；lerobot-py312 缺
websockets/msgpack，ws 不可用）。
策略生命周期接口：`prepare_case(meta)` / `reset()` / `update_obs(obs)` / `get_action()` /
`on_trial_end(meta)` / `stats()` / `info()`。server 在转发前已把图像解码为 RGB，适配器**不做通道转换**。

### 1.2 观测（policy 收到的，`data_format_version: v1.0`，单臂 7 维）
```jsonc
{
  "data_format_version": "v1.0",
  "instruction": "<语言指令>",          // 原生 INSTRUCTIONS[variant]；override 仅改 policy prompt
  "env_idx": 0,
  "vision": {
    "cam_head":     {"color": "<H x W x 3 RGB ndarray>", "shape": [H, W], "intrinsic_matrix": ..., "extrinsics_matrix": ...},
    "cam_wrist":    {...},
    "cam_overview": {...}               // 3 路 checkpoint 才有；2 路去掉 overview
  },
  "state": {
    "joint_state":    [6],              // 6 qpos rad（obs 输入键，process_data._get_state_keys）
    "ee_joint_state": [1]               // 1 vacuum
  },
  "additional_info": {"frequency": 10}
}
```
- 图像 RGB，原生相机尺寸 480×640（H×W）；pi05 内部 resize/归一化（img*2-1，输入 float32 [0,1]）。
- 相机由 checkpoint VISUAL `input_features` 自动推导，**过滤 pi05 占位 `empty_camera_*`**
  （LeRobot pi05 用占位特征补齐空槽，preprocessor 内部填充，Pi05Core 从不显式喂入）。
  2 路 = head/wrist；3 路 = head/wrist/overview。显式 `cameras` 列表须匹配 checkpoint。
- `use_depth=false`（nodepth）；`get_obs(include_depth=False)`。

### 1.3 动作（policy 返回 action chunk）
- `action_type = "joint"`：每行 **7 维** `[arm_joint_state(6 绝对 qtarget rad), ee_joint_state(1 二值真空)]`，
  以 `list[dict]`（每 dict 含 `arm_joint_state` / `ee_joint_state` 两个 numpy 数组）返回。
  注意：**obs 输入 state 键**（`joint_state`/`ee_joint_state`）与**动作输出键**（`arm_joint_state`/`ee_joint_state`）
  刻意不同（demo_policy 标准）。
- 一次推理 = `n_exec` 行 chunk（`action_chunk_steps`；0=checkpoint `n_action_steps`，clamp 1..chunk_size(50)）。
  空 chunk / 非有限值 / 非二值真空 → 客户端 raise → episode success=False。
- 真空约定：`binary_vacuum`，1=ON(suction)，0=OFF；`>=0.5` 二值化。
- 动作反归一化：checkpoint **QUANTILES postprocessor 权威**；外部 `norm_stats` 覆盖被拒绝（非 null 入口报错）。
- legalize：joints clip 到 qlimits 内 1-ulp；vacuum 二值化（server/core 侧）。

### 1.4 节奏（10 Hz 行率 ↔ 60 Hz 控制，STRIDE=6）
- `frequency=10` 为**策略行率**（chunk 行率），仿真控制 60 Hz，**双方必须一致**。
- 客户端节奏闸（移植自已验证 `BridgePolicy.__call__`）：tick 每步 +1；
  当 `tick % STRIDE == 0` 且队列空 → 推理一次（n_exec 行），pop 下一行为 held，
  `_start = 上一 _end`（首行用 qpos），`_end = held[:6]`。
- 每 tick：`fraction = (tick % STRIDE + 1) / STRIDE`，`q = _start + (_end - _start) * fraction`；
  真空 step-held 二值。一次推理覆盖 `6 * n_exec` tick（n_exec=10 ⇒ 60，25 ⇒ 150）。
- `stats().infer_interval_ok == STRIDE * n_exec` 校验节奏等价。

### 1.5 场景与判分
| 变体 | 场景 (task_name) | env_cfg_type | 语义 |
|---|---|---|---|
| T1 | palletizing_v3 | single_ur5_suction | 从传送带格口逐箱取同规格纸箱，稳定码放到目标托盘 |
| T2 | palletizing_v3 | single_ur5_suction | S→缓冲A、M→缓冲B、L→托盘；来料结束先回收M再S，禁止大压小 |
| T3 | palletizing_v3 | single_ur5_suction | 从上往下逐箱拆除规则垛，交传送带送出 |
| T4 | palletizing_v3 | single_ur5_suction | 从上往下逐箱拆除混合规格垛，保护剩余垛体并由传送带送出 |

- `env_cfg_type` 是 XPolicyLab robot profile 名 `single_ur5_suction`（robot `ur5_suction`，
  arm_dim[6]+ee_dim[1]=7；见两份 `_robot_info.json` 与 `env_cfg/single_ur5_suction.yml`）。
- **判分（成功合取，verbatim `eval_pallet_v3.py`）**：
  ```python
  task.done and task.success
  and report.get('success') is True
  and report.get('done') is True
  and report.get('audit', {}).get('passed') is True
  and not report.get('failure')
  ```
  即 `check_success()` + 全审计合取；任一不满足即 success=False。
- **固定 episode 复现闸 `repro_check`**（configure 前）：
  L1_source_fingerprint（`provenance['source']['sha256'] == spec.expected_source_sha256`）、
  L2_jitter、L3_counts/count/stress/suction_scale；任一 False → raise（固定布局必须逐位复现）。
- **步数上限**：`env_cfg/palletizing_v3/tasks.yml` `limits.max_ticks=48000`，
  `max_ticks_by_variant.T2=60000`；env 在 `setup_demo` 解析进 `task.config['limits']['max_ticks']`，
  客户端 `limit = max_ticks + 2` ⇒ **48002（T1/T3/T4）/ 60002（T2）**。
- 场景布局由 seed + `np.random` 调用顺序唯一决定 → 双方必须使用**同一份 `envs/palletizing_v3/` 代码**。
- `num_workers` 强制 1（适配器有状态单环境，并发会破坏 episode configure/reset state）。

### 1.6 评测种子与一键评测入口（每变体 5 固定 + 5 现场随机，共 40 条）
- **固定 20 条（每变体 5 条，每次评测永远一致）**：从每变体 `seeds/<变体>_seed.txt` 的
  clean-eligible 训练 seed 升序并集**等距抽 5**（`fixed_indices = [round(i*(n-1)/4) for i in range(5)]`，
  见 `seeds/provenance.json`）：
  | 变体 | union_count | fixed_indices | 固定评测 seeds |
  |---|---:|---|---|
  | T1 | 51 | [0, 12, 25, 38, 50] | [9, 393, 782, 6459, 9988] |
  | T2 | 52 | [0, 13, 26, 38, 51] | [14, 7042, 8666, 9252, 9954] |
  | T3 | 59 | [0, 14, 29, 44, 58] | [17, 4837, 29228, 59992, 99078] |
  | T4 | 46 | [0, 11, 22, 34, 45] | [8, 366, 965, 8981, 9988] |
  布局 spec 见 `seeds/<变体>_specs.json`（含 expected_source_sha256 / jitter / counts）。
- **随机 20 条（每变体 5 条，每次评测现场新生成）**：入口现场生成候选 seed（默认 100 候选/变体），
  **排除并集** = 训练 seed 并集 + 已发布 `data/palletizing_v3*/T*/seed.txt` + `mission/recollect_seeds/T*.txt`
  （`collect_exclusion_union`），变体间不重复、不与固定重复。沿用 `--expert_check true`：
  先由脚本化专家 `play_once()` + 成功合取预检布局可解性，不可解/不稳定 seed 自动跳过并由后续候选补足，
  直到每变体完成 5 条有效 episode。`summary` 只记录实际评测到的 seed 与成功率，不保存随机候选池文件。
  `--random-seed` 可复现本次随机批次，默认每次现场自动生成。
- **推理框架**：纯 LeRobot（PyTorch）加载 LeRobot PI05 微调 checkpoint（`lerobot/pi05_base`，pi0.5 架构）；
  不依赖 openpi/JAX/XLA，兼容 NVIDIA CUDA 与 AMD ROCm（torch.cuda-on-HIP 自动检测，bf16/fp32）。
  入口自动探测仿真 conda 环境（RoboTwin_py310，sapien 3.0.0b1）与带 torch+lerobot>=0.7.1 的策略 Python
  环境（lerobot-py312，stock transformers 5.x）；必要时 `LEROBOT_PI05_PYTHON` 或 `--policy-env` 指定。
- **一键入口**：
  ```bash
  bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir>
  # 或显式指定推理参数 / 覆盖少量参数
  bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir> \
      --infer-params templates/infer_params.yaml \
      --dtype bf16 --action-chunk-steps 25 --gpus 0
  ```
  模型路径需为 LeRobot 微调 checkpoint 目录（`config.json`(type==pi05) + `model.safetensors` +
  `policy_preprocessor.json/.safetensors` + `policy_postprocessor.json/.safetensors`）；也可指向含
  `pretrained_model/` 或 `checkpoints/<step>/` 的父目录自动钻取（`resolve_lerobot_model_dir`）。
  输出目录默认 `eval_result/eval_submission/<时间戳>/`，含 `summary.json` / `summary.txt`（带契约块）、
  `scenes/<变体>/{fixed,random}/eval.log`、`eval.args`；退出码非 0 表示有场景失败或未跑满。
- **底层单变体/调试入口**（经 `eval_policy.sh` palletizing_v3 分支）：
  ```bash
  bash scripts/eval_policy.sh \
    --bench_name RoboTwin --task_name palletizing_v3 --env_cfg_type single_ur5_suction \
    --policy_name Lerobot_Pi05 --host 127.0.0.1 --port <port> --protocol legacy_tcp \
    --eval_batch true --root_dir <R> --device_id 0 --seed 0 \
    --variant T1 --seed_list 9,393,782,6459,9988 --test_num 5 --expert_check false \
    --spec_file seeds/T1_specs.json --frequency 10 --num_workers 1
  ```

---

## 2. 提交包目录树（提交方固定按此提交）

```
团队名称_palletizing_v3_提交材料/
├── README.md                       # 变体↔场景映射、模型及配置路径、运行命令（必填字段见 §3-S1）
├── pallet_submission/              # 供包（T1–T4 共用一份权重）
│   ├── models/
│   │   └── pretrained_model/       # LeRobot PI05 微调 checkpoint 目录
│   │       ├── config.json         # type == pi05
│   │       ├── model.safetensors
│   │       ├── policy_preprocessor.json / .safetensors
│   │       └── policy_postprocessor.json / .safetensors
│   ├── code/
│   │   ├── train.py / infer.py / evaluate.py
│   │   ├── scripts/{train.sh, infer.sh, evaluate.sh}
│   │   ├── requirements.txt        # 依赖及精确版本
│   │   └── INSTALL.md
│   ├── configs/
│   │   ├── inference.yaml          # 按 templates/inference.yaml 填全
│   │   └── infer_params.yaml       # 按 templates/infer_params.yaml 填全（norm_stats 必须 null）
│   └── docs/
│       ├── reproduction_report.md / data_report.md
│       ├── logs/validation.log     # 逐 seed 记录
│       ├── results.json            # 各变体自评分数
│       └── videos/demo.mp4
```

### 2.1 由本仓库 git 提供（提交方无需另交、不得修改）
| 内容 | 位置 |
|---|---|
| 仿真环境与场景（**神圣文件**） | `envs/palletizing_v3/*`、`env_cfg/palletizing_v3/tasks.yml`、`env_cfg/single_ur5_suction.yml`、`description/`、`assets/` |
| 固定 seeds 与 provenance | `seeds/T*_seed.txt`、`seeds/T*_specs.json`、`seeds/provenance.json` |
| 评测脚本 | `scripts/eval_submission.{sh,py}`、`eval_policy.sh`、`eval_policy_pallet.py`、`eval_policy_server.py`、`make_pallet_v3_eval_seeds.py` |
| 策略运行框架 + 内置适配器 | `XPolicyLab/`（含 `policy/Lerobot_Pi05/`、`client_server/tcp/`、`utils/`） |
| 已验证推理核心 | `policies/pallet_v3_pi05_core.py`（Pi05Core） |
| 模板与契约 | `templates/{infer_params,inference,eval_scheduler}.yaml`、`templates/submission_README.md`、`docs/EVAL_CONTRACT.md` |

对接方式（一键入口使用内置 `Lerobot_Pi05` 适配器；提交方只需提供 LeRobot 微调 checkpoint）：
- **一键评测（默认）**：`bash scripts/eval_submission.sh --model-path <ckpt_dir> [--infer-params <yaml/json>]`；
  入口自动拉起 `XPolicyLab/policy/Lerobot_Pi05/` 服务端与仿真客户端，执行固定 20 + 随机 20，输出 summary。
- 如需自定义远端策略服务（非默认），仍可实现 §1 协议与生命周期，写明 host/port/transport=legacy_tcp，
  用底层 `eval_policy.sh` 连接。

---

## 3. 提交方必须提供（清单 + 验收标准）

| # | 项目 | 要点 | 验收标准 |
|---|---|---|---|
| S1 | **README.md** | 变体↔场景映射、`model_path`、推理参数文件路径、`action_type=joint`、`frequency=10`、一键评测命令、复现步骤、已知限制；**必须写明"最终成绩以主办方复评结果为准" + 新契约警告** | 主办方按 README 可完成复评，无需口头补充 |
| S2 | **权重** | `models/pretrained_model/` LeRobot checkpoint（config.json type==pi05 + model.safetensors + pre/post processor）；写明 `model.safetensors` sha256 | sha256 一致、可正常加载 |
| S3 | **推理对接** | 模型加载与推理使用纯 LeRobot PI05（兼容 CUDA/ROCm），满足 `eval_submission.sh --model-path ...` 直接跑通 | 主办方用本仓库入口能直接拉起并返回合法 7 维 action chunk |
| S4 | **configs/** | `infer_params.yaml` / `inference.yaml` 按模板填全（action_type/frequency/图像预处理/state 键/chunk/device/dtype/seed/deterministic，无空缺）；`norm_stats` 必须 null | 与适配器实际行为一致 |
| S5 | **docs/** | `validation.log` 逐 seed；`results.json` 各变体成功数/总数/成功率/action_type/frequency/环境摘要；`data_report.md` 训练数据来源 + commit + seeds + 是否补采；`demo.mp4` 可播放 | 结果可与主办方复评逐 seed 对齐 |
| S6 | **环境锁定** | `requirements.txt` 精确版本；`INSTALL.md` Python/CUDA/驱动/PyTorch/SAPIEN/lerobot/transformers 版本、安装运行命令、仿真仓 commit | 干净环境按 INSTALL.md 可复现安装 |
| S7 | **四变体完整** | T1–T4 共用一份权重须在 README/results.json 注明；各变体固定 seed 与 spec 对齐 | 四变体均可按 README 复评 |

---

## 4. 主办方（本仓库）需补齐

| # | 项目 | 状态 |
|---|---|---|
| O1 | XPolicyLab 框架 + 内置 `Lerobot_Pi05` 适配器（复用 Pi05Core） | ✅ 已提供 |
| O2 | 专用客户端 `eval_policy_pallet.py` + `eval_policy.sh` palletizing_v3 分支 | ✅ 已补入 |
| O3 | 一键入口 `eval_submission.{sh,py}`（8 jobs / 40 条 / 契约块 / 严格空闲闸） | ✅ 已补入 |
| O4 | seeds 抽取 `make_pallet_v3_eval_seeds.py` + `seeds/`（provenance/specs/seed.txt） | ✅ 已提供 |
| O5 | 冻结评测协议文档（本文件） | ✅ 已有（后续冻结版本号） |
| O6 | 模板 `templates/{infer_params,inference,eval_scheduler}.yaml` + `submission_README.md` | ✅ 已有 |
| O7 | 提交校验脚本 `verify_submission.py`（目录树/README 必填/sha256/四变体完整性） | 待补 |
| O8 | 基线 policy 带宽验收（demo_policy + 轻量规则策略同 seeds 各跑 N 条，逐 seed 一致率/成功率差） | 待补 |
| O9 | （可选）固定环境 Docker/conda-lock，减小跨机渲染/依赖差异 | 待定 |

---

## 5. 复评流程（建议）

1. 收包 → 检查 §2 目录树与 §3 各项。
2. 按提交方 README 的 `model_path` 与 `infer_params.yaml`，用一键入口
   `bash scripts/eval_submission.sh --model-path <ckpt_dir> --infer-params <yaml>` 执行官方评测
   （固定 20 + 现场随机 20，共 40 条）。
3. 收集 `summary.json` / `summary.txt`（含契约块）与逐 seed 日志（`scenes/<变体>/{fixed,random}/eval.log`）。
4. 与提交方 `docs/results.json` / `validation.log` 逐 seed 对齐（固定 20 可逐 seed 核对；
   随机 20 因每次现场生成，按同分布成功率对比），列出差异 episode。
5. 差异超出预期 → 对照 `infer_params.yaml`、环境（GPU 驱动/CUDA/ROCm/PyTorch/SAPIEN/渲染）、预处理设置；
   再用基线带宽判定是环境噪声还是提交物问题。
6. 出具复评报告：汇总成功率 + 逐 seed 差异 + 基线带宽对照。

### 5.1 跨机 / ROCm 对齐
- 设备自动检测经 `torch.cuda.is_available()`（覆盖 CUDA 与 ROCm/HIP 构建）；`device=auto`。
- **AMD Radeon Pro 7900 48G（gfx1100）**：需手动设 `HSA_OVERRIDE_GFX_VERSION=11.0.0`
  （入口/适配器仅透传，不默认）；server+client 双掩码 `CUDA_VISIBLE_DEVICES` + `HIP_VISIBLE_DEVICES`。
- dtype：`auto`=checkpoint dtype；`bf16`/`fp32` 强制（from_pretrained 前设 config.dtype）。
- 确定性：`torch_seed = TORCH_SEED_BASE(20261207) + episode seed`；专用 CPU generator，n_samples=1；
  `tf32=false`、`cudnn_benchmark=false`、`num_threads=1`、`batch_size=1`、`compile=false`。
- **本机仅 CUDA 验证；ROCm 端到端待 AMD 机器验证（code-correct, CUDA-verified only）。**
- GPU 型号/驱动/CUDA/PyTorch/SAPIEN 版本差异、渲染差异按基线带宽仲裁；逐 episode 不要求逐位一致。

---

## 6. 验收 checklist（提交方打包前 & 主办方收包时）

- [ ] 目录树符合 §2（四变体共用一份 LeRobot PI05 checkpoint）
- [ ] README.md 含 S1 全部字段，写明"最终成绩以主办方复评结果为准" + 新契约警告
- [ ] 一键入口明确可跑：`scripts/eval_submission.sh --model-path <ckpt_dir> --infer-params <yaml>`
- [ ] `configs/infer_params.yaml` / `inference.yaml` 按模板填全，`norm_stats=null`
- [ ] `docs/validation.log`/`results.json`/`data_report.md` 齐全（固定 20 逐 seed 对齐，随机 20 记录实际 seed）
- [ ] `requirements.txt`/`INSTALL.md` 环境锁定齐全
- [ ] 主办方复跑：与提交方成功率差落在基线带宽内

---

## 7. 神圣文件条款（不可违反）

- **字节不变**：`envs/palletizing_v3/*` + `env_cfg/palletizing_v3/tasks.yml`（及 robot/相机配置）。
  source_fingerprint = `978c5336aed70bbbcfa9ef4be1a2d0a96e14cace4c2e5f0052c6dcf8fbc7150a`。
- **1mm 封接容差 / 碰撞判据 / 成功审计不改**；所有适配只在 client（`eval_policy_pallet.py`）/
  adapter（`Lerobot_Pi05/model.py` + `Pi05Core`）层。
- 训练数据 = `lerobot_data/palletizing_v1216_nodepth_overview`（3 路 head/wrist/overview，nodepth，7 维，fps10）。
- 固定 episode 必须通过 `repro_check`（L1 指纹 / L2 jitter / L3 counts）逐位复现，否则 raise。
- **新契约分数绝不与旧二值 0/102 契约并列。**