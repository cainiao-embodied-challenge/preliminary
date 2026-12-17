# <团队名称> palletizing_v3 提交说明（模板）

> **最终成绩以主办方使用其自有环境与本仓库评测脚本复评的结果为准。**
> 本地 `summary.json` / `eval.log` 仅作参考与逐 seed 对齐用途。
> 固定部分（envs / env_cfg / seeds / 评测脚本 / XPolicyLab 框架）由主办方仓库 git 提供，不随提交包提供。
>
> **新契约警告**：本评测为「每变体 5 固定 + 5 随机」共 40 条的新计分契约。
> 分数**绝不**与旧二值 0/102 契约（eval_process_v1 全量 102）并列或对比。
>
> **交接包指纹偏差（本包专属）**：本包 attest 指纹 `978c5336aed70bbbcfa9ef4be1a2d0a96e14cace4c2e5f0052c6dcf8fbc7150a`。
> 与源仓权威指纹 `e91b2a3a305c8c73b6d0e8855e819a10f2988b6429669f9ab08a8668ddf0961c` 的**唯一差异** =
> `assets/embodiments/ur5-wsg/curobo.yml` 的 `urdf_path`/`collision_spheres` 由绝对路径改为相对路径（可移植性修正）。
> curobo **不被评测运行时加载**（仅被 `source_fingerprint` 整目录哈希），故场景 jitter/counts **逐字复现不变**，节奏/判分/相机契约不变。
> 种子再生成须在源仓（e91b2a3a）进行；本包 baked seeds 为权威。

## 1. 任务与场景映射

palletizing_v3 为单臂 UR5 吸盘（`single_ur5_suction`，7 维 joint），四个变体共用一份权重。

| 变体 | 场景 (task_name) | env_cfg_type | 数据采集 seeds（参考） | 固定评测 seeds（等距抽 5） |
|---|---|---|---|---|
| T1 | palletizing_v3 | single_ur5_suction | `seeds/T1_seed.txt` | [9, 393, 782, 6459, 9988] |
| T2 | palletizing_v3 | single_ur5_suction | `seeds/T2_seed.txt` | [14, 7042, 8666, 9252, 9954] |
| T3 | palletizing_v3 | single_ur5_suction | `seeds/T3_seed.txt` | [17, 4837, 29228, 59992, 99078] |
| T4 | palletizing_v3 | single_ur5_suction | `seeds/T4_seed.txt` | [8, 366, 965, 8981, 9988] |

- 变体语义：T1 同规格码垛、T2 分规格缓冲+回收、T3 规则垛拆垛、T4 混合规格拆垛。
- 固定 seed 由 `seeds/provenance.json` 的 `fixed_indices`（升序 clean-eligible 训练 seed 并集等距抽 5）唯一决定；
  布局 spec 见 `seeds/<变体>_specs.json`。随机 5 条每次现场新生成（见 `docs/EVAL_CONTRACT.md` §1.5）。

## 2. 模型与配置路径
- 模型目录（LeRobot PI05 checkpoint）：`models/pretrained_model/`
  （含 `config.json`(type==pi05)、`model.safetensors`、`policy_preprocessor.json/.safetensors`、
  `policy_postprocessor.json/.safetensors`）
- `model.safetensors` sha256：`<...>`（四变体共用一份权重）
- 一键评测推理参数：`configs/infer_params.yaml`（按 `templates/infer_params.yaml` 填全）
- 推理配置：`configs/inference.yaml`（按 `templates/inference.yaml` 填全，含确定性开关）
- 归一化参数：**无外部 norm_stats**。动作反归一化以 checkpoint QUANTILES postprocessor 为权威；
  `infer_params.yaml` 的 `norm_stats` 必须为 null（非 null 入口报错）。

## 3. 评测对接（一键入口）
- 模型路径：`<models/pretrained_model 或绝对路径>`
- 推理框架：纯 LeRobot PI05（`lerobot/pi05_base` 架构，lerobot>=0.7.1 + stock transformers 5.x，
  无补丁；兼容 NVIDIA CUDA 与 AMD ROCm）
- `action_type=joint`（7 维单臂：arm_joint 6 绝对 qtarget rad + ee_joint 1 二值真空），`frequency=10`
- 传输：`legacy_tcp`（lerobot-py312 缺 websockets/msgpack）
- 节奏：策略行率 10 Hz ↔ 控制 60 Hz，STRIDE=6 线性插值；一次推理 = `action_chunk_steps` 行 chunk
- 策略提示词：四变体原生 `INSTRUCTIONS[variant]`（或写明 `prompts` 覆盖内容；override 仅改 policy prompt）

## 4. 运行命令
```bash
# 一键评测：T1–T4 × {固定 5 + 现场随机 5}，共 40 条
bash scripts/eval_submission.sh \
  --model-path models/pretrained_model \
  --infer-params templates/infer_params.yaml \
  --dtype bf16 --action-chunk-steps 25 --gpus 0

# 仅冒烟（不跑 GPU，校验编排/seed/相机/契约）
bash scripts/eval_submission.sh --model-path models/pretrained_model --dry-run
```
- `--action-chunk-steps` 默认 10（已验证节奏）；25 ⇒ 每 150 tick 一次推理（6×25）。
- 输出目录默认 `eval_result/eval_submission/<时间戳>/`，含 `summary.json` / `summary.txt`、
  `scenes/<变体>/{fixed,random}/eval.log`、`eval.args`；退出码非 0 表示有场景失败或未跑满。
- GPU 须严格空闲（util==0 且 mem<=256MiB）方可启动；`--allow-busy-gpus` 仅调试用。

## 5. 数据来源
- 仿真仓版本/commit：`<填 RoboTwin 仓库 commit>`
- 训练数据：`lerobot_data/palletizing_v1216_nodepth_overview`（3 路 head/wrist/overview，nodepth，7 维，fps10）
- source_fingerprint：`978c5336aed70bbbcfa9ef4be1a2d0a96e14cace4c2e5f0052c6dcf8fbc7150a`
- 是否补采数据：`<是/否；若是，写明 seeds 与采集方式>`
- 与官方采集流程的差异：`<无 / ...>`

## 6. 自评结果
| 变体 | 固定 5 条成功数 | 随机 5 条成功数 | 合计成功/总数 | 成功率 | action_type | frequency | 备注 |
|---|---:|---:|---:|---:|---|---|---|
| T1 | | | | | joint | 10 | |
| T2 | | | | | joint | 10 | |
| T3 | | | | | joint | 10 | |
| T4 | | | | | joint | 10 | |

- 逐 seed 日志：`scenes/<变体>/{fixed,random}/eval.log`（固定 5 可逐 seed 对齐；随机 5 记录实际 seed）
- 汇总：`summary.json` / `summary.txt`（含契约块：source_fingerprint / training_data / cameras /
  checkpoint_sha256 / dtype / rhythm / scoring）
- 演示视频：`docs/videos/demo.mp4`（可选，`--eval-video-log true`）

## 7. 声明
- 本提交包可按上述命令复现，结果见第 6 节。
- 神圣 env 文件（`envs/palletizing_v3/*` + `env_cfg/palletizing_v3/tasks.yml`）字节不变；
  1mm 封接 / 碰撞判据 / 成功审计不改；所有适配在 client/adapter 层。
- **最终成绩以主办方复评结果为准**；跨机差异按 `docs/EVAL_CONTRACT.md` §5 对齐。
- **新契约分数绝不与旧二值 0/102 契约并列。**