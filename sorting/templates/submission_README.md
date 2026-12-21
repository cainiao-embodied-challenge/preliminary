# <团队名称> 初赛提交说明（模板）

> **最终成绩以主办方使用其自有环境与 `sorting/` 评测脚本复评的结果为准。**
> 本地 `results.json` / `validation.log` 仅作参考与逐 seed 对齐用途。
> 固定部分（envs / env_cfg / seeds / 评测脚本 / XPolicyLab 框架）由主办方仓库 git 提供，不随提交包提供。

## 1. 任务与场景映射

| 任务编号 | 场景 (task_name) | task_config | 数据采集 seeds（参考） | 提交目录 |
|---|---|---|---|---|
| <S1> | shelf_seed_by_color | shelf_seed_by_color_cam | `sorting/seeds/shelf_seed_by_color_seed.txt` | `<dir>/` |
| <S2> | sort_goods_from_shelf_into_crate | sort_goods_from_shelf_into_crate_cam | `sorting/seeds/sort_goods_from_shelf_into_crate_seed.txt` | `<dir>/` |
| <S3> | shelf_pick_by_instruction | shelf_pick_by_instruction_cam | `sorting/seeds/shelf_pick_by_instruction_seed.txt` | `<dir>/` |
| <S4> | crate_transfer_by_instruction | crate_transfer_by_instruction_cam | `sorting/seeds/crate_transfer_by_instruction_seed.txt` | `<dir>/` |

（按实际评测场景清单填写；共用一份权重时在下方写明。）

## 2. 模型与配置路径
- 模型目录（LeRobot PI05 checkpoint）：`<dir>/models/pretrained_model/`
  （含 `config.json`、`model.safetensors`、`policy_preprocessor.json/.safetensors`、
  `policy_postprocessor.json/.safetensors`）
- `model.safetensors` sha256：`<...>`（共用/各场景独立：`<...>`）
- 模型配置：`<dir>/configs/model.json`（与 checkpoint `config.json` 对齐）
- 一键评测推理参数：`<dir>/configs/infer_params.yaml`（按 `templates/infer_params.yaml` 填全）
- 推理配置：`<dir>/configs/inference.yaml`（按模板填全，含确定性开关）
- 归一化参数：`<dir>/configs/norm_stats.json`（推理用法：`<...>`）

## 3. 评测对接（一键入口）
- 模型路径：`<<dir>/models/pretrained_model 或绝对路径>`
- 推理框架：纯 LeRobot PI05（`lerobot/pi05_base` 架构，兼容 NVIDIA CUDA 与 AMD ROCm）
- `action_type=joint`，`frequency=30`
- 策略提示词：四场景固定指令（见 `templates/infer_params.yaml` 的 `prompts`，可覆盖）

## 4. 运行命令
```bash
# 启动推理（本地独立推理）
bash <dir>/code/scripts/infer.sh
# 一键评测：固定 20 + 现场随机 20（共 40 条）
bash scripts/eval_submission.sh \
  --model-path <dir>/models/pretrained_model \
  --infer-params <dir>/configs/infer_params.yaml
```

## 5. 数据来源
- 仿真仓版本/commit：`<填 sorting 仓库 commit>`
- 是否补采数据：`<是/否；若是，写明 seeds 与采集方式>`
- 与官方采集流程的差异：`<无 / ...>`

## 6. 自评结果
| 任务编号 | 固定 5 条成功数 | 随机 5 条成功数 | 合计成功/总数 | 成功率 | action_type | frequency | 备注 |
|---|---:|---:|---:|---:|---|---|---|
| <S1> | | | | | | | |
| <S2> | | | | | | | |
| <S3> | | | | | | | |
| <S4> | | | | | | | |

- 逐 seed 日志：`<dir>/docs/logs/validation.log`（固定 20 可逐 seed 对齐；随机 20 记录实际 seed）
- 汇总：`<dir>/docs/results.json`
- 演示视频：`<dir>/docs/videos/demo.mp4`

## 7. 声明
- 本提交包可按上述命令复现，结果见第 6 节。
- **最终成绩以主办方复评结果为准**；跨机差异按 `sorting/docs/EVAL_CONTRACT.md` §4 对齐。