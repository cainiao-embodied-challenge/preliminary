# <团队名称> 初赛提交说明（模板）

> **最终成绩以主办方使用其自有环境与 `induction/` 评测脚本复评的结果为准。**
> 本地 `results.json` / `validation.log` 仅作参考与逐 seed 对齐用途。
> 固定部分（envs / env_cfg / seeds / 评测脚本 / XPolicyLab 框架）由主办方仓库 git 提供，不随提交包提供。

## 1. 任务与场景映射

| 任务编号 | 场景 (task_name) | task_config | 数据采集 seeds（参考） | 提交目录 |
|---|---|---|---|---|
| <S1> | place_parcels_nolabel3 | place_parcels_nolabel3_cam | `induction/seeds/place_parcels_nolabel3_seed.txt` | `parcel_induction/` |
| <S2> | place_parcel_single | place_parcel_single_cam | `induction/seeds/place_parcel_single_seed.txt` | `<dir>/` |
| <S3> | place_parcels_nolabel | place_parcels_nolabel_cam | `induction/seeds/place_parcels_nolabel_seed.txt` | `<dir>/` |
| <S4> | place_parcels_same | place_parcels_same_cam | `induction/seeds/place_parcels_same_seed.txt` | `<dir>/` |

（按实际评测场景清单填写；共用一份权重时在下方写明。）

## 2. 模型与配置路径
- 模型目录（LeRobot PI05 checkpoint）：`parcel_induction/models/pretrained_model/`
  （含 `config.json`、`model.safetensors`、`policy_preprocessor.json/.safetensors`、
  `policy_postprocessor.json/.safetensors`）
- `model.safetensors` sha256：`<...>`（共用/各场景独立：`<...>`）
- 模型配置：`parcel_induction/configs/model.json`（与 checkpoint `config.json` 对齐）
- 一键评测推理参数：`parcel_induction/configs/infer_params.yaml`（按 `templates/infer_params.yaml` 填全）
- 推理配置：`parcel_induction/configs/inference.yaml`（按模板填全，含确定性开关）
- 归一化参数：`parcel_induction/configs/norm_stats.json`（推理用法：`<...>`）

## 3. 评测对接（一键入口）
- 模型路径：`<parcel_induction/models/pretrained_model 或绝对路径>`
- 推理框架：纯 LeRobot PI05（`lerobot/pi05_base` 架构，兼容 NVIDIA CUDA 与 AMD ROCm）
- `action_type=joint`，`frequency=30`
- 策略提示词：默认按采集同分布的 `seen` 指令现场生成（`instruction_type` 可选 `seen|unseen`）；如用 `prompts` / `--prompt` 固定覆盖请写明内容

## 4. 运行命令
```bash
# 启动推理（本地独立推理）
bash parcel_induction/code/scripts/infer.sh
# 一键评测：固定 20 + 现场随机 20（共 40 条）
bash scripts/eval_submission.sh \
  --model-path parcel_induction/models/pretrained_model \
  --infer-params parcel_induction/configs/infer_params.yaml
```

## 5. 数据来源
- 仿真仓版本/commit：`<填 induction 仓库 commit>`
- 是否补采数据：`<是/否；若是，写明 seeds 与采集方式>`
- 与官方采集流程的差异：`<无 / ...>`

## 6. 自评结果
| 任务编号 | 固定 5 条成功数 | 随机 5 条成功数 | 合计成功/总数 | 成功率 | action_type | frequency | 备注 |
|---|---:|---:|---:|---:|---|---|---|
| <S1> | | | | | | | |
| <S2> | | | | | | | |
| <S3> | | | | | | | |
| <S4> | | | | | | | |

- 逐 seed 日志：`parcel_induction/docs/logs/validation.log`（固定 20 可逐 seed 对齐；随机 20 记录实际 seed）
- 汇总：`parcel_induction/docs/results.json`
- 演示视频：`parcel_induction/docs/videos/demo.mp4`

## 7. 声明
- 本提交包可按上述命令复现，结果见第 6 节。
- **最终成绩以主办方复评结果为准**；跨机差异按 `induction/docs/EVAL_CONTRACT.md` §4 对齐。
