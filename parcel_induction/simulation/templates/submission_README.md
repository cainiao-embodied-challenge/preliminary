# <团队名称> 初赛提交说明（模板）

> **最终成绩以主办方使用其自有环境与 `induction/` 评测脚本复评的结果为准。**
> 本地 `results.json` / `validation.log` 仅作参考与逐 seed 对齐用途。
> 固定部分（envs / env_cfg / seeds / 评测脚本 / XPolicyLab 框架）由主办方仓库 git 提供，不随提交包提供。

## 1. 任务与场景映射

| 任务编号 | 场景 (task_name) | task_config | 数据采集 seeds（参考） | 提交目录 |
|---|---|---|---|---|
| <S1> | place_parcels_conveyor | parcels_nat50_cam | `induction/seeds/place_parcels_conveyor_seed.txt` | `parcel_induction/` |
| <S2> | place_parcel_single | place_parcel_single_cam | `induction/seeds/place_parcel_single_seed.txt` | `<dir>/` |
| <S3> | place_parcels_nolabel | place_parcels_nolabel_cam | `induction/seeds/place_parcels_nolabel_seed.txt` | `<dir>/` |
| <S4> | place_parcels_same | place_parcels_same_cam | `induction/seeds/place_parcels_same_seed.txt` | `<dir>/` |

（按实际评测场景清单填写；共用一份权重时在下方写明。）

## 2. 模型与配置路径
- 权重：`parcel_induction/models/model.safetensors`，sha256：`<...>`（共用/各场景独立：`<...>`）
- 模型配置：`parcel_induction/configs/model.json`
- 推理配置：`parcel_induction/configs/inference.yaml`（按模板填全，含确定性开关）
- 归一化参数：`parcel_induction/configs/norm_stats.json`（推理用法：`<...>`）

## 3. 评测对接（二选一）
- **policy 插件**：`policy_name=<...>`，已按 `XPolicyLab/policy/demo_policy/` 格式封装；
  `policy_conda_env=<...>`；文件位置：`<...>`。
- **远端策略服务**：`host=<...>`、`port=<...>`、`transport=<tcp|ws>`；启动命令：`<...>`。
- `action_type=<joint|ee>`，`frequency=<...>`。

## 4. 运行命令
```bash
# 启动推理（本地）
bash parcel_induction/code/scripts/infer.sh
# 主方复评（示例，由主办方在 induction/ 下执行）
bash scripts/eval_policy.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>
```

## 5. 数据来源
- 仿真仓版本/commit：`<填 induction 仓库 commit>`
- 是否补采数据：`<是/否；若是，写明 seeds 与采集方式>`
- 与官方采集流程的差异：`<无 / ...>`

## 6. 自评结果
| 任务编号 | 成功数/总数 | 成功率 | action_type | frequency | 备注 |
|---|---:|---:|---|---|---|
| <S1> | | | | | |
| <S2> | | | | | |
| <S3> | | | | | |
| <S4> | | | | | |

- 逐 seed 日志：`parcel_induction/docs/logs/validation.log`
- 汇总：`parcel_induction/docs/results.json`
- 演示视频：`parcel_induction/docs/videos/demo.mp4`

## 7. 声明
- 本提交包可按上述命令复现，结果见第 6 节。
- **最终成绩以主办方复评结果为准**；跨机差异按 `induction/docs/EVAL_CONTRACT.md` §5 对齐。
