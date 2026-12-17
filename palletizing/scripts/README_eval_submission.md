# palletizing_v3 一键评测入口（eval_submission）

> **新契约**：每变体 5 固定 + 5 现场随机，T1–T4 共 40 条。
> **分数绝不与旧二值 0/102 契约（eval_process_v1 全量 102）并列或对比。**
> 完整协议见 `docs/EVAL_CONTRACT.md`；提交说明模板见 `templates/submission_README.md`。

## 1. Canonical 入口

```bash
bash scripts/eval_submission.sh \
  --model-path <LeRobot_PI05_ckpt_dir> \
  --infer-params templates/infer_params.yaml \
  --dtype bf16 --action-chunk-steps 25 --gpus 0
```

- 只需提供模型路径；推理参数可选（`--infer-params` YAML/JSON，字段见 `templates/infer_params.yaml`）。
- 命令行优先于参数文件：`--model-path / --dtype / --action-chunk-steps / --random-seed / --gpus /
  --tasks / --fixed-episodes / --random-episodes / --cameras / --allow-busy-gpus` 等。
- `--dry-run`：不跑 GPU、不探测环境，仅校验编排（8 jobs / 固定 seed / 相机推导 / 排除并集 / 契约块）。
- GPU **严格空闲闸**：util==0 且 mem<=256MiB 方可启动（`require_idle_gpus`）；占用则 abort exit 1。
  `--allow-busy-gpus` 仅调试用。ROCm gfx1100 需手动 `HSA_OVERRIDE_GFX_VERSION=11.0.0`。

## 2. 调用链

```
eval_submission.sh
  └─ eval_submission.py            # 编排 T1–T4 × {fixed,random} 8 jobs；GPU/conda 探测；契约块；空闲闸
       └─ eval_policy.sh           # --task_name palletizing_v3 分支
            ├─ XPolicyLab/policy/Lerobot_Pi05/eval.sh   # 拉起 policy server（lerobot-py312）
            │     └─ model.py → policies.pallet_v3_pi05_core.Pi05Core（stock lerobot 0.7.1 PI05）
            └─ scripts/eval_policy_pallet.py            # 仿真客户端（RoboTwin_py310，PalletTaskV3）
                  # 60Hz 循环 + STRIDE-6 节奏闸 + 成功合取判分 + canonical 批量日志
```

- 传输 **legacy_tcp**（`client_server.tcp.model_client.ModelClient`；lerobot-py312 缺 websockets/msgpack）。
- `num_workers` 强制 1（适配器有状态单环境）。
- 固定 episode 过 `repro_check`（L1 指纹 / L2 jitter / L3 counts）；随机 episode 过专家 `play_once()` 预检，
  不可解/不稳定自动跳过补足。

## 3. 输出

默认 `eval_result/eval_submission/<时间戳>/`：
- `summary.json` / `summary.txt`：含**契约块**（banner NEW CONTRACT、task、env_cfg_type、action_dim 7、
  source_fingerprint、training_data、cameras、checkpoint_sha256、dtype、rhythm、scoring）。
- `scenes/<变体>/{fixed,random}/eval.log`：逐 seed canonical 日志
  （`... | episode=N | worker=W | seed=S | success=True/False | batch success: ...`）。
- `eval.args`：本次运行参数快照。
- 退出码非 0 表示有场景失败或未跑满 40 条。

## 4. 旧 102 链归档（仅归档，不删除）

旧二值 0/102 契约（eval_process_v1）的 manifest/merge 链已**移动归档**到：

```
eval_script_backup_20261216/
├── scripts/
│   ├── make_pallet_v3_eval_manifest.py   # 102 manifest 生成（已归档）
│   ├── merge_pallet_v3_eval.py           # 102 结果合并（已归档）
│   └── run_pallet_v3_eval.py             # 旧 102 运行器（归档副本）
├── manifests/
│   ├── manifest_pi05_eval.json
│   └── manifest_pi05_eval_v2.json
├── eval_pallet_v3.py                     # 归档副本
└── envs/                                 # 归档 env 快照
```

- **保留为库**（未归档，新链复用）：根 `eval_pallet_v3.py`（repro_check / progress_of / summarize /
  成功合取）、`scripts/run_pallet_v3_eval.py`。其余 sibling 脚本未动。
- 另有历史快照 `eval_oldfp_d1984d27/`、`eval_process_v1/`（held 全量 102 进程快照，**暂不启动**）。
- 归档遵循 move-not-delete；batch1/batch2 未改名/移动，batch3 ext_ 前缀互斥。

## 5. 纪律

- 神圣 env 文件（`envs/palletizing_v3/*` + `env_cfg/palletizing_v3/tasks.yml`）字节不变；
  1mm 封接 / 碰撞判据 / 成功审计不改；适配只在 client/adapter 层。
  source_fingerprint = `978c5336aed70bbbcfa9ef4be1a2d0a96e14cace4c2e5f0052c6dcf8fbc7150a`。
- 训练数据 = `lerobot_data/palletizing_v1216_nodepth_overview`（3 路 head/wrist/overview，nodepth，7 维，fps10）。
- 随机排除并集 = 训练 seed 并集 + 已发布 `data/palletizing_v3*/T*/seed.txt` + `mission/recollect_seeds/T*.txt`。
- 本机仅 CUDA 验证；ROCm 端到端待 AMD 机器验证。
- **新契约分数绝不与旧 0/102 并列。**