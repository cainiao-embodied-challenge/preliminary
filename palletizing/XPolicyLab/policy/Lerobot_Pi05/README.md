# Lerobot_Pi05 — palletizing_v3 评测适配器(eval-only)

把已验证的 `policies/pallet_v3_pi05_core.py::Pi05Core`(纯 LeRobot 0.7.1 `PI05Policy.from_pretrained` + `make_pre_post_processors`)包成 XPolicyLab `policy/<POLICY>/` 适配器,供 `palletizing_v3`(单臂 UR5 吸盘,7 维)闭环评测。

- **支持**:`action_type=joint`,`env_cfg_type=single_ur5_suction`(robot `ur5_suction`,arm_dim=[6],ee_dim=[1],合计 7)。
- **eval-only**:无 `process_data.sh` / `train.sh`。
- **传输**:`legacy_tcp`(stdlib socket + json/base64 + numpy)。`deploy.yml` 按 XPolicyLab 标准保留 `protocol: ws` 默认,`setup_eval_policy_server.sh` 启动时覆盖为 `legacy_tcp`——因为 `lerobot-py312` 缺 websockets/msgpack。
- **节奏**:10 Hz 策略行率 ↔ 60 Hz 控制的 STRIDE-6 插值闸在**仿真客户端** `scripts/eval_policy_pallet.py`,不在本适配器。本侧一次请求 = 一个 `n_exec` 行 chunk(绝对关节 6 + 二值真空 1)。

## 安装

策略侧 conda env(`lerobot-py312`)须已具备:
- PyTorch(NVIDIA CUDA,或 AMD ROCm 经 `torch.cuda`-on-HIP)
- `lerobot>=0.7.1`(`PI05Policy` / `PI05Config` / `make_pre_post_processors`)
- `transformers` 5.x(**stock**;**不**钉 4.53.2,**不**打 siglip/transformers 补丁)
- numpy / pyyaml / opencv-python

```bash
conda activate lerobot-py312
bash XPolicyLab/policy/Lerobot_Pi05/install.sh   # pip install -e XPolicyLab
```

仿真侧 env = `RoboTwin_py310`(sapien 3.0.0b1)。

## Checkpoint 布局

LeRobot 微调 checkpoint 目录(含 `config.json`(`type=="pi05"`)、`model.safetensors`、`policy_preprocessor.json/.safetensors`、`policy_postprocessor.json/.safetensors`)。解析顺序:
1. `checkpoint_resolver.resolve_checkpoint_root`(显式 `model_path` > `ckpt_name` 路径 > 拼接 run-dir > `checkpoints/<ckpt_name>`);
2. `resolve_lerobot_model_dir` 钻取 `pretrained_model/` 或 rglob `last/best/final`+最高 step。

入口 `--model-path` 经 `LEROBOT_PI05_MODEL_PATH` → `model_path` override 传入。

## 评测命令

一键入口(推荐,见 `scripts/eval_submission.sh`):
```bash
bash scripts/eval_submission.sh \
  --model-path <LeRobot_PI05_ckpt_dir> \
  --infer-params templates/infer_params.yaml \
  --dtype bf16 --action-chunk-steps 25 --gpus 0
```

直接调适配器 `eval.sh`(arg order:bench task ckpt env_cfg_type action_type seed policy_gpu env_gpu [policy_env=auto] eval_env_conda_env):
```bash
bash XPolicyLab/policy/Lerobot_Pi05/eval.sh \
  RoboTwin palletizing_v3 <ckpt_label> single_ur5_suction joint 0 0 0 auto RoboTwin_py310
```

无仿真 debug 冒烟(需 GPU 加载模型):
```bash
cd XPolicyLab/policy/Lerobot_Pi05
EVAL_ENV_TYPE=debug bash eval.sh RoboTwin palletizing_v3 <ckpt> single_ur5_suction joint 0 0 0 lerobot-py312 RoboTwin_py310
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh ...   #  exercised server 解码路径
```

## 运行时字段(deploy.yml / LEROBOT_PI05_* override)

| 字段 | 默认 | 语义 |
|---|---|---|
| `model_path` | null | LeRobot checkpoint 目录(入口 `--model-path`) |
| `dtype` | auto | auto=checkpoint dtype;`bf16`/`fp32` 强制(在 `from_pretrained` 前设 `config.dtype`) |
| `action_chunk_steps` | 10 | 每次推理返回行数 `n_exec`;0⇒ckpt `n_action_steps`;clamp 1..chunk_size(50)。25⇒每 150 tick 一次推理 |
| `cameras` | null | null⇒由 checkpoint `input_features` VISUAL 键推导(head/wrist/overview,2/3 路自适应);显式列表须匹配 |
| `device` | auto | cuda-on-HIP 自动;`cuda:0` 等显式 |
| `norm_stats` | null | **覆盖被拒绝**(checkpoint QUANTILES 权威);非 null 报错 |
| `tokenizer_path` | null | 预留;当前未接线(core 经 `make_pre_post_processors(pretrained_path=ckpt)` 加载 checkpoint 自带 tokenizer) |

## ROCm / AMD Radeon Pro 7900 48G

- device 解析经 `torch.cuda.is_available()`,在 ROCm build 上覆盖 HIP;server+client 双掩码 `CUDA_VISIBLE_DEVICES` + `HIP_VISIBLE_DEVICES`。
- **gfx1100 需手动设 `HSA_OVERRIDE_GFX_VERSION=11.0.0`**(本适配器仅透传,不默认)。
- dtype auto 仅 sanitize bf16/fp32。
- **本机仅 CUDA 验证;ROCm 端到端待 AMD 机器验证**(code-correct, CUDA-verified only)。

## 已知限制

- 单臂专用:`get_action` 返回 `list[dict]`,键 `arm_joint_state`(6)+`ee_joint_state`(1)(demo_policy 标准);obs 输入 state 键为 `joint_state`/`ee_joint_state`(`process_data._get_state_keys` obs 契约)。
- 图像 RGB 端到端:server 已解码,适配器**不做通道转换**;decoded view 先 copy。
- `norm_stats` 覆盖拒绝;`get_batch_size` 不调用(`single_ur5_suction.yml` 无 `config.sim`),单环境 batch=1。
- 神圣 env 文件(`envs/palletizing_v3/*`、`env_cfg/palletizing_v3/tasks.yml`)字节不变;1mm 封接/成功审计不改;所有适配在 client/adapter 层。