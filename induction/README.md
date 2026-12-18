# place_parcels_nolabel3 仿真场景复现包（induction 上件）

传送带包裹上件：双臂从右侧料框取包裹，经桌面接力交接，放到左侧传送带上。
一个核心环境类派生 4 个采集场景，区别只在包裹数量/形状：

| 场景 (task) | 配置 (task_config) | 说明 |
|---|---|---|
| place_parcels_nolabel3 | place_parcels_nolabel3_cam | 三包裹串行，随机尺寸，标签全朝上 |
| place_parcel_single | place_parcel_single_cam | 单包裹，随机尺寸，标签全朝上 |
| place_parcels_nolabel | place_parcels_nolabel_cam | 两包裹串行，随机尺寸，标签全朝上 |
| place_parcels_same | place_parcels_same_cam | 同形状两包裹串行，标签全朝上 |

## 目录结构
```
induction/
├── README.md / requirements.txt / scene_smoke.py
├── seeds/                          # 各场景数据采集使用的 seed（空格分隔）
├── data/decode_image_bit.py        # 视频帧编解码工具(envs 运行依赖)
├── scripts/collect_data.py         # 数据采集入口
├── scripts/eval_submission.{sh,py} # 一键评测入口（固定 20 + 现场随机 20，LeRobot PI05）
├── env_cfg/task_config/            # 场景/相机/机械臂配置
├── description/                    # 物体描述与任务指令模板(语言指令生成依赖)
├── envs/                           # 仿真环境代码(含本场景与公共基类、vendored curobo)
├── XPolicyLab/                     # 精简策略运行框架（含内置 policy/Lerobot_Pi05 适配器）
└── assets/
    ├── objects/parcel{,_multi}/    # 包裹资产(程序化生成纹理的 glb, 带标签贴纸)
    └── embodiments/aloha-agilex/   # 双臂 aloha-agilex 机械臂 URDF/网格(744M)
```

## 环境安装
1. 建议使用 conda 管理 Python 3.10 环境；支持 NVIDIA CUDA 或 AMD ROCm GPU（driver 需支持 Vulkan）。
2. 安装 python 依赖:
   `pip install -r requirements.txt`
3. 安装 vendored curobo(运动规划, 版本 0.7.8):
   `cd envs/curobo && pip install -e . && cd ../..`
4. 生成 curobo 资产绝对路径配置(克隆后必跑一次, 在 induction 根目录执行):
   `python scripts/update_embodiment_config_path.py`
   (由 `assets/embodiments/aloha-agilex/curobo_*_tmp.yml` 模板生成 `curobo_left/right.yml`;
   curobo 要求绝对路径。其余命令也均在 induction 根目录下执行。)

> GPU 后端的统一切换：`export ROBOTWIN_GPU_PROFILE=amd` 自动使用 MPLib + SAPIEN 默认光栅化；`nvidia` 使用 CuRobo（已安装时）+ RT；默认 `auto` 会按 PyTorch HIP/CUDA 自动判断。AMD 服务器无需安装 CuRobo。`ROBOTWIN_PLANNER_BACKEND` 与 `ROBOTWIN_CAMERA_SHADER` 仍可做细粒度覆盖。依赖版本已使用 `sapien==3.0.1`。


## 复现验证
```
cd induction
python scene_smoke.py place_parcels_nolabel3 0
```
脚本重建完整场景(桌子、机械臂、传送带、料框与包裹)并渲染全部相机一帧,
PNG 保存在 `smoke_out/place_parcels_nolabel3/seed0/`, 控制台打印包裹位置与朝向。
4 个场景都可作为第一个参数传入。

## 数据采集
```
python scripts/collect_data.py place_parcels_nolabel3 place_parcels_nolabel3_cam
```
- 流程: 先仿真攒成功 seed(写入 `data_cam/<cfg>/<task>/aloha_agilex/seed.txt` 与 `_traj_data/`),
  攒够 `episode_num` 后统一回放存盘 hdf5 + mp4 + 语言指令。
- `episode_num` 在对应 yml 中修改(当前 50)。中断后重跑会读 seed.txt 自动续采。
- 相机: 头部 D435 + 左右腕 D435_Wide90 + 固定第三视角（`front_camera`）D435_Wide75，共 4 路；
  采集数据与 LeRobot v3 数据集均完整保留 4 路。评测端由 `front_camera` 提供 `cam_third_view`；
  模型实际使用哪些视觉输入完全由 checkpoint `config.json` 的 VISUAL `input_features` 决定
  （3 路或 4 路均可），详见 `docs/CAMERA_USAGE.md`。
- 输出: `data_cam/<cfg>/<task>/aloha_agilex/{data,video,instruction}/`。

### 数据分发说明
- 本仓库只包含代码、环境资产与配置, **不包含采集得到的数据文件**(hdf5 / mp4 / instruction)。
  训练数据由主办方另行提供(不随本仓库分发, 具体批次与获取方式见主办方通知)。
- 数据由本仓库 `scripts/collect_data.py` 在对应 commit 下生成, 也可自行采集;
  每条数据的场景布局可由 `seeds/*.txt` 逐条复现。
- 提交方须在提交包 `docs/data_report.md` 写明所用数据批次/来源、对应 induction commit、seeds、
  条数与是否补采, 以便主办方复评时核对场景与数据的一致性。

## 场景几何与摆放
- 桌子 0.74 m; 传送带在桌面左侧(程序化 box 搭建, 含支腿/护栏/斜坡),
  右侧料框放待上件包裹; 桌面中继点 (0.03, -0.11)。
- 包裹: parcel_multi 资产 5 种尺寸变体(model_data1~5.json), 顶面白色标签贴纸;
  place_parcels_nolabel3 为 3 个标签朝上、随机尺寸的包裹串行上件, 无翻面分支,
  右手依次从滑槽取包裹放到桌面中继点, 左手抓起平放到传送带。
- 摆放随机性由 seed 唯一决定(`np.random.seed(seed)`), 相同 seed 复现完全一致。
  `seeds/*.txt` 是训练机采集时实际使用的成功 seed 快照(四个场景均为完整 50 条),
  `scene_smoke.py <task> <seed>` 可逐 seed 复现。

## 与官方 RoboTwin 的差异（本包 envs 已包含, 无需另打补丁）
基线: 官方 RoboTwin commit ea8b211 (2026-09-24)。改动:
- `envs/robot/robot.py`: 新增 `get_actual_gripper_val()`(按实测关节位置读夹爪开度,
  修复放下包裹后粘连)。
- `envs/camera/camera.py`: 支持 third_camera_type/position/forward 配置第三视角相机。
- `envs/_base_task.py`: 评测视频拼接三相机画面(`_eval_video_frame`)。
- `envs/utils/parse_hdf5.py` 依赖 `data/decode_image_bit.py`。
- `scripts/collect_data.py`: 失败日志附带 plan/check/stage 细节。
- `_camera_config.yml`: 新增 D435_Wide / Wide75 / Wide90 型号。
- `_eval_step_limit.yml` 的步数限制已合并进各场景逻辑, 评测时参考:
  place_parcel_single 500 步、place_parcels_nolabel 700 步、place_parcels_same 700 步、
  place_parcels_nolabel3 1000 步。
- 评测成功判定(仅策略评测 `is_test=True`): 包裹在标签朝上状态下与传送带面接触即记该包裹成功,
  之后在传送带上翻滚/滑走不撤销; 多包裹场景需全部包裹满足才判定成功; 数据采集路径判定不变。

## 机械臂
aloha-agilex 双臂(aloha 6 自由度臂 + 夹爪, agilex 升降底盘), URDF/网格位于
`assets/embodiments/aloha-agilex/`, 夹具参数见 `env_cfg/task_config/_embodiment_config.yml`
引用的 `config.yml`。

## 推理评测(接自己的策略)

### 一键评测入口（官方 20 固定 + 20 现场随机）
提交方/用户只需提供 LeRobot PI05 微调 checkpoint 目录，推理框架固定使用 stock LeRobot 0.7.x
（`PI05Policy.from_pretrained` + `make_pre_post_processors`，transformers 5.x、无补丁；基座
`https://huggingface.co/lerobot/pi05_base`），兼容 NVIDIA CUDA 与 AMD ROCm。入口自动探测仿真
conda 环境、带 LeRobot 0.7.x 的策略 conda 环境与 GPU：
```bash
cd induction
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir>
# 可选：传入推理参数文件 / 覆盖少量参数
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir> \
  --infer-params templates/infer_params.yaml \
  --dtype bf16 --action-chunk-steps 25 --gpus 0
# 可选：切换 unseen 指令 / 固定提示词覆盖（默认按采集同分布 seen 指令现场生成）
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir> \
  --instruction-type unseen \
  --prompt place_parcel_single='Pick up the parcel and place it on the conveyor belt with the label facing up.'
```
- 模型路径：LeRobot checkpoint 目录（`config.json` + `model.safetensors` +
  `policy_preprocessor.json/.safetensors` + `policy_postprocessor.json/.safetensors`），
  也可指向包含 `pretrained_model/` 或 `checkpoints/...` 的父目录自动查找。
- 评测构成（共 40 条）：
  - **固定 20 条（每场景 5 条，每次一致）**：各场景采集 50 seed 中索引 `0,10,20,30,40`：
    single `[0,10,20,32,42]`、nolabel `[0,14,26,42,57]`、same `[0,13,26,37,51]`、
    nolabel3 `[0,17,37,53,74]`；
  - **随机 20 条（每场景 5 条，每次现场随机生成）**：每次评测现场生成新候选 seed
    （排除四场景全部采集 seed、场景间不重复），先用脚本化专家 `play_once()` + `check_success()`
    预检可解性，不可解 seed 自动跳过并补足到 5 条；`summary` 只记录实际评测 seed 与成功率，
    不固化/不保存候选池（`--random-seed` 可复现本次随机批次，默认每次自动生成）。
- 推理与指令参数：默认 `action_type=joint`(14 维)、`frequency=30`、默认三路相机
  `cam_head/cam_left_wrist/cam_right_wrist`（checkpoint 含第四路 `cam_third_view` 时自动补入）；
  提示词默认 `instruction_type=seen`，每个 episode 按其 seed 用与数据采集相同的生成逻辑现场生成
  （`description/` 模板与包裹/传送带词库，与 `scripts/collect_data.py` 同源）；可覆盖
  `instruction_type`（`seen|unseen`）、`prompts` / `--prompt`、dtype(`auto|bf16|fp32`)、
  `action_chunk_steps`（0=checkpoint 默认）、`inference_seed`、`random_seed`、`cameras` 等。
  `norm_stats` / `tokenizer_path` 保持 `null`：LeRobot 0.7.x 以 checkpoint 自带的
  `policy_preprocessor.json` / `policy_postprocessor.json` 与 `tokenizer/` 为权威，详见
  `templates/infer_params.yaml`。
- 输出：`eval_result/eval_submission/<时间戳>/summary.json`、`summary.txt`（分场景 fixed/random/total
  成功数、完成数、成功率、实际评测 seeds）与逐场景日志 `scenes/<task>/{fixed,random}/eval.log`；
  退出码非 0 表示有场景失败或未跑满。
- 环境探测：默认自动寻找带 `torch` + `lerobot>=0.7.1` 的 conda Python 环境
  （stock `PI05Policy.from_pretrained` + `make_pre_post_processors`，transformers 5.x，无补丁）；
  也可用 `LEROBOT_PI05_PYTHON=/path/to/python`、`--policy-env` 或
  `--eval-env-conda-env` 显式指定。内置适配器与仿真客户端统一使用 `legacy_tcp`。

底层策略运行框架与协议: `scripts/eval_policy_multitask.py` / `eval_policy_server.py` / `eval_policy.sh` /
`eval_policy_xpolicylab.py`。仿真侧接口与官方 RoboTwin 一致(envs setup_demo/play_once)。
`XPolicyLab/` 为精简版，包含 `policy/demo_policy` 模板与内置 `policy/Lerobot_Pi05/`（LeRobot 0.7.x
stock PI05 适配器，直接加载 checkpoint 自带的 pre/post processor，传输 `legacy_tcp`），提交方无需修改。

### 固定 seed / 随机 seed 测试接口（自测与对比用）
`scripts/eval_parcel_suite.py` 是给外部用户复现/对比用的通用入口，只依赖 Python 标准库，
不写死本机路径、用户名、conda 环境、GPU 或策略名；路径统一相对 `induction/` 根目录解析，
整个仓库可克隆到任意机器使用。

前提：
- 已按上面的「环境安装」装好仿真依赖，`conda` 与 `ffmpeg` 在 `PATH` 中；评测前已
  `pip install -e induction/XPolicyLab`。
- 策略按本仓库约定接入：本地插件放在 `XPolicyLab/policy/<policy_name>/`（含 `eval.sh` 等）；
  远端服务可先自行拉起 policy server，再用 `--remote-host/--remote-port`。
- 需要指定仿真 conda 环境 `--eval-env-conda-env`；本地插件还需 `--policy-conda-env`
  （conda env 名或 `uv` 等插件约定值）和 `--ckpt-name`。也可用环境变量提供默认值：
  `INDUCTION_ROOT`、`POLICY_CONDA_ENV`、`EVAL_ENV_CONDA_ENV`、`POLICY_GPU`、`ENV_GPU`。

两种模式（`--tasks` 默认 `all`，即四个场景；`--episodes` 默认 50）：
1. **fixed（固定 seed，复现采集布局）**：读取 `seeds/<task>_seed.txt` 的成功采集 seed，
   通过批量评测复现采集时相同的包裹位置/尺寸/指令。给 `--instruction-override`（或
   `--instruction-overrides-file`）时使用给定固定提示词并默认跳过 expert 预检以加快速度；
   不覆盖指令时按 `--instruction-type`（默认 `seen`，与数据采集同分布的指令生成）为每个
   seed 生成 episode 指令，并自动开启 expert 预检。
2. **random（随机 seed，改变包裹位置/尺寸）**：每次从 `--random-run-seed`（未传则自动生成并
   记录在 `summary.json`）采样一个足够大的候选 seed 池，**每个候选布局先由脚本化专家
   `play_once` + `check_success()` 预检，保证可执行后才交给策略评测**；不稳定/专家失败的
   seed 会跳过并由后续候选补足，直到完成 `--episodes` 个有效 episode。该模式强制开启
   expert 预检（不接受 `--no-expert-check`）；若候选池耗尽会标为 `incomplete`，可增大
   `--seed-pool-size`。随机模式仅改变 seed 驱动的包裹布局，**不修改 env/config 代码**；
   随机分布与采集分布不同，通过率通常用于观察泛化能力。

示例（在 `induction/` 根目录执行）：
```bash
# 固定 seed，每场景 50 集
python scripts/eval_parcel_suite.py --mode fixed --episodes 50 \
  --policy-name <policy_name> --ckpt-name <ckpt_name> \
  --policy-conda-env <policy_env> --eval-env-conda-env <eval_env> \
  --policy-gpu 0 --env-gpu 0

# 随机 seed（专家校验可解），每场景 20 个有效 episode；run_seed 可复现
python scripts/eval_parcel_suite.py --mode random --episodes 20 \
  --random-run-seed 20261216 \
  --policy-name <policy_name> --ckpt-name <ckpt_name> \
  --policy-conda-env <policy_env> --eval-env-conda-env <eval_env>

# 自定义指令覆盖 / 远端 policy server / 只跑部分场景
python scripts/eval_parcel_suite.py --mode fixed --tasks place_parcels_nolabel3,place_parcel_single \
  --policy-name <policy_name> --ckpt-name <ckpt_name> \
  --policy-conda-env <policy_env> --eval-env-conda-env <eval_env> \
  --instruction-override place_parcels_nolabel3='<instruction text>' \
  --instruction-override place_parcel_single='<instruction text>'

python scripts/eval_parcel_suite.py --mode fixed --episodes 50 \
  --policy-name demo_policy --remote-host <server_ip> --remote-port <port> \
  --eval-env-conda-env <eval_env>
```
常用可移植参数：`--bench-name`（默认 `RoboTwin`；若某策略权重路径按自定义 bench 名组织，
按该策略要求传，例如内部 Pi_05 用 `parcels_all4_cam`）、`--env-cfg-type`（默认 `aloha_agilex`）、
`--action-type`（默认 `joint`）、`--frequency`（默认 30）、`--num-workers`、`--seeds-dir`
（默认 `seeds/`，缺失时回退 `data_cam/*/<task>/aloha_agilex/seed.txt`）、`--instruction-type`、
`--output-dir`（默认 `eval_result/parcel_suite/<mode>_<时间戳>/`）、`--dry-run`（只校验路径/
生成命令与 args 文件，不占 GPU）。
输出：`summary.txt` / `summary.json`（逐场景成功数、完成数、通过率、实际评测 seeds、随机模式
的 `run_seed` 等）与 `scenes/<task>/eval.log`、`eval.args`、`candidate_seeds.txt`；有场景
出错或未跑满目标 episode 时退出码非 0。该接口用于本地自评测，**最终成绩仍以主办方复评结果
为准**（见 `docs/EVAL_CONTRACT.md` §1.5）。

### 评测契约与提交包规范
- 协议/目录树/对接方式/复评流程: `docs/EVAL_CONTRACT.md`
- 模板: `templates/infer_params.yaml`、`templates/inference.yaml`、`templates/submission_README.md`、`templates/eval_scheduler.yaml`
- 评测前先安装框架依赖: `pip install -e induction/XPolicyLab`

### 提交方对接约定(固定部分由本仓库 git 提供)
提交方按初赛提交材料目录树提交 `团队名称_初赛提交材料/`（`parcel_induction/` 为供包，
`parcel_sorting/`、`parcel_palletizing/` 结构同供包）：

```
团队名称_初赛提交材料/
├── README.md                       # 提交说明
├── parcel_induction/               # 供包
│   ├── models/                     # 模型
│   │   ├── config.json
│   │   ├── inference.yaml          # 推理参数
│   │   ├── model.safetensors
│   │   ├── policy_postprocessor.json
│   │   └── policy_preprocessor.json
│   ├── datasets/                   # 训练使用的 LeRobot v3 数据集
│   │   ├── meta/
│   │   ├── data/
│   │   └── videos/
│   ├── code/                       # 可复现的代码包
│   │   ├── README.md               # 复现说明
│   │   └── ...                     # 代码
│   └── docs/
│       ├── project_report.md       # 问题解决思路报告
│       ├── data_report.md          # 数据集说明
│       ├── logs/
│       │   └── validation.log      # 本地验证日志
│       ├── results.json            # 自测分
│       └── videos/
│           └── demo.mp4
├── parcel_sorting/                 # 结构同上
└── parcel_palletizing/             # 结构同上
```

仿真环境(`envs/`、`env_cfg/`、`description/`、`assets/`)、seeds、
评测脚本(`scripts/eval_submission.*`、`scripts/eval_policy*.py`)、`XPolicyLab/` 框架(含内置
`Lerobot_Pi05` 适配器)均由本仓库提供, 提交方不得修改也不要重复提交。

1. 对接方式: 默认一键入口 `bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir>
   [--infer-params <yaml/json>]`。提交方将 LeRobot PI05 微调 checkpoint 放在 `models/`
   （`config.json`/`model.safetensors`/`policy_preprocessor.json`/`policy_postprocessor.json`），
   推理参数放在 `models/inference.yaml`（按 `templates/inference.yaml` / `templates/infer_params.yaml`
   填全），并在 README 写明 `model_path`、`action_type=joint`、`frequency=30`、一键评测命令与自评结果。
2. 提交包 `README.md` 必须写清: 任务编号↔场景映射(task_name/task_config/seeds)、
   `model_path` 与 `model.safetensors` sha256、`action_type`、`frequency`、推理启动命令、
   `models/inference.yaml` 路径、本地运行/评测命令、
   数据来源(所用 induction commit、seeds、是否补采)、自评结果表(格式同 `templates/submission_README.md`),
   并写明 **"最终成绩以主办方复评结果为准"**。
3. `models/inference.yaml` 按模板填全(含 action_type/frequency/
   预处理/device/dtype/seed/deterministic 等), 不得留空; `code/requirements.txt` 用精确版本;
   `code/README.md` 写明复现步骤与 Python/CUDA/ROCm/驱动/SAPIEN/PyTorch 版本。
4. 提交方提交前用一键入口做冒烟与自评: `bash scripts/eval_submission.sh --model-path <ckpt>
   --infer-params <yaml>`（固定 20 + 现场随机 20，共 40 条）；主办方复评使用同一入口与相同的
   固定 20 seed 规则，随机 20 每次现场生成（排除采集 50 seed、专家预检过滤不可解布局）。
   固定 20 可逐 seed 对齐；随机 20 按同分布成功率对比。有争议按 `docs/EVAL_CONTRACT.md` §4 仲裁。